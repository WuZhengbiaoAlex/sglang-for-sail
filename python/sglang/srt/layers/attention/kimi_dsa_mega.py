# SPDX-License-Identifier: Apache-2.0
"""Kimi-K3.1 Mega DSA fused decode/verify helpers for SAIL PPU SM89.

Combines:
- FlashMLA H=96 D=576 NoPE fused decode (`fused_norm_rope_attn_rope_cast.decode`)
  with dual head-major epilogue (`channel512` FP8 vs direct BF16).
- Reload-safe, CUDA-Graph-safe pre-quantized `w_vc` FP8 projection via
  `deep_gemm.fp8_einsum("bhr,hdr->bhd", ..., recipe=(1, 1, 512))` with
  explicit producer/consumer agreement and BF16 dequant fallback.
- Reload-safe, CUDA-Graph-safe packed BF16 DSA input projections with fused
  Triton contiguous split and fused split + 3-norm decode kernel.
"""

from __future__ import annotations

import logging
from typing import Any, Optional, Tuple

import torch

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

try:
    import flash_mla as _flashmla
except Exception:
    _flashmla = None

try:
    import deep_gemm as _deep_gemm
except Exception:
    _deep_gemm = None

_LOG2E = 1.4426950408889634
_FLASHMLA_LSE_BASE2_SUPPORTED: Optional[bool] = None
_FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED: Optional[bool] = None
_W8A8_HELPERS: Optional[Tuple[Any, ...]] = None
_GRAPH_CHECK_HELPERS: Optional[Tuple[Any, Any]] = None
_LOGGED_PATHS: set[str] = set()


def _supports_flashmla_lse_base2() -> bool:
    global _FLASHMLA_LSE_BASE2_SUPPORTED
    if _FLASHMLA_LSE_BASE2_SUPPORTED is None:
        mod = getattr(_flashmla, "fused_norm_rope_attn_rope_cast", None)
        backend = getattr(mod, "_backend", None)
        _FLASHMLA_LSE_BASE2_SUPPORTED = bool(
            backend is not None
            and getattr(backend, "supports_native_fp8_lse_base2", False)
            and hasattr(backend, "fused_norm_rope_attn_rope_cast_decode_fp8_base2")
        )
    return _FLASHMLA_LSE_BASE2_SUPPORTED


def supports_flashmla_kimi_mega_nope() -> bool:
    """Whether installed flash_mla supports H=96 D=576 NoPE Mega decode."""
    global _FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED
    if _FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED is None:
        mod = getattr(_flashmla, "fused_norm_rope_attn_rope_cast", None)
        decode_fn = getattr(mod, "decode", None)
        backend = getattr(mod, "_backend", None)
        supported = False
        if backend is not None and hasattr(backend, "supports_kimi_h96_nope_decode"):
            supported = bool(getattr(backend, "supports_kimi_h96_nope_decode"))
        elif mod is not None and hasattr(mod, "supports_kimi_h96_nope_decode"):
            supported = bool(getattr(mod, "supports_kimi_h96_nope_decode"))
        elif callable(decode_fn):
            import inspect

            try:
                sig = inspect.signature(decode_fn)
                tp = sig.parameters.get("token_positions")
                supported = tp is not None and tp.default is None
            except Exception:
                supported = False
        _FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED = supported
    return _FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED


def is_kimi_mega_strict_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_KIMI_MEGA_STRICT.get())


def log_kimi_dsa_path_once(tag: str, message: str) -> None:
    if tag not in _LOGGED_PATHS:
        _LOGGED_PATHS.add(tag)
        logger.info("[KimiDSA] %s", message)


def handle_kimi_mega_fallback(reason: str) -> None:
    if is_kimi_mega_strict_enabled():
        raise RuntimeError(
            f"SGLANG_SAIL_KIMI_MEGA_STRICT=1 fallback triggered: {reason}"
        )
    log_kimi_dsa_path_once(f"fallback:{reason}", f"fallback: {reason}")


def is_kimi_mega_dsa_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_KIMI_MEGA_DSA.get())


def has_kimi_mega_fp8_einsum() -> bool:
    return _deep_gemm is not None and callable(getattr(_deep_gemm, "fp8_einsum", None))


def _can_use_sail_kimi_w8a8_dense() -> bool:
    global _W8A8_HELPERS
    if _W8A8_HELPERS is None:
        try:
            from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
            from sglang.srt.layers import deep_gemm_wrapper
            from sglang.srt.runtime_context import get_exec, get_platform
            from sglang.srt.utils import get_device_sm

            _W8A8_HELPERS = (
                is_batch_invariant_mode_enabled,
                deep_gemm_wrapper,
                get_exec,
                get_platform,
                get_device_sm,
            )
        except Exception:
            return False
    (
        is_batch_invariant_mode_enabled,
        deep_gemm_wrapper,
        get_exec,
        get_platform,
        get_device_sm,
    ) = _W8A8_HELPERS
    if not get_platform().is_sail:
        return False
    if get_device_sm() < 89:
        return False
    if not deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
        return False
    if is_batch_invariant_mode_enabled():
        return False
    try:
        if get_exec().deterministic.enable_deterministic_inference:
            return False
    except ValueError:
        pass
    return True


def is_kimi_dsa_packed_fp8_enabled() -> bool:
    return (
        bool(envs.SGLANG_SAIL_KIMI_DSA_PACKED_FP8.get())
        and _can_use_sail_kimi_w8a8_dense()
    )


def is_kimi_mega_qb_fp8_enabled() -> bool:
    return (
        is_kimi_mega_dsa_enabled()
        and bool(envs.SGLANG_SAIL_KIMI_MEGA_QB_FP8.get())
        and _can_use_sail_kimi_w8a8_dense()
    )


def _quantize_or_refresh_channelwise_fp8(
    w_bf16: torch.Tensor,
    existing: Optional[Tuple[torch.Tensor, torch.Tensor]],
    pad_n_to: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    n_orig, k_dim = w_bf16.shape
    n_pad = ((n_orig + pad_n_to - 1) // pad_n_to) * pad_n_to if pad_n_to > 1 else n_orig
    if n_pad != n_orig:
        src = torch.zeros((n_pad, k_dim), dtype=w_bf16.dtype, device=w_bf16.device)
        src[:n_orig].copy_(w_bf16)
    else:
        src = w_bf16.contiguous()
    if (
        existing is not None
        and existing[0].shape == (n_pad, k_dim)
        and existing[0].dtype == torch.float8_e4m3fn
        and existing[0].device == w_bf16.device
        and existing[1].shape == (n_pad, 1)
        and existing[1].device == w_bf16.device
    ):
        sglang_per_token_quant_fp8(src, output_q=existing[0], output_s=existing[1])
        return existing
    w_fp8, w_sf = sglang_per_token_quant_fp8(src)
    return w_fp8.contiguous(), w_sf.contiguous()


def prepare_kimi_mega_q_b_proj_fp8(
    attn: Any, *, drop_bf16_replica: bool = False
) -> bool:
    """Precompute or in-place refresh channel-wise FP8 weights for DCP-replicated q_b_proj.

    When ``drop_bf16_replica=True``, detaches ``q_b_proj.weight`` from the full
    gathered replica (cloning only the local 1/dcp shard if aliased) and clears
    ``attn.q_b_proj_qrep_weight`` so redundant BF16 replica storage is reclaimed.
    """
    w_qrep = getattr(attn, "q_b_proj_qrep_weight", None)
    if (
        not is_kimi_mega_qb_fp8_enabled()
        or not isinstance(w_qrep, torch.Tensor)
        or not w_qrep.is_cuda
        or w_qrep.ndim != 2
        or w_qrep.dtype != torch.bfloat16
        or w_qrep.shape[0] < 64
        or w_qrep.shape[0] % 64 != 0
        or w_qrep.shape[1] % 16 != 0
    ):
        attn._kimi_mega_qb_qrep_fp8 = None
        attn._kimi_mega_qb_qrep_sf = None
        return False
    existing_w = getattr(attn, "_kimi_mega_qb_qrep_fp8", None)
    existing_s = getattr(attn, "_kimi_mega_qb_qrep_sf", None)
    existing = (
        (existing_w, existing_s)
        if existing_w is not None and existing_s is not None
        else None
    )
    w_fp8, w_sf = _quantize_or_refresh_channelwise_fp8(w_qrep, existing, pad_n_to=1)
    attn._kimi_mega_qb_qrep_fp8 = w_fp8
    attn._kimi_mega_qb_qrep_sf = w_sf
    if drop_bf16_replica:
        qp = getattr(attn, "q_b_proj", None)
        if qp is not None and isinstance(getattr(qp, "weight", None), torch.Tensor):
            if (
                qp.weight.data.untyped_storage().data_ptr()
                == w_qrep.untyped_storage().data_ptr()
            ):
                qp.weight.data = qp.weight.data.clone()
        attn.q_b_proj_qrep_weight = None
    return True


def run_kimi_mega_q_b_proj_qrep_fp8(
    attn: Any,
    x: torch.Tensor,
) -> Optional[torch.Tensor]:
    """Run DCP-replicated q_b_proj via channel-wise FP8 W8A8 DeepGEMM.

    Consumes stashed ``(q_fp8, q_sf)`` fused into ``_split_and_norm_kimi_packed``
    when available and pointer-matched, avoiding a redundant activation quant launch.
    """
    stashed = attn.__dict__.pop("_kimi_mega_q_lora_fp8", None)
    w_fp8 = getattr(attn, "_kimi_mega_qb_qrep_fp8", None)
    w_sf = getattr(attn, "_kimi_mega_qb_qrep_sf", None)
    if (
        w_fp8 is None
        or w_sf is None
        or not isinstance(x, torch.Tensor)
        or not x.is_cuda
        or x.ndim != 2
        or x.dtype != torch.bfloat16
    ):
        return None
    if x.shape[0] == 0:
        return x.new_empty((0, w_fp8.shape[0]), dtype=torch.bfloat16)
    from sglang.srt.layers.quantization.fp8_utils import gemm_nt_f8f8bf16

    if (
        stashed is not None
        and not is_in_kimi_piecewise_or_breakable_cuda_graph()
        and stashed[2] == x.data_ptr()
        and stashed[3] == x.shape[0]
    ):
        q_fp8, q_sf = stashed[0], stashed[1]
    else:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        q_fp8, q_sf = sglang_per_token_quant_fp8(x.contiguous())
    out = x.new_empty((x.shape[0], w_fp8.shape[0]), dtype=torch.bfloat16)
    gemm_nt_f8f8bf16(q_fp8, q_sf, w_fp8, w_sf, out)
    return out


def is_in_kimi_piecewise_or_breakable_cuda_graph() -> bool:
    """Return True when tracing/replaying a piecewise or breakable CUDA graph."""
    global _GRAPH_CHECK_HELPERS
    if _GRAPH_CHECK_HELPERS is None:
        try:
            from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
                is_in_breakable_cuda_graph,
            )
            from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
                is_in_tc_piecewise_cuda_graph,
            )

            _GRAPH_CHECK_HELPERS = (
                is_in_tc_piecewise_cuda_graph,
                is_in_breakable_cuda_graph,
            )
        except Exception:
            return False
    is_tc_pcg, is_bcg = _GRAPH_CHECK_HELPERS
    return bool(is_tc_pcg() or is_bcg())


def is_kimi_mega_dsa_eligible(
    num_heads: int,
    kv_dim: int,
    v_head_dim: int,
    *,
    is_sail: bool,
    dcp_partial: bool = False,
    has_attn_sink: bool = False,
) -> bool:
    return (
        is_sail
        and is_kimi_mega_dsa_enabled()
        and not (dcp_partial and has_attn_sink)
        and num_heads == 96
        and kv_dim == 576
        and v_head_dim == 512
        and _flashmla is not None
        and hasattr(_flashmla, "fused_norm_rope_attn_rope_cast")
        and supports_flashmla_kimi_mega_nope()
    )


def should_use_kimi_mega_fp8_epilogue(
    num_tokens: int,
    *,
    allow_fp8_epilogue: bool,
) -> bool:
    if not allow_fp8_epilogue or not has_kimi_mega_fp8_einsum():
        return False
    return num_tokens <= int(envs.SGLANG_SAIL_KIMI_MEGA_WVC_FP8_MAX_T.get())


def quantize_w_vc_channel512_fp8(
    w_vc: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16 ``w_vc [H, 512, D_v]`` into per-(head, d_v) channel512 E4M3.

    Returns ``(w_vc_fp8 [H, D_v, 512], w_vc_sf [H, D_v, 1])`` matching
    ``deep_gemm.fp8_einsum("bhr,hdr->bhd", (out_fp8, out_sf), (w_fp8, w_sf), d, recipe=(1, 1, 512))``.
    """
    assert w_vc.ndim == 3 and w_vc.shape[1] == 512, (
        f"unexpected w_vc shape {w_vc.shape}"
    )
    w_t = w_vc.transpose(1, 2).contiguous().float()  # [H, D_v, 512]
    amax = w_t.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)  # [H, D_v, 1]
    sf = (amax / 448.0).to(torch.float32).contiguous()
    w_fp8 = (w_t / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).contiguous()
    return w_fp8, sf


def prepare_kimi_mega_w_vc_fp8(
    owner: Any,
    w_vc: Optional[torch.Tensor],
    fp8_attr: str = "_kimi_mega_w_vc_fp8",
    sf_attr: str = "_kimi_mega_w_vc_sf",
) -> bool:
    """Precompute or in-place refresh channel512 FP8 ``w_vc`` buffers on ``owner``.

    Reuses existing buffer storage via in-place ``copy_`` when shapes match so
    captured CUDA graphs remain coherent across weight reloads.
    """
    if (
        not is_kimi_mega_dsa_enabled()
        or not supports_flashmla_kimi_mega_nope()
        or not has_kimi_mega_fp8_einsum()
        or w_vc is None
        or not isinstance(w_vc, torch.Tensor)
        or w_vc.ndim != 3
        or w_vc.shape[1] != 512
        or w_vc.dtype != torch.bfloat16
    ):
        return False
    w_fp8, w_sf = quantize_w_vc_channel512_fp8(w_vc)
    old_fp8 = getattr(owner, fp8_attr, None)
    old_sf = getattr(owner, sf_attr, None)
    if (
        isinstance(old_fp8, torch.Tensor)
        and isinstance(old_sf, torch.Tensor)
        and old_fp8.shape == w_fp8.shape
        and old_fp8.dtype == w_fp8.dtype
        and old_fp8.device == w_fp8.device
        and old_sf.shape == w_sf.shape
        and old_sf.dtype == w_sf.dtype
        and old_sf.device == w_sf.device
    ):
        old_fp8.copy_(w_fp8)
        old_sf.copy_(w_sf)
    else:
        setattr(owner, fp8_attr, w_fp8)
        setattr(owner, sf_attr, w_sf)
    return True


def has_prepared_kimi_mega_w_vc_fp8(
    owner: Any,
    w_vc: Optional[torch.Tensor],
    fp8_attr: str = "_kimi_mega_w_vc_fp8",
    sf_attr: str = "_kimi_mega_w_vc_sf",
) -> bool:
    if not has_kimi_mega_fp8_einsum() or w_vc is None or w_vc.ndim != 3:
        return False
    w_fp8 = getattr(owner, fp8_attr, None)
    w_sf = getattr(owner, sf_attr, None)
    return (
        isinstance(w_fp8, torch.Tensor)
        and isinstance(w_sf, torch.Tensor)
        and w_fp8.shape == (w_vc.shape[0], w_vc.shape[2], 512)
        and w_sf.shape == (w_vc.shape[0], w_vc.shape[2], 1)
        and w_fp8.device == w_vc.device
        and w_sf.device == w_vc.device
    )


def dequant_kimi_mega_fp8_to_bf16(
    attn_out_fp8: torch.Tensor,
    attn_out_sf: torch.Tensor,
) -> torch.Tensor:
    """Fallback dequantization from channel512 E4M3 attention output to BF16."""
    sf = attn_out_sf if attn_out_sf.ndim == 3 else attn_out_sf.unsqueeze(-1)
    return (attn_out_fp8.to(torch.float32) * sf).to(torch.bfloat16)


def project_kimi_mega_v_fp8(
    attn_out_fp8: torch.Tensor,
    attn_out_sf: torch.Tensor,
    owner: Any,
    fp8_attr: str = "_kimi_mega_w_vc_fp8",
    sf_attr: str = "_kimi_mega_w_vc_sf",
) -> torch.Tensor:
    """Project head-major channel512 FP8 attention output ``[T, H, 512]`` via prebuilt FP8 w_vc."""
    w_fp8 = getattr(owner, fp8_attr, None)
    w_sf = getattr(owner, sf_attr, None)
    assert isinstance(w_fp8, torch.Tensor) and isinstance(w_sf, torch.Tensor), (
        f"missing prebuilt FP8 w_vc buffers ({fp8_attr}, {sf_attr}); "
        "call prepare_kimi_mega_w_vc_fp8() during weight load"
    )
    a_sf = attn_out_sf if attn_out_sf.ndim == 3 else attn_out_sf.unsqueeze(-1)
    d = torch.empty(
        (attn_out_fp8.shape[0], attn_out_fp8.shape[1], w_fp8.shape[1]),
        dtype=torch.bfloat16,
        device=attn_out_fp8.device,
    )
    _deep_gemm.fp8_einsum(
        "bhr,hdr->bhd",
        (attn_out_fp8, a_sf),
        (w_fp8, w_sf),
        d,
        recipe=(1, 1, 512),
    )
    return d


def forward_kimi_mega_dsa_decode(
    *,
    q_fp8: torch.Tensor,
    kv_cache: torch.Tensor,
    indices_2d: torch.Tensor,
    kv_dim: int,
    sm_scale: float,
    v_head_dim: int,
    topk_length: Optional[torch.Tensor] = None,
    attn_sink: Optional[torch.Tensor] = None,
    emit_fp8: bool = False,
    convert_lse_base2: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
    """Run Kimi-K3.1 H=96 D=576 NoPE Mega DSA decode on SAIL PPU SM89.

    Returns ``(out, out_sf, lse)`` where ``lse`` is converted to base-2 when
    ``convert_lse_base2=True`` (matching ``flash_mla_sparse_quantized_decode_fwd``
    so DCP LSE combine uses one uniform contract across all head counts).
    """
    assert _flashmla is not None
    if kv_cache.ndim == 4:
        k_cache_4d = kv_cache
    else:
        k_cache_4d = kv_cache.view(-1, 1, 1, kv_dim)
    idx_2d = indices_2d.contiguous()
    h_q = q_fp8.shape[1]
    native_lse_base2 = convert_lse_base2 and _supports_flashmla_lse_base2()
    decode_kwargs: dict[str, Any] = {}
    if native_lse_base2:
        decode_kwargs["lse_base2"] = True
    log_kimi_dsa_path_once(
        f"mega_decode:fp8={emit_fp8}:lse_b2={native_lse_base2}",
        f"MegaDSA decode active (H={h_q}, emit_fp8={emit_fp8}, native_lse_base2={native_lse_base2})",
    )
    out, out_sf, lse = _flashmla.fused_norm_rope_attn_rope_cast.decode(
        enable_q_norm=False,
        rms_norm_eps=1e-6,
        token_positions=None,
        is_rope_neox_style=False,
        rope_dim=0,
        cos_sin_cache=None,
        n_wv_group=h_q,
        num_per_channels=512 if emit_fp8 else 0,
        use_tma_aligned_col_major_sf=False,
        round_sf=False,
        use_packed_ue8m0=False,
        q=q_fp8,
        k_cache=k_cache_4d,
        indices_in_kvcache=idx_2d,
        sm_scale=sm_scale,
        d_v=v_head_dim,
        attn_sink=attn_sink,
        topk_length=topk_length,
        use_fp8_compute=True,
        **decode_kwargs,
    )
    if convert_lse_base2 and not native_lse_base2:
        # Fallback for older FlashMLA binaries without native base-2 LSE output.
        lse = lse * _LOG2E
    return out, out_sf, lse


def is_kimi_dsa_packed_proj_enabled() -> bool:
    return bool(envs.SGLANG_SAIL_KIMI_DSA_PACKED_PROJ.get())


def _is_plain_bf16_linear(mod: Any) -> bool:
    if mod is None or not hasattr(mod, "weight"):
        return False
    w = mod.weight
    if not isinstance(w, torch.Tensor) or w.ndim != 2 or w.dtype != torch.bfloat16:
        return False
    if getattr(mod, "bias", None) is not None:
        return False
    qm = getattr(mod, "quant_method", None)
    if qm is not None and qm.__class__.__name__ != "UnquantizedLinearMethod":
        return False
    return True


def _is_online_channelwise_fp8_linear(mod: Any) -> bool:
    if mod is None or not hasattr(mod, "weight"):
        return False
    w = mod.weight
    s = getattr(mod, "channel_scale", None)
    qm = getattr(mod, "quant_method", None)
    if (
        getattr(qm, "is_online_channelwise_fp8", False) is not True
        or getattr(mod, "bias", None) is not None
        or not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype != torch.float8_e4m3fn
        or not isinstance(s, torch.Tensor)
        or s.numel() != w.shape[0]
    ):
        return False
    return True


def _is_pending_online_channelwise_fp8_linear(mod: Any) -> bool:
    """BF16 linear with OnlineChannelwiseFp8LinearMethod attached before postprocess."""
    if mod is None or not hasattr(mod, "weight"):
        return False
    w = mod.weight
    qm = getattr(mod, "quant_method", None)
    if (
        getattr(qm, "is_online_channelwise_fp8", False) is not True
        or getattr(mod, "bias", None) is not None
        or not isinstance(w, torch.Tensor)
        or w.ndim != 2
        or w.dtype != torch.bfloat16
    ):
        return False
    return True


def _bind_module_to_packed_fp8_slice(
    mod: Any,
    w_fp8_slice: torch.Tensor,
    w_sf_slice: torch.Tensor,
) -> None:
    """Repoint a >=64-row linear module to a slice of the packed FP8 weight + scale.

    Mutates ``mod.weight.data`` in place when ``mod.weight`` is a Parameter so
    attached custom attributes (notably ``weight_loader``) are preserved across
    checkpoint reloads.
    """
    from sglang.srt.layers.quantization.online_channelwise_fp8 import (
        OnlineChannelwiseFp8LinearMethod,
    )

    if not getattr(
        getattr(mod, "quant_method", None), "is_online_channelwise_fp8", False
    ):
        mod.quant_method = OnlineChannelwiseFp8LinearMethod()
    if isinstance(mod.weight, torch.nn.Parameter):
        mod.weight.data = w_fp8_slice
    else:
        mod.weight = w_fp8_slice
    scale_2d = w_sf_slice.reshape(-1, 1)
    if hasattr(mod, "_buffers") and "channel_scale" in mod._buffers:
        old_s = mod._buffers["channel_scale"]
        mod._buffers["channel_scale"] = (
            scale_2d.view_as(old_s)
            if old_s is not None and old_s.numel() == scale_2d.numel()
            else scale_2d
        )
    elif hasattr(mod, "register_buffer"):
        mod.register_buffer("channel_scale", scale_2d)
    else:
        mod.channel_scale = scale_2d


def _resolve_packable_input_modules(
    attn: Any,
) -> Optional[Tuple[list, int, int, int, int, bool]]:
    if not is_kimi_dsa_packed_proj_enabled():
        return None
    if not getattr(attn, "use_dsa", False):
        return None
    if getattr(attn, "_kimi_split_gguf_kv_b", False):
        return None
    if getattr(attn, "_use_min_latency_fused_a_gemm", False):
        return None

    qkv_a = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    indexer = getattr(attn, "indexer", None)
    if indexer is None or getattr(indexer, "use_dsa_indexer_fusion", False):
        return None
    wk = getattr(indexer, "wk", None)
    wp = getattr(indexer, "weights_proj", None)
    allow_fp8_src = is_kimi_dsa_packed_fp8_enabled()

    def _eligible(mod: Any) -> bool:
        return _is_plain_bf16_linear(mod) or (
            allow_fp8_src
            and (
                _is_online_channelwise_fp8_linear(mod)
                or _is_pending_online_channelwise_fp8_linear(mod)
            )
        )

    if not (_eligible(qkv_a) and _eligible(wk) and _eligible(wp)):
        return None
    k_dim = qkv_a.weight.shape[1]
    if wk.weight.shape[1] != k_dim or wp.weight.shape[1] != k_dim:
        return None

    g_proj = (
        getattr(attn, "g_proj", None)
        if getattr(attn, "use_output_gate", False)
        else None
    )
    include_gate = _eligible(g_proj) and g_proj.weight.shape[1] == k_dim
    mods = [qkv_a, g_proj, wk, wp] if include_gate else [qkv_a, wk, wp]
    n_qkv = qkv_a.weight.shape[0]
    n_g = g_proj.weight.shape[0] if include_gate else 0
    n_k = wk.weight.shape[0]
    n_w = wp.weight.shape[0]
    return mods, n_qkv, n_g, n_k, n_w, include_gate


def _pack_kimi_dsa_input_weights_fp8(
    attn: Any,
    mods: list,
    n_qkv: int,
    n_g: int,
    n_k: int,
    n_w: int,
    include_gate: bool,
) -> bool:
    """Pack mixed BF16 / OnlineChannelwiseFp8 DSA inputs into one padded FP8 tensor.

    Rebinds >=64-row modules (qkv_a, g_proj, wk) as views of the shared FP8
    weight+scale via OnlineChannelwiseFp8LinearMethod so redundant BF16 weight
    storage is released while keeping prefill/fallback valid and CUDA Graph
    pointers stable across weight reloads.
    """
    from sglang.kernels.ops.quantization.fp8_kernel import sglang_per_token_quant_fp8

    k_dim = mods[0].weight.shape[1]
    n_tot = n_qkv + n_g + n_k + n_w
    pad_rows = (-n_tot) % 64
    n_pad = n_tot + pad_rows
    device = mods[0].weight.device

    q_chunks = []
    s_chunks = []
    with torch.no_grad():
        for m in mods:
            if _is_online_channelwise_fp8_linear(m):
                q_chunks.append(m.weight.data.contiguous())
                s_chunks.append(
                    m.channel_scale.reshape(-1, 1).to(torch.float32).contiguous()
                )
            else:
                mq, ms = sglang_per_token_quant_fp8(m.weight.data.contiguous())
                q_chunks.append(mq)
                s_chunks.append(ms)
        if pad_rows:
            q_chunks.append(
                torch.zeros((pad_rows, k_dim), dtype=torch.float8_e4m3fn, device=device)
            )
            s_chunks.append(
                torch.ones((pad_rows, 1), dtype=torch.float32, device=device)
            )

        prev_fp8 = getattr(attn, "_kimi_dsa_packed_fp8_info", None)
        if (
            prev_fp8 is not None
            and isinstance(prev_fp8[0], torch.Tensor)
            and isinstance(prev_fp8[1], torch.Tensor)
            and prev_fp8[0].shape == (n_pad, k_dim)
            and prev_fp8[0].device == device
            and prev_fp8[1].shape == (n_pad, 1)
            and prev_fp8[1].device == device
        ):
            w_fp8, w_sf = prev_fp8[0], prev_fp8[1]
            off = 0
            for q_part, s_part in zip(q_chunks, s_chunks):
                rows = q_part.shape[0]
                if w_fp8[off : off + rows].data_ptr() != q_part.data_ptr():
                    w_fp8[off : off + rows].copy_(q_part)
                if w_sf[off : off + rows].data_ptr() != s_part.data_ptr():
                    w_sf[off : off + rows].copy_(s_part)
                off += rows
        else:
            w_fp8 = torch.cat(q_chunks, dim=0).contiguous()
            w_sf = torch.cat(s_chunks, dim=0).contiguous()

    # Rebind >=64-row modules onto shared FP8 views to free BF16 duplicates.
    # Keep tiny weights_proj (e.g. N=32 < 64) untouched so prefill never hits N<64.
    off = 0
    for m in mods:
        n_m = m.weight.shape[0]
        if n_m >= 64:
            _bind_module_to_packed_fp8_slice(
                m, w_fp8[off : off + n_m], w_sf[off : off + n_m]
            )
        off += n_m

    wp = mods[-1]
    attn._kimi_dsa_packed_input_info = (None, n_qkv, n_g, n_k, n_w)
    attn._kimi_dsa_packed_fp8_info = (w_fp8, w_sf, n_tot, n_pad)
    attn._kimi_dsa_packed_wp_ptr = wp.weight.data.data_ptr()
    attn._kimi_dsa_packed_has_gate = include_gate
    indexer = getattr(attn, "indexer", None)
    if indexer is not None:
        indexer._kimi_packed_wk_gate = None
        indexer._wk_gate_weight = None
    return True


def pack_kimi_dsa_input_weights(attn: Any) -> bool:
    """Pack or in-place refresh DSA input weights during weight load/reload.

    Packs ``[fused_qkv_a_proj_with_mqa, (optional) g_proj, indexer.wk,
    indexer.weights_proj]`` along dim 0 into one persistent contiguous tensor.
    In BF16 mode rebinds each module's ``weight.data`` to its BF16 slice view;
    in FP8 mode (``SGLANG_SAIL_KIMI_DSA_PACKED_FP8=1``) packs mixed BF16 and
    online-FP8 (e.g. ``g_proj``) sources into one 64-aligned FP8 tensor and
    rebinds >=64-row modules to shared FP8 views so redundant BF16 copies are
    reclaimed while keeping CUDA Graph pointers invariant across reloads.
    """
    resolved = _resolve_packable_input_modules(attn)
    if resolved is None:
        attn._kimi_dsa_packed_input_info = None
        attn._kimi_dsa_packed_fp8_info = None
        attn._kimi_dsa_packed_has_gate = False
        return False
    mods, n_qkv, n_g, n_k, n_w, include_gate = resolved
    # During host-staged disk reload, OnlineChannelwiseFp8 modules temporarily
    # live on CPU until DefaultModelLoader.postprocess_weights finishes. Preserve
    # existing packed FP8 buffers so finish_reload_from_host quantizes into them
    # in place and finalize_kimi_dsa_weights_after_postprocess refreshes the tail.
    if any(getattr(m, "_reload_on_host", False) is True for m in mods):
        return False
    k_dim = mods[0].weight.shape[1]
    n_tot = n_qkv + n_g + n_k + n_w
    device = mods[0].weight.device

    if (
        is_kimi_dsa_packed_fp8_enabled()
        and device.type == "cuda"
        and all(m.weight.device == device for m in mods)
        and n_tot >= 64
        and k_dim % 16 == 0
    ):
        return _pack_kimi_dsa_input_weights_fp8(
            attn, mods, n_qkv, n_g, n_k, n_w, include_gate
        )

    # BF16 packed path requires all selected modules to be plain BF16.
    if not all(_is_plain_bf16_linear(m) for m in mods):
        attn._kimi_dsa_packed_input_info = None
        attn._kimi_dsa_packed_fp8_info = None
        attn._kimi_dsa_packed_has_gate = False
        return False

    existing = getattr(attn, "_kimi_dsa_packed_input_info", None)
    if (
        existing is not None
        and existing[0] is not None
        and existing[0].shape == (n_tot, k_dim)
        and existing[0].dtype == torch.bfloat16
        and existing[0].device == device
        and existing[1:] == (n_qkv, n_g, n_k, n_w)
    ):
        merged = existing[0]
        off = 0
        for m in mods:
            n_m = m.weight.shape[0]
            dst = merged[off : off + n_m]
            if m.weight.data.data_ptr() != dst.data_ptr():
                dst.copy_(m.weight.data)
                m.weight.data = dst
            off += n_m
    else:
        merged = torch.cat([m.weight.data for m in mods], dim=0).contiguous()
        off = 0
        for m in mods:
            n_m = m.weight.shape[0]
            m.weight.data = merged[off : off + n_m]
            off += n_m
    attn._kimi_dsa_packed_input_info = (merged, n_qkv, n_g, n_k, n_w)
    attn._kimi_dsa_packed_fp8_info = None
    attn._kimi_dsa_packed_has_gate = include_gate
    indexer = getattr(attn, "indexer", None)
    if indexer is not None:
        wk_gate_view = merged[n_qkv + n_g : n_tot]
        indexer._kimi_packed_wk_gate = wk_gate_view
        if getattr(indexer, "_wk_gate_weight", None) is not None:
            indexer._wk_gate_weight = wk_gate_view
    return True


def _get_valid_packed_input_info(
    attn: Any,
) -> Optional[Tuple[Optional[torch.Tensor], int, int, int, int]]:
    if not is_kimi_dsa_packed_proj_enabled():
        return None
    info = getattr(attn, "_kimi_dsa_packed_input_info", None)
    if info is None:
        return None
    merged, n_qkv, n_g, n_k, n_w = info
    qkv_a = getattr(attn, "fused_qkv_a_proj_with_mqa", None)
    indexer = getattr(attn, "indexer", None)
    if qkv_a is None or indexer is None:
        return None
    if merged is None:
        fp8_info = getattr(attn, "_kimi_dsa_packed_fp8_info", None)
        if fp8_info is None or not is_kimi_dsa_packed_fp8_enabled():
            return None
        w_fp8, w_sf = fp8_info[0], fp8_info[1]
        base_ptr = w_fp8.data_ptr()
        sf_base_ptr = w_sf.data_ptr()
        row_bytes = w_fp8.shape[1] * w_fp8.element_size()
        sf_row_bytes = w_sf.shape[1] * w_sf.element_size()
        qkv_s = getattr(qkv_a, "channel_scale", None)
        if (
            qkv_a.weight.data.data_ptr() != base_ptr
            or not isinstance(qkv_s, torch.Tensor)
            or qkv_s.data_ptr() != sf_base_ptr
        ):
            return None
        off = n_qkv
        if n_g > 0:
            g_proj = getattr(attn, "g_proj", None)
            g_s = getattr(g_proj, "channel_scale", None) if g_proj is not None else None
            if (
                g_proj is None
                or g_proj.weight.data.data_ptr() != base_ptr + off * row_bytes
                or not isinstance(g_s, torch.Tensor)
                or g_s.data_ptr() != sf_base_ptr + off * sf_row_bytes
            ):
                return None
            off += n_g
        if n_k >= 64:
            wk_s = getattr(indexer.wk, "channel_scale", None)
            if (
                indexer.wk.weight.data.data_ptr() != base_ptr + off * row_bytes
                or not isinstance(wk_s, torch.Tensor)
                or wk_s.data_ptr() != sf_base_ptr + off * sf_row_bytes
            ):
                return None
        wp_ptr = getattr(attn, "_kimi_dsa_packed_wp_ptr", None)
        if wp_ptr is not None and indexer.weights_proj.weight.data.data_ptr() != wp_ptr:
            return None
        return info
    base_ptr = merged.data_ptr()
    row_bytes = merged.shape[1] * merged.element_size()
    if qkv_a.weight.data.data_ptr() != base_ptr:
        return None
    off = n_qkv
    if n_g > 0:
        g_proj = getattr(attn, "g_proj", None)
        if (
            g_proj is None
            or g_proj.weight.data.data_ptr() != base_ptr + off * row_bytes
        ):
            return None
        off += n_g
    if indexer.wk.weight.data.data_ptr() != base_ptr + off * row_bytes:
        return None
    off += n_k
    if indexer.weights_proj.weight.data.data_ptr() != base_ptr + off * row_bytes:
        return None
    return info


try:
    import triton as _triton
    import triton.language as _tl

    @_triton.jit
    def _split_kimi_packed_4way_kernel(
        src_ptr,
        o0_ptr,
        o1_ptr,
        o2_ptr,
        o3_ptr,
        T,
        stride_src,
        n0: _tl.constexpr,
        n1: _tl.constexpr,
        n2: _tl.constexpr,
        n3: _tl.constexpr,
        BLOCK_M: _tl.constexpr,
        BLOCK_N: _tl.constexpr,
    ):
        pid_m = _tl.program_id(0)
        pid_n = _tl.program_id(1)
        c_start = pid_n * BLOCK_N
        rows = (pid_m * BLOCK_M + _tl.arange(0, BLOCK_M)).to(_tl.int64)
        rmask = rows < T
        cols = c_start + _tl.arange(0, BLOCK_N)
        total = n0 + n1 + n2 + n3
        cmask = cols < total
        vals = _tl.load(
            src_ptr + rows[:, None] * stride_src + cols[None, :],
            mask=rmask[:, None] & cmask[None, :],
        )
        if c_start + BLOCK_N <= n0:
            _tl.store(
                o0_ptr + rows[:, None] * n0 + cols[None, :],
                vals,
                mask=rmask[:, None],
            )
        elif n1 > 0 and c_start >= n0 and c_start + BLOCK_N <= n0 + n1:
            _tl.store(
                o1_ptr + rows[:, None] * n1 + (cols[None, :] - n0),
                vals,
                mask=rmask[:, None],
            )
        elif c_start >= n0 + n1 and c_start + BLOCK_N <= n0 + n1 + n2:
            _tl.store(
                o2_ptr + rows[:, None] * n2 + (cols[None, :] - n0 - n1),
                vals,
                mask=rmask[:, None],
            )
        elif c_start >= n0 + n1 + n2:
            _tl.store(
                o3_ptr + rows[:, None] * n3 + (cols[None, :] - n0 - n1 - n2),
                vals,
                mask=rmask[:, None] & cmask[None, :],
            )
        else:
            c0 = cols[None, :]
            r0 = rows[:, None]
            _tl.store(o0_ptr + r0 * n0 + c0, vals, mask=rmask[:, None] & (c0 < n0))
            if n1 > 0:
                _tl.store(
                    o1_ptr + r0 * n1 + (c0 - n0),
                    vals,
                    mask=rmask[:, None] & (c0 >= n0) & (c0 < n0 + n1),
                )
            _tl.store(
                o2_ptr + r0 * n2 + (c0 - n0 - n1),
                vals,
                mask=rmask[:, None] & (c0 >= n0 + n1) & (c0 < n0 + n1 + n2),
            )
            _tl.store(
                o3_ptr + r0 * n3 + (c0 - n0 - n1 - n2),
                vals,
                mask=rmask[:, None] & (c0 >= n0 + n1 + n2) & (c0 < total),
            )

    @_triton.jit
    def _split_and_norm_kimi_packed_kernel(
        src_ptr,
        q_w_ptr,
        kv_w_ptr,
        kn_w_ptr,
        kn_b_ptr,
        q_out_ptr,
        q_fp8_out_ptr,
        q_sf_out_ptr,
        kv_out_ptr,
        kpe_out_ptr,
        g_out_ptr,
        kidx_out_ptr,
        w_out_ptr,
        T,
        stride_src,
        q_eps,
        kv_eps,
        kn_eps,
        N_Q: _tl.constexpr,
        N_KV: _tl.constexpr,
        N_KPE: _tl.constexpr,
        N_G: _tl.constexpr,
        N_KIDX: _tl.constexpr,
        N_W: _tl.constexpr,
        BLOCK_G: _tl.constexpr,
        EMIT_Q_FP8: _tl.constexpr,
    ):
        row = _tl.program_id(0).to(_tl.int64)
        pid_n = _tl.program_id(1)
        row_base = src_ptr + row * stride_src

        if pid_n == 0:
            oq = _tl.arange(0, 2048)
            mq = oq < N_Q
            xq = _tl.load(row_base + oq, mask=mq, other=0.0).to(_tl.float32)
            wq = _tl.load(q_w_ptr + oq, mask=mq, other=0.0).to(_tl.float32)
            vq = _tl.sum(xq * xq, axis=0) / N_Q
            yq_f32 = xq * _tl.rsqrt(vq + q_eps) * wq
            yq = yq_f32.to(_tl.bfloat16)
            _tl.store(q_out_ptr + row * N_Q + oq, yq, mask=mq)
            if EMIT_Q_FP8:
                q_abs = _tl.where(mq, _tl.abs(yq_f32), 0.0)
                q_amax = _tl.max(q_abs, axis=0)
                q_scale = _tl.maximum(q_amax / 448.0, 1e-12)
                yq_fp8 = _tl.minimum(_tl.maximum(yq_f32 / q_scale, -448.0), 448.0).to(
                    _tl.float8e4nv
                )
                _tl.store(q_fp8_out_ptr + row * N_Q + oq, yq_fp8, mask=mq)
                _tl.store(q_sf_out_ptr + row, q_scale)
        elif pid_n == 1:
            okv = _tl.arange(0, 512)
            xkv = _tl.load(row_base + N_Q + okv).to(_tl.float32)
            wkv = _tl.load(kv_w_ptr + okv).to(_tl.float32)
            vkv = _tl.sum(xkv * xkv, axis=0) / N_KV
            ykv = (xkv * _tl.rsqrt(vkv + kv_eps) * wkv).to(_tl.bfloat16)
            _tl.store(kv_out_ptr + row * N_KV + okv, ykv)
            op = _tl.arange(0, 64)
            kpe = _tl.load(row_base + N_Q + N_KV + op)
            _tl.store(kpe_out_ptr + row * N_KPE + op, kpe)
        elif pid_n == 2:
            k_base = N_Q + N_KV + N_KPE + N_G
            okn = _tl.arange(0, 128)
            xkn = _tl.load(row_base + k_base + okn).to(_tl.float32)
            mkn = _tl.sum(xkn, axis=0) / N_KIDX
            xc = xkn - mkn
            vkn = _tl.sum(xc * xc, axis=0) / N_KIDX
            wkn = _tl.load(kn_w_ptr + okn).to(_tl.float32)
            bkn = _tl.load(kn_b_ptr + okn).to(_tl.float32)
            ykn = (xc * _tl.rsqrt(vkn + kn_eps) * wkn + bkn).to(_tl.bfloat16)
            _tl.store(kidx_out_ptr + row * N_KIDX + okn, ykn)
            ow = _tl.arange(0, 32)
            wv = _tl.load(row_base + k_base + N_KIDX + ow)
            _tl.store(w_out_ptr + row * N_W + ow, wv)
        else:
            g_chunk = pid_n - 3
            og = g_chunk * BLOCK_G + _tl.arange(0, BLOCK_G)
            mg = og < N_G
            gv = _tl.load(row_base + (N_Q + N_KV + N_KPE) + og, mask=mg)
            _tl.store(g_out_ptr + row * N_G + og, gv, mask=mg)
except Exception:
    _triton = None
    _split_kimi_packed_4way_kernel = None
    _split_and_norm_kimi_packed_kernel = None


def _split_kimi_packed_contiguous(
    packed: torch.Tensor, n_qkv: int, n_g: int, n_k: int, n_w: int
) -> Tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor, torch.Tensor]:
    """Split packed ``[T, n_qkv + n_g + n_k + n_w]`` into contiguous 2D tensors.

    Downstream PPU kernels (RMSNorm, LayerNorm, mla_output_gate) require
    row-contiguous 2D inputs; a single Triton split kernel keeps total copy
    overhead to ~2.5-4.5 us across all serving batch sizes.
    """
    t_rows = packed.shape[0]
    if _split_kimi_packed_4way_kernel is not None and packed.is_cuda and t_rows > 0:
        o0 = torch.empty((t_rows, n_qkv), dtype=packed.dtype, device=packed.device)
        o1 = (
            torch.empty((t_rows, n_g), dtype=packed.dtype, device=packed.device)
            if n_g > 0
            else o0
        )
        o2 = torch.empty((t_rows, n_k), dtype=packed.dtype, device=packed.device)
        o3 = torch.empty((t_rows, n_w), dtype=packed.dtype, device=packed.device)
        block_m, block_n = 16, 64
        grid = (
            _triton.cdiv(t_rows, block_m),
            _triton.cdiv(n_qkv + n_g + n_k + n_w, block_n),
        )
        _split_kimi_packed_4way_kernel[grid](
            packed,
            o0,
            o1,
            o2,
            o3,
            t_rows,
            packed.stride(0),
            n_qkv,
            n_g,
            n_k,
            n_w,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
        )
        return o0, (o1 if n_g > 0 else None), o2, o3

    qkv_out = packed[:, :n_qkv].contiguous()
    off = n_qkv
    g_out = packed[:, off : off + n_g].contiguous() if n_g > 0 else None
    off += n_g
    k_out = packed[:, off : off + n_k].contiguous()
    w_out = packed[:, off + n_k : off + n_k + n_w].contiguous()
    return qkv_out, g_out, k_out, w_out


def _can_fuse_split_and_norms(
    attn: Any, packed: torch.Tensor, n_qkv: int, n_k: int, n_w: int
) -> bool:
    if (
        _split_and_norm_kimi_packed_kernel is None
        or not packed.is_cuda
        or packed.shape[0] <= 0
    ):
        return False
    if (
        getattr(attn, "q_lora_rank", None) != 1536
        or getattr(attn, "kv_lora_rank", None) != 512
        or getattr(attn, "qk_rope_head_dim", None) != 64
        or n_qkv != 2112
        or n_k != 128
        or n_w != 32
    ):
        return False
    qn = getattr(attn, "q_a_layernorm", None)
    kvn = getattr(attn, "kv_a_layernorm", None)
    indexer = getattr(attn, "indexer", None)
    kn = getattr(indexer, "k_norm", None) if indexer is not None else None
    if qn is None or kvn is None or kn is None:
        return False
    if (
        qn.__class__.__name__ != "RMSNorm"
        or kvn.__class__.__name__ != "RMSNorm"
        or not (
            isinstance(kn, torch.nn.LayerNorm) or kn.__class__.__name__ == "LayerNorm"
        )
    ):
        return False
    qw = getattr(qn, "weight", None)
    kvw = getattr(kvn, "weight", None)
    knw = getattr(kn, "weight", None)
    knb = getattr(kn, "bias", None)
    dev = packed.device
    if not (
        isinstance(qw, torch.Tensor)
        and qw.device == dev
        and qw.shape == (1536,)
        and qw.is_contiguous()
        and isinstance(kvw, torch.Tensor)
        and kvw.device == dev
        and kvw.shape == (512,)
        and kvw.is_contiguous()
        and isinstance(knw, torch.Tensor)
        and knw.device == dev
        and knw.shape == (128,)
        and knw.is_contiguous()
        and isinstance(knb, torch.Tensor)
        and knb.device == dev
        and knb.shape == (128,)
        and knb.is_contiguous()
    ):
        return False
    return True


def can_use_kimi_dsa_prequant_input(attn: Any) -> bool:
    """Whether ``attn`` can consume prequantized ``(x_fp8, x_sf)`` from decode AG.

    Requires packed FP8 weights to cover all input consumers (including ``g_proj``
    when output gate is enabled) and fused split+3-norm preconditions to hold so
    no downstream module needs BF16 ``hidden_states``.
    """
    if (
        not is_kimi_dsa_packed_proj_enabled()
        or not is_kimi_dsa_packed_fp8_enabled()
        or is_in_kimi_piecewise_or_breakable_cuda_graph()
    ):
        return False
    if getattr(attn, "use_output_gate", False) and not getattr(
        attn, "_kimi_dsa_packed_has_gate", False
    ):
        return False
    fp8_info = getattr(attn, "_kimi_dsa_packed_fp8_info", None)
    packed_info = _get_valid_packed_input_info(attn)
    if fp8_info is None or packed_info is None:
        return False
    _, n_qkv, _, n_k, n_w = packed_info
    indexer = getattr(attn, "indexer", None)
    if indexer is None or getattr(indexer, "use_dsa_indexer_fusion", False):
        return False
    wp = getattr(indexer, "weights_proj", None)
    if wp is not None and getattr(wp, "lora_A", None) is not None:
        return False
    return _can_fuse_split_and_norms(attn, fp8_info[0], n_qkv, n_k, n_w)


def _peek_matching_prequant_input(
    attn: Any, hidden_states: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    prequant = attn.__dict__.get("_kimi_prequant_input", None)
    if (
        prequant is not None
        and isinstance(prequant, tuple)
        and len(prequant) == 2
        and isinstance(prequant[0], torch.Tensor)
        and isinstance(prequant[1], torch.Tensor)
        and prequant[0].data_ptr() == hidden_states.data_ptr()
        and prequant[0].shape == hidden_states.shape
    ):
        return prequant[0], prequant[1]
    return None


def _pop_matching_prequant_input(
    attn: Any, hidden_states: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    matched = _peek_matching_prequant_input(attn, hidden_states)
    if matched is not None:
        attn.__dict__.pop("_kimi_prequant_input", None)
    return matched


def _run_kimi_packed_linear(
    attn: Any,
    hidden_states: torch.Tensor,
    w_pack: Optional[torch.Tensor],
    *,
    prequant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
) -> torch.Tensor:
    fp8_info = getattr(attn, "_kimi_dsa_packed_fp8_info", None)
    if (
        fp8_info is not None
        and hidden_states.is_cuda
        and is_kimi_dsa_packed_fp8_enabled()
    ):
        w_fp8, w_sf, n_tot, n_pad = fp8_info[:4]
        if hidden_states.shape[0] == 0:
            return hidden_states.new_empty((0, n_tot), dtype=torch.bfloat16)
        from sglang.srt.layers.quantization.fp8_utils import gemm_nt_f8f8bf16

        if prequant is not None:
            xq, xs = prequant
            if not xq.is_contiguous():
                xq = xq.contiguous()
            if xs.ndim != 2 or xs.shape[1] != 1:
                xs = xs.reshape(-1, 1)
            if not xs.is_contiguous():
                xs = xs.contiguous()
        else:
            from sglang.kernels.ops.quantization.fp8_kernel import (
                sglang_per_token_quant_fp8,
            )

            xq, xs = sglang_per_token_quant_fp8(hidden_states.contiguous())
        out_pad = hidden_states.new_empty(
            (hidden_states.shape[0], n_pad), dtype=torch.bfloat16
        )
        gemm_nt_f8f8bf16(xq, xs, w_fp8, w_sf, out_pad)
        return out_pad[:, :n_tot] if n_pad != n_tot else out_pad
    assert w_pack is not None
    return torch.nn.functional.linear(hidden_states, w_pack)


def _split_and_norm_kimi_packed(
    packed: torch.Tensor, attn: Any, n_g: int, *, emit_q_fp8: bool = False
) -> Tuple[
    torch.Tensor,
    Optional[torch.Tensor],
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    Optional[torch.Tensor],
    torch.Tensor,
    torch.Tensor,
]:
    """Single fused Triton kernel: split packed GEMM output + 3 exact norms.

    Replaces the 4-way split + q_a_layernorm + kv_a_layernorm + alt_stream
    fork/join + indexer.k_norm (FP32 LayerNorm) with one kernel launch, and
    optionally emits per-token FP8 quantized q_lora directly from registers.
    """
    t_rows = packed.shape[0]
    q_norm = attn.q_a_layernorm
    kv_norm = attn.kv_a_layernorm
    k_norm = attn.indexer.k_norm
    q_out = torch.empty((t_rows, 1536), dtype=packed.dtype, device=packed.device)
    q_fp8_out = (
        torch.empty((t_rows, 1536), dtype=torch.float8_e4m3fn, device=packed.device)
        if emit_q_fp8
        else q_out
    )
    q_sf_out = (
        torch.empty((t_rows, 1), dtype=torch.float32, device=packed.device)
        if emit_q_fp8
        else q_out
    )
    kv_out = torch.empty((t_rows, 512), dtype=packed.dtype, device=packed.device)
    kpe_out = torch.empty((t_rows, 64), dtype=packed.dtype, device=packed.device)
    g_out = (
        torch.empty((t_rows, n_g), dtype=packed.dtype, device=packed.device)
        if n_g > 0
        else q_out
    )
    kidx_out = torch.empty((t_rows, 128), dtype=packed.dtype, device=packed.device)
    w_out = torch.empty((t_rows, 32), dtype=packed.dtype, device=packed.device)
    block_g = 512
    n_blocks = 3 + (_triton.cdiv(n_g, block_g) if n_g > 0 else 0)
    kn_eps = float(getattr(k_norm, "eps", getattr(k_norm, "variance_epsilon", 1e-6)))
    _split_and_norm_kimi_packed_kernel[(t_rows, n_blocks)](
        packed,
        q_norm.weight,
        kv_norm.weight,
        k_norm.weight,
        k_norm.bias,
        q_out,
        q_fp8_out,
        q_sf_out,
        kv_out,
        kpe_out,
        g_out,
        kidx_out,
        w_out,
        t_rows,
        packed.stride(0),
        float(q_norm.variance_epsilon),
        float(kv_norm.variance_epsilon),
        kn_eps,
        N_Q=1536,
        N_KV=512,
        N_KPE=64,
        N_G=n_g,
        N_KIDX=128,
        N_W=32,
        BLOCK_G=block_g,
        EMIT_Q_FP8=emit_q_fp8,
        num_warps=4,
    )
    return (
        q_out,
        (q_fp8_out if emit_q_fp8 else None),
        (q_sf_out if emit_q_fp8 else None),
        kv_out,
        kpe_out,
        (g_out if n_g > 0 else None),
        kidx_out,
        w_out,
    )


def run_kimi_dsa_packed_input_proj(
    attn: Any, hidden_states: torch.Tensor
) -> Optional[torch.Tensor]:
    """Run pre-packed input GEMM (BF16 or FP8), stash contiguous gate/indexer outputs, return full qkv_latent."""
    if is_in_kimi_piecewise_or_breakable_cuda_graph():
        return None
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        return None
    prequant = _peek_matching_prequant_input(attn, hidden_states)
    if prequant is None and hidden_states.dtype != torch.bfloat16:
        return None
    packed_info = _get_valid_packed_input_info(attn)
    if packed_info is None:
        return None
    w_pack, n_qkv, n_g, n_k, n_w = packed_info
    if w_pack is None and not (
        is_kimi_dsa_packed_fp8_enabled()
        and getattr(attn, "_kimi_dsa_packed_fp8_info", None) is not None
        and hidden_states.is_cuda
    ):
        return None
    if prequant is not None:
        _pop_matching_prequant_input(attn, hidden_states)
    packed = _run_kimi_packed_linear(attn, hidden_states, w_pack, prequant=prequant)
    x_ptr = hidden_states.data_ptr()
    x_rows = hidden_states.shape[0]
    qkv_out, g_out, k_out, w_out = _split_kimi_packed_contiguous(
        packed, n_qkv, n_g, n_k, n_w
    )
    attn._kimi_packed_gate = (g_out, x_ptr, x_rows) if g_out is not None else None
    attn.indexer._kimi_packed_kw = (k_out, w_out, x_ptr, x_rows, False)
    return qkv_out


def run_kimi_dsa_packed_input_proj_with_norms(
    attn: Any, hidden_states: torch.Tensor
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Run pre-packed input GEMM (FP8 W8A8 or BF16) + fused Split & 3-Norm kernel.

    Accepts either BF16 ``hidden_states`` or prequantized FP8 input stashed via
    ``attn._kimi_prequant_input`` (from ``SGLANG_SAIL_DECODE_QUANT_BEFORE_AG``).
    Returns ``(q_normed [T, 1536], k_nope_normed [T, 512], k_pe_raw [T, 64])``
    directly to ``forward_mla.py`` while stashing contiguous gate, pre-normed
    indexer ``(k_idx, w_out)``, and (when FP8 ``q_b_proj_qrep`` is prepared)
    register-fused per-token FP8 ``(q_fp8, q_sf)``.
    """
    if is_in_kimi_piecewise_or_breakable_cuda_graph():
        return None
    if not isinstance(hidden_states, torch.Tensor) or hidden_states.ndim != 2:
        return None
    prequant = _peek_matching_prequant_input(attn, hidden_states)
    if prequant is None and hidden_states.dtype != torch.bfloat16:
        return None
    packed_info = _get_valid_packed_input_info(attn)
    if packed_info is None:
        return None
    w_pack, n_qkv, n_g, n_k, n_w = packed_info
    if w_pack is None and not (
        is_kimi_dsa_packed_fp8_enabled()
        and getattr(attn, "_kimi_dsa_packed_fp8_info", None) is not None
        and hidden_states.is_cuda
    ):
        return None
    if not _can_fuse_split_and_norms(attn, hidden_states, n_qkv, n_k, n_w):
        return None
    if prequant is not None:
        _pop_matching_prequant_input(attn, hidden_states)
    log_kimi_dsa_path_once(
        f"packed_norms:fp8={w_pack is None}:prequant={prequant is not None}",
        f"Packed Pre-Attention + 3-Norm active (fp8={w_pack is None}, prequant_ag={prequant is not None}, n_g={n_g})",
    )
    packed = _run_kimi_packed_linear(attn, hidden_states, w_pack, prequant=prequant)
    x_ptr = hidden_states.data_ptr()
    x_rows = hidden_states.shape[0]
    emit_q_fp8 = getattr(attn, "_kimi_mega_qb_qrep_fp8", None) is not None
    q_out, q_fp8, q_sf, kv_out, kpe_out, g_out, kidx_out, w_out = (
        _split_and_norm_kimi_packed(packed, attn, n_g, emit_q_fp8=emit_q_fp8)
    )
    attn._kimi_packed_gate = (g_out, x_ptr, x_rows) if g_out is not None else None
    attn._kimi_mega_q_lora_fp8 = (
        (q_fp8, q_sf, q_out.data_ptr(), x_rows)
        if q_fp8 is not None and q_sf is not None
        else None
    )
    attn.indexer._kimi_packed_kw = (kidx_out, w_out, x_ptr, x_rows, True)
    return q_out, kv_out, kpe_out


def refresh_kimi_mega_q_b_proj_fp8_from_local(attn: Any, dcp_group: Any = None) -> bool:
    """Refresh reclaimed FP8 ``q_b_proj_qrep`` in place from local ``q_b_proj`` shard."""
    if (
        not is_kimi_mega_qb_fp8_enabled()
        or getattr(attn, "_kimi_mega_qb_qrep_fp8", None) is None
        or getattr(attn, "_kimi_mega_qb_qrep_sf", None) is None
    ):
        return False
    if getattr(attn, "q_b_proj_qrep_weight", None) is not None:
        return prepare_kimi_mega_q_b_proj_fp8(attn, drop_bf16_replica=False)
    qp = getattr(attn, "q_b_proj", None)
    local_w = getattr(qp, "weight", None) if qp is not None else None
    if (
        not isinstance(local_w, torch.Tensor)
        or not local_w.is_cuda
        or local_w.dtype != torch.bfloat16
    ):
        return False
    if dcp_group is None:
        from sglang.srt.runtime_context import get_parallel

        dcp_group = get_parallel().dcp_group
    if dcp_group is None:
        return False
    if hasattr(dcp_group, "all_reduce") and getattr(dcp_group, "world_size", 1) > 1:
        ready = torch.ones((1,), dtype=torch.int32, device=local_w.device)
        reduced = dcp_group.all_reduce(ready)
        if reduced is not None and int(reduced.item()) < int(dcp_group.world_size):
            return False
    gathered = dcp_group.all_gather(local_w.data.contiguous(), dim=0)
    attn.q_b_proj_qrep_weight = gathered
    try:
        return prepare_kimi_mega_q_b_proj_fp8(attn, drop_bf16_replica=True)
    finally:
        if getattr(attn, "_kimi_mega_qb_qrep_fp8", None) is not None:
            attn.q_b_proj_qrep_weight = None


def finalize_kimi_dsa_weights_after_postprocess(model: Any) -> None:
    """Refresh Kimi DSA packed weights and FP8 q_b_proj replicas after postprocess.

    Runs at the end of ``DefaultModelLoader.postprocess_weights`` so both initial
    loads with ``SGLANG_SAIL_KIMI_DENSE_W8A8=1`` and ``host_staged_reload_context``
    disk reloads refresh all slices (including BF16 ``weights_proj`` and reclaimed
    ``q_b_proj_qrep``) in place with CUDA-Graph-invariant pointers.
    """
    do_pack = is_kimi_dsa_packed_proj_enabled()
    do_qb = is_kimi_mega_qb_fp8_enabled()
    if not (do_pack or do_qb):
        return
    inner = getattr(model, "model", None)
    layers = getattr(inner, "layers", None)
    if layers is None:
        return
    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        if attn is None or getattr(attn, "indexer", None) is None:
            continue
        if do_pack:
            pack_kimi_dsa_input_weights(attn)
        if do_qb and getattr(attn, "_kimi_mega_qb_qrep_fp8", None) is not None:
            refresh_kimi_mega_q_b_proj_fp8_from_local(attn)


def clear_kimi_dsa_packed_stash(attn: Any, forward_batch: Any = None) -> None:
    """Clear any unconsumed packed/born-Q stash views at the end of a layer call."""
    attn.__dict__.pop("_kimi_packed_gate", None)
    attn.__dict__.pop("_kimi_mega_q_lora_fp8", None)
    attn.__dict__.pop("_kimi_prequant_input", None)
    indexer = getattr(attn, "indexer", None)
    if indexer is not None:
        indexer.__dict__.pop("_kimi_packed_kw", None)
    if forward_batch is not None:
        backend = getattr(forward_batch, "attn_backend", None)
        if backend is not None:
            unwrapped = getattr(backend, "full_attn_backend", backend)
            if hasattr(unwrapped, "_select_backend"):
                unwrapped = unwrapped._select_backend(forward_batch.forward_mode)
            for candidate in (
                backend,
                unwrapped,
                getattr(backend, "primary", None),
                getattr(backend, "attn_backend", None),
            ):
                if candidate is not None and hasattr(
                    candidate, "sail_q8_clear_born_q_stash"
                ):
                    candidate.sail_q8_clear_born_q_stash()
