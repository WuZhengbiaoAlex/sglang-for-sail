from __future__ import annotations

import logging
from numbers import Integral
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kernels.kernel_backend import (
    LinearAttnKernelBase,
)
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.log_utils import print_info_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata

# FlashKDA chunk size. Sequences shorter than this fall back to Triton.
_FLASHKDA_CHUNK_SIZE = 64

# FlashKDA's max sequence length, Batches whose longest sequence exceeds this
# fall back to Triton for the whole batch.
_FLASHKDA_MAX_SEQ_LEN = 2048


def ppu_pla_prefill_gate_open() -> bool:
    """Whether KDA prefill/extend may run on the PPU SAIL PLA kernel.

    Same gate as the decode fast-path: SGLANG_SAIL_PLA_CUDA (SAIL PLA master
    gate; SGLANG_SAIL_FLA_CUDA is its deprecated alias), which defaults to True
    on PPU. Off-PPU this is always False -- other platforms use the external
    ``flash_kda`` package instead of PLA.
    """
    if not is_sail():
        return False
    return envs.SGLANG_SAIL_PLA_CUDA.get()


def _pla_host_offsets(
    seq_lens_cpu: Optional[list],
    query_start_loc: torch.Tensor,
    num_tokens: int,
) -> Optional[tuple[int, ...]]:
    """Build trusted offsets only from the current packed batch's CPU lengths."""
    if not isinstance(seq_lens_cpu, (list, tuple)) or not seq_lens_cpu:
        return None
    if len(seq_lens_cpu) + 1 != query_start_loc.numel():
        return None

    offsets = [0]
    for length in seq_lens_cpu:
        # Do not coerce tensor scalars (possibly on device) or fractional values.
        if not isinstance(length, Integral) or isinstance(length, bool) or length < 0:
            return None
        offsets.append(offsets[-1] + int(length))
    # KDAAttnBackend trims physical padding before calling this adapter. If CPU
    # metadata describes another slice/batch, retain the device-only path.
    if offsets[-1] != num_tokens:
        return None
    return tuple(offsets)


def _load_flash_kda():
    """Import the optional ``flash_kda`` CUTLASS module."""
    try:
        import flash_kda
    except ImportError as e:
        raise ImportError(
            "The 'flashkda' KDA prefill backend requires the flash_kda module, "
            "which is not installed. Install it from source:\n"
            "    pip install git+https://github.com/MoonshotAI/FlashKDA.git"
        ) from e
    return flash_kda


def _triton_fallback(
    q,
    k,
    v,
    g,
    beta,
    ssm_states,
    cache_indices,
    query_start_loc,
    A_log=None,
    dt_bias=None,
    lower_bound=None,
    beta_is_raw=False,
    return_intermediate_states=False,
    track_state=None,
    track_chunk_idx=None,
):
    """Fall back to the Triton chunk_kda kernel (handles all preprocessing).

    `g` is the RAW gate; chunk_kda applies the gate activation internally when
    A_log is provided, so A_log/dt_bias/lower_bound must be threaded through too
    -- otherwise the fallback silently skips activation. chunk_kda updates the
    ssm state in-place via cache_indices and returns only the output tensor
    (or (output, h) when return_intermediate_states is set).
    """
    from sglang.kernels.ops.attention.fla.kda import chunk_kda

    return chunk_kda(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        initial_state=ssm_states,
        initial_state_indices=cache_indices,
        use_qk_l2norm_in_kernel=True,
        cu_seqlens=query_start_loc,
        A_log=A_log,
        dt_bias=dt_bias,
        lower_bound=lower_bound,
        beta_is_raw=beta_is_raw,
        output_intermediate_states=return_intermediate_states,
        track_state=track_state,
        track_chunk_idx=track_chunk_idx,
    )


class FlashKDAKernel(LinearAttnKernelBase):
    """FlashKDA (MoonshotAI) fully-fused CUTLASS KDA prefill backend.

    Wraps the external ``flash_kda`` package (https://github.com/MoonshotAI/FlashKDA).

    FlashKDA fuses q/k L2 norm, beta sigmoid, and the KDA gate *inside* the
    kernel, so we pass RAW tensors plus ``A_log``/``dt_bias``/``lower_bound``.
    It is prefill-only, bf16, K == V == 128, HV == H (no GVA), and requires the
    safe (bounded) gate (``lower_bound`` set). The non-safe path and sequences
    outside [chunk_size, max_seq_len] fall back to Triton ``chunk_kda``.
    Requires an SM90+ GPU with the ``flash_kda`` package.
    """

    # Tracked batches always take the Triton fallback, which forwards the
    # fp32 snapshot arguments (see _triton_fallback).
    supports_track_state_snapshot: bool = True
    # FlashKDA applies sigmoid(beta) inside the kernel, so prefill callers can
    # pass raw pre-sigmoid beta logits with beta_is_raw=True.
    supports_raw_beta: bool = True
    # SAIL native ReplaySSM TC-WY target_verify supports the safe (lower-bounded) gate.
    supports_safe_gate_verify: bool = True

    def target_verify(
        self,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        intermediate_states_buffer: torch.Tensor,
        intermediate_state_indices: torch.Tensor,
        cache_steps: int,
        retrieve_parent_token: Optional[torch.Tensor],
        lower_bound: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        """SAIL native ReplaySSM TC-WY target_verify for dense draft chains."""
        num_heads = q.shape[2]
        if (
            q.ndim == 4
            and a.ndim == 3
            and a.shape == (q.shape[0], q.shape[1], num_heads * 128)
        ):
            a = a.view(q.shape)
        tc_wy_mode = envs.SGLANG_SAIL_KDA_VERIFY_TC_WY.get()
        if kwargs.get("native_correction") is not None:
            if retrieve_parent_token is not None or lower_bound is None:
                raise ValueError("SAIL ReplaySSM requires a linear safe-gate chain")
            if (
                tc_wy_mode > 0
                and is_sail()
                and ssm_states.dtype == torch.bfloat16
                and 1 <= cache_steps <= 8
                and q.ndim == 4
                and q.shape[0] == 1
                and q.shape[3] == 128
            ):
                from sglang.kernels.jit.kda_replayssm_ppu import (
                    target_verify as sail_target_verify,
                )

                if not getattr(self, "_tc_wy_replayssm_logged", False):
                    logger.info(
                        "SAIL KDA WY Tensor-Core ReplaySSM verify active: H=%s T=%s mode=%s",
                        num_heads,
                        cache_steps,
                        "fast_bf16" if tc_wy_mode == 2 else "exact_split_bf16",
                    )
                    self._tc_wy_replayssm_logged = True
                return sail_target_verify(
                    q=q,
                    k=k,
                    v=v,
                    a=a,
                    b=b,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    correction=kwargs["native_correction"],
                    key=kwargs["native_key"],
                    decay=kwargs["native_decay"],
                    lower_bound=lower_bound,
                    retrieve_parent_token=retrieve_parent_token,
                    fast_bf16=(tc_wy_mode == 2),
                    allow_lazy=bool(kwargs.get("allow_lazy", True)),
                )
            raise ValueError(
                "SAIL native KDA ReplaySSM verify requires SGLANG_SAIL_KDA_VERIFY_TC_WY > 0, "
                "BF16 ssm_states, 1 <= cache_steps <= 8, and [1, seq_len, H, 128] q layout."
            )
        from sglang.srt.layers.attention.linear.kernels.kda_triton import (
            TritonKDAKernel,
        )

        return TritonKDAKernel().target_verify(
            A_log=A_log,
            dt_bias=dt_bias,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            intermediate_states_buffer=intermediate_states_buffer,
            intermediate_state_indices=intermediate_state_indices,
            cache_steps=cache_steps,
            retrieve_parent_token=retrieve_parent_token,
            lower_bound=lower_bound,
            **kwargs,
        )

    def decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        A_log: torch.Tensor,
        dt_bias: torch.Tensor,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        **kwargs,
    ) -> torch.Tensor:
        raise NotImplementedError("FlashKDAKernel only supports prefill (extend)")

    def extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        extend_seq_lens_cpu: Optional[list] = None,
        is_spec_decode: bool = False,
        beta_is_raw: bool = False,
        return_intermediate_states: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        # The fused kernel cannot expose per-chunk states (h), which the mamba
        # radix extra_buffer track path needs. On SAIL PPU with PLA enabled:
        #   1) Prefer native single-call fast-track PLA (parallel CP/nows
        #      recurrence with inline checkpoint export) when available.
        #   2) Otherwise fall back to splitting unaligned tracked extends at
        #      their 64-aligned checkpoint boundary so both segments stay on
        #      flashkda_fwd.
        # On other platforms (or when PLA is disabled), fall back to Triton.
        track_state = kwargs.get("track_state")
        track_chunk_idx = kwargs.get("track_chunk_idx")
        track_chunk_idx_cpu = kwargs.get("track_chunk_idx_cpu")
        use_sail_native_track = (
            return_intermediate_states
            and self._can_sail_pla_native_track(
                lower_bound=lower_bound,
                is_spec_decode=is_spec_decode,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
            )
        )
        use_sail_split_track = (
            return_intermediate_states
            and not use_sail_native_track
            and self._can_sail_pla_split_track(
                q=q,
                lower_bound=lower_bound,
                is_spec_decode=is_spec_decode,
                query_start_loc=query_start_loc,
                cache_indices=cache_indices,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                track_state=track_state,
                track_chunk_idx_cpu=track_chunk_idx_cpu,
            )
        )
        reason = (
            None
            if (use_sail_native_track or use_sail_split_track)
            else self._fallback_reason(
                lower_bound,
                is_spec_decode,
                query_start_loc,
                extend_seq_lens_cpu,
                return_intermediate_states,
            )
        )
        if reason is not None:
            print_info_once(
                "KDA extend uses the community Triton chunk kernel: " + reason + "."
            )
            return _triton_fallback(
                q,
                k,
                v,
                g,
                beta,
                ssm_states,
                cache_indices,
                query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                return_intermediate_states=return_intermediate_states,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
            )

        if use_sail_native_track:
            return self._flashkda_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                req_pool_indices_cpu=kwargs.get("req_pool_indices_cpu"),
                pla_prefill_metadata=kwargs.get("pla_prefill_metadata"),
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
            )

        if use_sail_split_track:
            return self._flashkda_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                beta_is_raw=beta_is_raw,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                req_pool_indices_cpu=kwargs.get("req_pool_indices_cpu"),
                pla_prefill_metadata=kwargs.get("pla_prefill_metadata"),
                track_state=track_state,
                track_chunk_idx_cpu=track_chunk_idx_cpu,
            )

        return self._flashkda_extend(
            q,
            k,
            v,
            g,
            beta,
            ssm_states=ssm_states,
            cache_indices=cache_indices,
            query_start_loc=query_start_loc,
            A_log=A_log,
            dt_bias=dt_bias,
            lower_bound=lower_bound,
            beta_is_raw=beta_is_raw,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            req_pool_indices_cpu=kwargs.get("req_pool_indices_cpu"),
            pla_prefill_metadata=kwargs.get("pla_prefill_metadata"),
        )

    @staticmethod
    def _sail_pla_supports_fast_track() -> bool:
        try:
            from pla.prefill import flashkdapro
        except Exception:
            return False
        return bool(getattr(flashkdapro, "FLASHKDA_SUPPORTS_FAST_TRACK", False))

    @classmethod
    def _can_sail_pla_native_track(
        cls,
        *,
        lower_bound: Optional[float],
        is_spec_decode: bool,
        track_state: Optional[torch.Tensor],
        track_chunk_idx: Optional[torch.Tensor],
    ) -> bool:
        if (
            not is_sail()
            or not ppu_pla_prefill_gate_open()
            or lower_bound is None
            or is_spec_decode
            or track_state is None
            or track_chunk_idx is None
            or not track_state.is_cuda
            or track_state.dtype != torch.float32
            or not track_state.is_contiguous()
            or not cls._sail_pla_supports_fast_track()
        ):
            return False
        return torch.cuda.get_device_capability(track_state.device) == (8, 9)

    @staticmethod
    def _can_sail_pla_split_track(
        *,
        q: torch.Tensor,
        lower_bound: Optional[float],
        is_spec_decode: bool,
        query_start_loc: torch.Tensor,
        cache_indices: torch.Tensor,
        extend_seq_lens_cpu: Optional[list],
        track_state: Optional[torch.Tensor],
        track_chunk_idx_cpu: Optional[tuple[int, ...]],
    ) -> bool:
        if (
            not is_sail()
            or not ppu_pla_prefill_gate_open()
            or lower_bound is None
            or is_spec_decode
            or track_state is None
            or track_chunk_idx_cpu is None
            or not isinstance(extend_seq_lens_cpu, (list, tuple))
            or not extend_seq_lens_cpu
        ):
            return False
        if query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing():
            return False
        num_seqs = len(extend_seq_lens_cpu)
        if (
            len(track_chunk_idx_cpu) != num_seqs
            or cache_indices.numel() != num_seqs
            or track_state.shape[0] != num_seqs
        ):
            return False
        num_tokens = q.shape[0] * q.shape[1]
        total = 0
        for length, chunk_idx in zip(extend_seq_lens_cpu, track_chunk_idx_cpu):
            if (
                not isinstance(length, Integral)
                or isinstance(length, bool)
                or length <= 0
            ):
                return False
            length_i = int(length)
            total += length_i
            if chunk_idx >= 0 and chunk_idx * _FLASHKDA_CHUNK_SIZE >= length_i:
                return False
        return total == num_tokens

    def _fallback_reason(
        self,
        lower_bound: Optional[float],
        is_spec_decode: bool,
        query_start_loc: torch.Tensor,
        extend_seq_lens_cpu: Optional[list],
        return_intermediate_states: bool,
    ) -> Optional[str]:
        """Why this batch must stay on the Triton chunk kernel (None = fast path)."""
        if return_intermediate_states:
            return (
                "the mamba track path needs per-chunk fp32 states "
                "(why=intermediate-states), which the fused kernel does not emit"
            )
        if is_sail() and not ppu_pla_prefill_gate_open():
            return "the PPU SAIL PLA prefill gate is closed (SGLANG_SAIL_PLA_CUDA)"
        if not self._should_fall_back(
            lower_bound, is_spec_decode, query_start_loc, extend_seq_lens_cpu
        ):
            return None
        if lower_bound is None:
            return "the fused kernel requires the safe (lower-bounded) KDA gate"
        if is_spec_decode:
            return "draft-extend must stay rollback-able"
        return "the batch's sequence lengths are outside the fused kernel window"

    @staticmethod
    def _should_fall_back(
        lower_bound: Optional[float],
        is_spec_decode: bool,
        query_start_loc: torch.Tensor,
        extend_seq_lens_cpu: Optional[list],
    ) -> bool:
        """Whether to use the Triton chunk_kda path instead of the fused kernel."""
        # Safe-gate only: the fused kernel does not support the unbounded gate
        # (-exp(A_log)*softplus); those models leave lower_bound unset.
        if lower_bound is None:
            return True
        # FlashKDA writes the committed recurrent state back in place, so it is
        # unsafe for speculative verify / draft-extend forwards (which must stay
        # rollback-able). Those reach this backend through forward_extend, so
        # gate them here rather than relying on the decode/target_verify stubs.
        if is_spec_decode:
            return True
        if is_sail():
            return False
        # Short sequences (< chunk size) and long sequences (> the crossover
        # where Triton's chunked prefill wins) are faster on Triton. Read the
        # per-request lengths from the CPU-side extend_seq_lens to avoid a
        # GPU->CPU sync on every layer; derive from query_start_loc (one sync)
        # only if they are unavailable.
        if extend_seq_lens_cpu is not None:
            if torch.is_tensor(extend_seq_lens_cpu):
                lo = int(extend_seq_lens_cpu.min())
                hi = int(extend_seq_lens_cpu.max())
            else:
                lo = min(extend_seq_lens_cpu)
                hi = max(extend_seq_lens_cpu)
        else:
            seq_lens = query_start_loc[1:] - query_start_loc[:-1]
            lo_t, hi_t = torch.aminmax(seq_lens)
            lo, hi = int(lo_t), int(hi_t)
        return lo < _FLASHKDA_CHUNK_SIZE or hi > _FLASHKDA_MAX_SEQ_LEN

    def _flashkda_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        A_log: Optional[torch.Tensor] = None,
        dt_bias: Optional[torch.Tensor] = None,
        lower_bound: Optional[float] = None,
        beta_is_raw: bool = False,
        extend_seq_lens_cpu: Optional[list] = None,
        req_pool_indices_cpu: Optional[torch.Tensor] = None,
        pla_prefill_metadata: Optional[ForwardMetadata] = None,
        track_state: Optional[torch.Tensor] = None,
        track_chunk_idx: Optional[torch.Tensor] = None,
        track_chunk_idx_cpu: Optional[tuple[int, ...]] = None,
    ) -> torch.Tensor:
        # Input shapes (varlen, B == 1, matching chunk_kda's contract):
        #   q, k = [1, packed_seq, H, K]   v = [1, packed_seq, HV, V]
        #   g    = [1, packed_seq, HV, K]  beta = [1, packed_seq, H]
        # flash_kda wants these 4D tensors directly and RAW (it fuses l2norm /
        # beta sigmoid / gate activation in-kernel).
        num_heads = q.shape[2]
        head_dim = q.shape[3]
        scale = head_dim**-0.5

        # FlashKDA applies sigmoid internally; invert only the already-activated
        # Kimi beta path. When beta_is_raw=True and beta is already BF16,
        # avoid any extra cast kernel launch.
        if not beta_is_raw:
            beta = torch.logit(beta.float().clamp_(1e-7, 1.0 - 1e-7))
        if beta.dtype != torch.bfloat16:
            beta = beta.to(torch.bfloat16)

        # flash_kda wants A_log [H] fp32 and dt_bias [H, K] fp32. The model
        # stores A_log as [1, 1, H, 1] and dt_bias as 1D [H*K], so reshape both.
        A_log = A_log.reshape(-1).float()
        if dt_bias is not None:
            dt_bias = dt_bias.reshape(num_heads, -1).float()

        if is_sail():
            if track_state is not None and track_chunk_idx is not None:
                return self._sail_flashkda_extend(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    scale=scale,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    lower_bound=lower_bound,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    req_pool_indices_cpu=req_pool_indices_cpu,
                    pla_prefill_metadata=pla_prefill_metadata,
                    track_state=track_state,
                    track_chunk_idx=track_chunk_idx,
                )
            if track_state is not None and track_chunk_idx_cpu is not None:
                return self._sail_flashkda_extend_split_track(
                    q,
                    k,
                    v,
                    g,
                    beta,
                    ssm_states=ssm_states,
                    cache_indices=cache_indices,
                    query_start_loc=query_start_loc,
                    scale=scale,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    lower_bound=lower_bound,
                    extend_seq_lens_cpu=extend_seq_lens_cpu,
                    req_pool_indices_cpu=req_pool_indices_cpu,
                    pla_prefill_metadata=pla_prefill_metadata,
                    track_state=track_state,
                    track_chunk_idx_cpu=track_chunk_idx_cpu,
                )
            return self._sail_flashkda_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                scale=scale,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                req_pool_indices_cpu=req_pool_indices_cpu,
                pla_prefill_metadata=pla_prefill_metadata,
            )

        # cu_seqlens must be int64 for flash_kda (FLA casts to long).
        cu_seqlens = query_start_loc.to(torch.int64)

        # flash_kda varlen state is [N, H, V, K] -- the SAME layout as sglang's
        # KDA pool, so no transpose is needed. Advanced indexing copies, so the
        # final state is written back in-place below (matching chunk_kda).
        initial_state = ssm_states[cache_indices]

        out_buf = torch.empty_like(v)
        final_state = torch.empty_like(initial_state)

        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        g = g.contiguous()

        beta = beta.contiguous()
        A_log = A_log.contiguous()

        if dt_bias is not None:
            dt_bias = dt_bias.contiguous()

        initial_state = initial_state.contiguous()

        flash_kda = _load_flash_kda()
        flash_kda.fwd(
            q,
            k,
            v,
            g,
            beta,
            scale,
            out_buf,
            A_log,
            dt_bias,
            lower_bound,
            initial_state=initial_state,
            final_state=final_state,
            cu_seqlens=cu_seqlens,
        )

        ssm_states[cache_indices] = final_state

        # out_buf is already [1, packed_seq, HV, V].
        return out_buf

    @staticmethod
    def _sail_flashkda_extend(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        scale: float,
        A_log: torch.Tensor,
        dt_bias: Optional[torch.Tensor],
        lower_bound: Optional[float],
        extend_seq_lens_cpu: Optional[list],
        req_pool_indices_cpu: Optional[torch.Tensor],
        pla_prefill_metadata: Optional[ForwardMetadata],
        track_state: Optional[torch.Tensor] = None,
        track_chunk_idx: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from pla.prefill.flashkdapro import flashkda_fwd

        if track_state is not None:
            print_info_once(
                "USE PPU SAIL CUDA PLA kernel: flashkda_fwd (native fast-track KDA extend)"
            )
        else:
            print_info_once(
                "USE PPU SAIL CUDA PLA kernel: flashkda_fwd (KDA prefill/extend)"
            )

        batch_size, seq_len, num_heads, head_dim = q.shape
        num_tokens = batch_size * seq_len
        beta = beta.reshape(num_tokens, num_heads)

        raw_offsets = None
        indexed_offsets = None
        # Capture must use device offsets and compact state on every replay.
        if not (query_start_loc.is_cuda and torch.cuda.is_current_stream_capturing()):
            if pla_prefill_metadata is not None:
                indexed_offsets = pla_prefill_metadata.pla_prefill_host_offsets
            if (
                indexed_offsets is not None
                and len(indexed_offsets) == query_start_loc.numel()
                and indexed_offsets[-1] == num_tokens
            ):
                raw_offsets = indexed_offsets
            else:
                indexed_offsets = None
                raw_offsets = _pla_host_offsets(
                    extend_seq_lens_cpu, query_start_loc, num_tokens
                )
                # Synthetic warmup rows have no host request indices. Padding
                # or repeated request rows do not own distinct state slots.
                if (
                    pla_prefill_metadata is not None
                    and req_pool_indices_cpu is not None
                    and raw_offsets is not None
                    and all(length > 0 for length in extend_seq_lens_cpu)
                ):
                    host_slots = req_pool_indices_cpu.tolist()
                    if (
                        len(set(host_slots)) == len(host_slots) == len(raw_offsets) - 1
                        and min(host_slots) > 0
                    ):
                        pla_prefill_metadata.pla_prefill_host_offsets = raw_offsets
                        indexed_offsets = raw_offsets

        use_indexed_state = (
            indexed_offsets is not None
            and ssm_states.is_contiguous()
            and cache_indices.dtype == torch.int32
            and cache_indices.is_contiguous()
            and cache_indices.numel() + 1 == len(indexed_offsets)
        )
        if use_indexed_state:
            state_kwargs = dict(state_pool=ssm_states, state_indices=cache_indices)
        else:
            initial_state = ssm_states[cache_indices].contiguous()
            final_state = torch.empty_like(initial_state)
            state_kwargs = dict(initial_state=initial_state, final_state=final_state)

        track_kwargs = (
            dict(track_state=track_state, track_chunk_idx=track_chunk_idx)
            if track_state is not None and track_chunk_idx is not None
            else {}
        )
        out_buf = torch.empty_like(v, memory_format=torch.contiguous_format)
        flashkda_fwd(
            q=q.view(batch_size * seq_len, num_heads, head_dim),
            k=k.view(batch_size * seq_len, num_heads, head_dim),
            v=v.view(batch_size * seq_len, num_heads, head_dim),
            g=g.view(batch_size * seq_len, num_heads, head_dim),
            beta=beta,
            A_log=A_log,
            dt_bias=dt_bias,
            out=out_buf.view(batch_size * seq_len, num_heads, head_dim),
            scale=scale,
            lower_bound=lower_bound,
            cu_seqlens=query_start_loc,
            raw_cu_seqlens=raw_offsets,
            **state_kwargs,
            **track_kwargs,
        )

        if not use_indexed_state:
            ssm_states[cache_indices] = final_state

        # out_buf is already [1, packed_seq, HV, V].
        return out_buf

    @staticmethod
    def _sail_flashkda_extend_split_track(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        *,
        ssm_states: torch.Tensor,
        cache_indices: torch.Tensor,
        query_start_loc: torch.Tensor,
        scale: float,
        A_log: torch.Tensor,
        dt_bias: Optional[torch.Tensor],
        lower_bound: Optional[float],
        extend_seq_lens_cpu: list,
        req_pool_indices_cpu: Optional[torch.Tensor],
        pla_prefill_metadata: Optional[ForwardMetadata],
        track_state: torch.Tensor,
        track_chunk_idx_cpu: tuple[int, ...],
    ) -> torch.Tensor:
        """Run PPU SAIL PLA flashkda_fwd on unaligned tracked extends by
        splitting tracked rows at chunk_idx * 64 and snapshotting ssm_states
        into track_state between the prefix and tail segments."""
        from pla.prefill.flashkdapro import flashkda_fwd

        print_info_once(
            "USE PPU SAIL CUDA PLA kernel: flashkda_fwd (split-track KDA extend)"
        )

        batch_size, seq_len, num_heads, head_dim = q.shape
        num_tokens = batch_size * seq_len
        q_flat = q.view(num_tokens, num_heads, head_dim)
        k_flat = k.view(num_tokens, num_heads, head_dim)
        v_flat = v.view(num_tokens, num_heads, head_dim)
        g_flat = g.view(num_tokens, num_heads, head_dim)
        beta_flat = beta.reshape(num_tokens, num_heads)

        zero_track_rows: list[int] = []
        mid_track_rows: list[int] = []
        starts: list[int] = []
        p1_lens: list[int] = []
        p2_lens: list[int] = []
        cursor = 0
        for row, (length, chunk_idx) in enumerate(
            zip(extend_seq_lens_cpu, track_chunk_idx_cpu)
        ):
            length_i = int(length)
            starts.append(cursor)
            cursor += length_i
            if chunk_idx == 0:
                zero_track_rows.append(row)
                p1_lens.append(length_i)
                p2_lens.append(0)
            elif chunk_idx > 0:
                split = int(chunk_idx) * _FLASHKDA_CHUNK_SIZE
                mid_track_rows.append(row)
                p1_lens.append(split)
                p2_lens.append(length_i - split)
            else:
                p1_lens.append(length_i)
                p2_lens.append(0)

        if zero_track_rows:
            z_idx = torch.tensor(
                zero_track_rows, dtype=torch.int64, device=ssm_states.device
            )
            track_state[z_idx] = ssm_states[
                cache_indices[z_idx].to(torch.int64)
            ].to(track_state.dtype, copy=False)

        if not mid_track_rows:
            return FlashKDAKernel._sail_flashkda_extend(
                q,
                k,
                v,
                g,
                beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=query_start_loc,
                scale=scale,
                A_log=A_log,
                dt_bias=dt_bias,
                lower_bound=lower_bound,
                extend_seq_lens_cpu=extend_seq_lens_cpu,
                req_pool_indices_cpu=req_pool_indices_cpu,
                pla_prefill_metadata=pla_prefill_metadata,
            )

        distinct_live_slots = False
        if (
            req_pool_indices_cpu is not None
            and ssm_states.is_contiguous()
            and cache_indices.dtype == torch.int32
            and cache_indices.is_contiguous()
        ):
            host_slots = req_pool_indices_cpu.tolist()
            distinct_live_slots = (
                len(set(host_slots)) == len(host_slots) == len(extend_seq_lens_cpu)
                and min(host_slots) > 0
            )

        def _run_pla_segment(
            sq, sk, sv, sg, sbeta, sout, seg_offsets, seg_cache_indices
        ):
            cu = torch.tensor(seg_offsets, dtype=torch.int32, device=q.device)
            raw_offsets = tuple(seg_offsets)
            if distinct_live_slots:
                flashkda_fwd(
                    q=sq,
                    k=sk,
                    v=sv,
                    g=sg,
                    beta=sbeta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    out=sout,
                    scale=scale,
                    lower_bound=lower_bound,
                    cu_seqlens=cu,
                    raw_cu_seqlens=raw_offsets,
                    state_pool=ssm_states,
                    state_indices=seg_cache_indices,
                )
            else:
                init_s = ssm_states[seg_cache_indices].contiguous()
                fin_s = torch.empty_like(init_s)
                flashkda_fwd(
                    q=sq,
                    k=sk,
                    v=sv,
                    g=sg,
                    beta=sbeta,
                    A_log=A_log,
                    dt_bias=dt_bias,
                    out=sout,
                    scale=scale,
                    lower_bound=lower_bound,
                    cu_seqlens=cu,
                    raw_cu_seqlens=raw_offsets,
                    initial_state=init_s,
                    final_state=fin_s,
                )
                ssm_states[seg_cache_indices] = fin_s

        out_buf = torch.empty_like(v, memory_format=torch.contiguous_format)
        out_flat = out_buf.view(num_tokens, num_heads, head_dim)

        # Single-request fast path: zero-copy slice views.
        if len(extend_seq_lens_cpu) == 1:
            split = p1_lens[0]
            tail = p2_lens[0]
            _run_pla_segment(
                q_flat[:split],
                k_flat[:split],
                v_flat[:split],
                g_flat[:split],
                beta_flat[:split],
                out_flat[:split],
                (0, split),
                cache_indices,
            )
            track_state[0] = ssm_states[cache_indices[0].to(torch.int64)].to(
                track_state.dtype, copy=False
            )
            _run_pla_segment(
                q_flat[split:],
                k_flat[split:],
                v_flat[split:],
                g_flat[split:],
                beta_flat[split:],
                out_flat[split:],
                (0, tail),
                cache_indices,
            )
            return out_buf

        # Multi-request varlen path: pack part-1 prefixes, snapshot mid rows,
        # then run tiny part-2 tails.
        p1_slices = [slice(starts[r], starts[r] + p1_lens[r]) for r in range(len(p1_lens))]
        p1_offsets = [0]
        for n in p1_lens:
            p1_offsets.append(p1_offsets[-1] + n)
        out1 = torch.empty(
            (p1_offsets[-1], num_heads, head_dim), dtype=v.dtype, device=v.device
        )
        _run_pla_segment(
            torch.cat([q_flat[s] for s in p1_slices], dim=0),
            torch.cat([k_flat[s] for s in p1_slices], dim=0),
            torch.cat([v_flat[s] for s in p1_slices], dim=0),
            torch.cat([g_flat[s] for s in p1_slices], dim=0),
            torch.cat([beta_flat[s] for s in p1_slices], dim=0),
            out1,
            p1_offsets,
            cache_indices,
        )
        mid_idx = torch.tensor(
            mid_track_rows, dtype=torch.int64, device=ssm_states.device
        )
        cache2 = cache_indices[mid_idx].contiguous()
        track_state[mid_idx] = ssm_states[cache2.to(torch.int64)].to(
            track_state.dtype, copy=False
        )

        p2_slices = [
            slice(starts[r] + p1_lens[r], starts[r] + p1_lens[r] + p2_lens[r])
            for r in mid_track_rows
        ]
        p2_offsets = [0]
        for r in mid_track_rows:
            p2_offsets.append(p2_offsets[-1] + p2_lens[r])
        out2 = torch.empty(
            (p2_offsets[-1], num_heads, head_dim), dtype=v.dtype, device=v.device
        )
        _run_pla_segment(
            torch.cat([q_flat[s] for s in p2_slices], dim=0),
            torch.cat([k_flat[s] for s in p2_slices], dim=0),
            torch.cat([v_flat[s] for s in p2_slices], dim=0),
            torch.cat([g_flat[s] for s in p2_slices], dim=0),
            torch.cat([beta_flat[s] for s in p2_slices], dim=0),
            out2,
            p2_offsets,
            cache2,
        )

        for r, s in enumerate(p1_slices):
            out_flat[s] = out1[p1_offsets[r] : p1_offsets[r + 1]]
        for j, s in enumerate(p2_slices):
            out_flat[s] = out2[p2_offsets[j] : p2_offsets[j + 1]]

        return out_buf
