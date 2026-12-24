# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi-K3.1 DSA 4-way packed input, 3-Norm, prequant, and 1-kernel Born-FP8 Q."""

import unittest
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.srt.layers.attention.dsa.dsa_indexer import (
    Indexer,
    indexer_q_quant_head_gate,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.kimi_dsa_packed import (
    can_use_kimi_dsa_prequant_input,
    clear_kimi_dsa_packed_stash,
    finalize_kimi_dsa_weights_after_postprocess,
    pack_kimi_dsa_input_weights,
    run_kimi_dsa_packed_input_proj,
    run_kimi_dsa_packed_input_proj_with_norms,
)
from sglang.srt.layers.quantization.online_channelwise_fp8 import (
    OnlineChannelwiseFp8LinearMethod,
    sail_reject_kimi_w8a8_ipc,
    sail_reject_kimi_w8a8_loader,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.utils import is_sail

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA/PPU device required for Kimi DSA packed unit tests",
)


class _DummyPlainLinear(nn.Module):
    def __init__(self, out_features: int, in_features: int, device: torch.device):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features, device=device, dtype=torch.bfloat16)
            * 0.02
        )
        self.weight.weight_loader = default_weight_loader
        self.bias = None
        self.quant_method = None
        self.skip_bias_add = False

    def forward(self, x: torch.Tensor):
        if self.quant_method is not None:
            return self.quant_method.apply(self, x, self.bias), None
        return torch.nn.functional.linear(x, self.weight, self.bias), None


class _DummyOnlineFp8Linear(nn.Module):
    def __init__(self, out_features: int, in_features: int, device: torch.device):
        super().__init__()
        self.quant_method = OnlineChannelwiseFp8LinearMethod()
        self.quant_method.create_weights(
            self,
            input_size_per_partition=in_features,
            output_partition_sizes=[out_features],
            input_size=in_features,
            output_size=out_features,
            params_dtype=torch.bfloat16,
            weight_loader=default_weight_loader,
        )
        with torch.no_grad():
            self.weight.copy_(
                torch.randn(
                    out_features, in_features, device=device, dtype=torch.bfloat16
                )
                * 0.02
            )
        self.weight.to(device)
        self.to(device)
        self.bias = None
        self.skip_bias_add = False

    def forward(self, x: torch.Tensor):
        return self.quant_method.apply(self, x, self.bias), None


class RMSNorm(nn.Module):
    def __init__(self, dim: int, device: torch.device, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(dim, device=device, dtype=torch.bfloat16)
            + torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.05
        )
        self.variance_epsilon = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon)
        return (xf * inv).to(x.dtype) * self.weight


class LayerNorm(nn.Module):
    def __init__(self, dim: int, device: torch.device, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(
            torch.ones(dim, device=device, dtype=torch.bfloat16)
            + torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.05
        )
        self.bias = nn.Parameter(
            torch.randn(dim, device=device, dtype=torch.bfloat16) * 0.02
        )
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.layer_norm(
            x.float(), (x.shape[-1],), self.weight.float(), self.bias.float(), self.eps
        ).to(x.dtype)


def _make_dummy_kimi_attn(
    device: torch.device,
    *,
    hidden_size: int = 512,
    q_lora_rank: int = 1536,
    kv_lora_rank: int = 512,
    qk_rope_head_dim: int = 64,
    num_heads: int = 96,
    idx_head_dim: int = 128,
    idx_n_heads: int = 32,
    use_output_gate: bool = True,
    gate_online_fp8: bool = False,
    process_online_fp8: bool = True,
):
    attn = nn.Module()
    attn.use_dsa = True
    attn._supports_kimi_dsa_packed = True
    attn.q_lora_rank = q_lora_rank
    attn.kv_lora_rank = kv_lora_rank
    attn.qk_rope_head_dim = qk_rope_head_dim
    attn.use_output_gate = use_output_gate
    attn.fused_qkv_a_proj_with_mqa = _DummyPlainLinear(
        q_lora_rank + kv_lora_rank + qk_rope_head_dim, hidden_size, device
    )
    if use_output_gate:
        if gate_online_fp8:
            attn.g_proj = _DummyOnlineFp8Linear(num_heads, hidden_size, device)
            if process_online_fp8:
                attn.g_proj.quant_method.process_weights_after_loading(attn.g_proj)
        else:
            attn.g_proj = _DummyPlainLinear(num_heads, hidden_size, device)
    else:
        attn.g_proj = None

    attn.q_a_layernorm = RMSNorm(q_lora_rank, device)
    attn.kv_a_layernorm = RMSNorm(kv_lora_rank, device)

    indexer = nn.Module()
    indexer.head_dim = idx_head_dim
    indexer.n_heads = idx_n_heads
    indexer.skip_rope = True
    indexer.use_dsa_indexer_fusion = False
    indexer.use_fp4 = False
    indexer.bf16_head_gate = True
    indexer.rocm_nope_prologue = None
    indexer._wk_gate_weight = None
    indexer.wk = _DummyPlainLinear(idx_head_dim, hidden_size, device)
    indexer.weights_proj = _DummyPlainLinear(idx_n_heads, hidden_size, device)
    indexer.k_norm = LayerNorm(idx_head_dim, device)
    indexer._peek_kimi_packed_kw = Indexer._peek_kimi_packed_kw.__get__(
        indexer, nn.Module
    )
    indexer._pop_kimi_packed_kw = Indexer._pop_kimi_packed_kw.__get__(
        indexer, nn.Module
    )
    indexer.prepare_merged_k_gate = Indexer.prepare_merged_k_gate.__get__(
        indexer, nn.Module
    )
    attn.indexer = indexer
    return attn


class TestKimiDSAPackedPPU(unittest.TestCase):
    def test_1kernel_born_fp8_q_numerical_parity(self):
        from sglang.kernels.ops.attention.concat_mla import concat_mla_absorb_q_fp8
        from sglang.kernels.ops.attention.mla_qk_prep import (
            absorbed_bmm_concat_cast_q_fp8,
        )

        device = torch.device("cuda")
        torch.manual_seed(0)
        for num_tokens in (1, 16, 40, 128, 192):
            num_heads, nope_dim, kv_rank, rope_dim = 96, 128, 512, 64
            q_nope = (
                torch.randn(
                    num_tokens, num_heads, nope_dim, device=device, dtype=torch.bfloat16
                )
                * 0.1
            )
            w_kc = (
                torch.randn(
                    num_heads, nope_dim, kv_rank, device=device, dtype=torch.bfloat16
                )
                * 0.05
            )
            q_pe = (
                torch.randn(
                    num_tokens, num_heads, rope_dim, device=device, dtype=torch.bfloat16
                )
                * 0.1
            )

            q_out_1k = torch.empty(
                (num_tokens, num_heads, kv_rank + rope_dim),
                device=device,
                dtype=torch.float8_e4m3fn,
            )
            bm = 32 if num_tokens <= 128 else 64
            absorbed_bmm_concat_cast_q_fp8(
                q_out_1k,
                q_nope,
                w_kc,
                q_pe,
                num_heads,
                block_m=bm,
                block_n=64,
                num_warps=4,
            )

            q_nope_out = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
            q_out_2k = concat_mla_absorb_q_fp8(q_nope_out, q_pe)

            # Compare against FP32 reference; FP8 rounding may differ by at most 1 ULP
            # on rare boundary values, and cosine similarity must be >= 0.9999.
            a = q_out_1k.float()
            b = q_out_2k.float()
            cos = torch.nn.functional.cosine_similarity(
                a.reshape(-1), b.reshape(-1), dim=0
            ).item()
            assert cos >= 0.9999, f"T={num_tokens}: cos={cos}"
            assert (a - b).abs().mean().item() < 1e-3
            assert torch.isfinite(a).all()


def test_kimi_dsa_packed_bf16_accuracy_reload_graph_and_2way_compat(monkeypatch):
    device = torch.device("cuda")
    torch.manual_seed(11)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")

    attn = _make_dummy_kimi_attn(device)
    x = torch.randn(24, 512, device=device, dtype=torch.bfloat16)

    ref_qkv, _ = attn.fused_qkv_a_proj_with_mqa(x)
    ref_gate, _ = attn.g_proj(x)
    ref_wk, _ = attn.indexer.wk(x)
    ref_wp, _ = attn.indexer.weights_proj(x)

    assert pack_kimi_dsa_input_weights(attn) is True
    assert getattr(attn, "_kimi_dsa_packed_has_gate", False) is True
    assert attn._kimi_dsa_packed_input_info[0] is not None

    # Colleague 2-way BF16 merge called AFTER pack_kimi_dsa_input_weights must
    # reuse the packed [wk|weights_proj] slice zero-copy without breaking pointers.
    packed_ptr = attn._kimi_dsa_packed_input_info[0].data_ptr()
    attn.indexer.prepare_merged_k_gate()
    if attn.indexer._wk_gate_weight is not None:
        assert (
            attn.indexer._wk_gate_weight.data_ptr()
            == attn.indexer.wk.weight.data.data_ptr()
        )
    assert attn._kimi_dsa_packed_input_info[0].data_ptr() == packed_ptr

    qkv = run_kimi_dsa_packed_input_proj(attn, x)
    assert qkv is not None
    gate = attn.__dict__.pop("_kimi_packed_gate")[0]
    wk_out, wp_out, pre_normed = attn.indexer._pop_kimi_packed_kw(x)
    assert pre_normed is False
    torch.testing.assert_close(qkv, ref_qkv, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gate, ref_gate, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(wk_out, ref_wk, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(wp_out, ref_wp, atol=2e-2, rtol=2e-2)

    # In-place weight reload preserves packed storage pointer (CUDA Graph safe).
    new_qkv_w = torch.randn_like(attn.fused_qkv_a_proj_with_mqa.weight) * 0.02
    attn.fused_qkv_a_proj_with_mqa.weight.weight_loader(
        attn.fused_qkv_a_proj_with_mqa.weight, new_qkv_w
    )
    assert attn._kimi_dsa_packed_input_info[0].data_ptr() == packed_ptr
    qkv2 = run_kimi_dsa_packed_input_proj(attn, x)
    ref_qkv2 = torch.nn.functional.linear(x, new_qkv_w)
    torch.testing.assert_close(qkv2, ref_qkv2, atol=2e-2, rtol=2e-2)
    clear_kimi_dsa_packed_stash(attn)

    # CUDA Graph replay test.
    x_buf = x.clone()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        qkv_g = run_kimi_dsa_packed_input_proj(attn, x_buf)
    x_buf.copy_(torch.randn_like(x_buf))
    g.replay()
    ref_g = torch.nn.functional.linear(x_buf, new_qkv_w)
    torch.testing.assert_close(qkv_g, ref_g, atol=2e-2, rtol=2e-2)
    clear_kimi_dsa_packed_stash(attn)


def test_kimi_dsa_packed_fused_split_and_3norms_exact(monkeypatch):
    device = torch.device("cuda")
    torch.manual_seed(17)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")

    attn = _make_dummy_kimi_attn(device)
    x = torch.randn(32, 512, device=device, dtype=torch.bfloat16)

    ref_qkv, _ = attn.fused_qkv_a_proj_with_mqa(x)
    ref_q_raw, ref_k_raw, ref_kpe_raw = ref_qkv.split([1536, 512, 64], dim=-1)
    ref_q = attn.q_a_layernorm(ref_q_raw)
    ref_k = attn.kv_a_layernorm(ref_k_raw)
    ref_gate, _ = attn.g_proj(x)
    ref_wk_raw, _ = attn.indexer.wk(x)
    ref_wk = attn.indexer.k_norm(ref_wk_raw)
    ref_wp, _ = attn.indexer.weights_proj(x)

    assert pack_kimi_dsa_input_weights(attn) is True
    out = run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    assert out is not None
    q_norm, k_norm, k_pe_raw = out
    gate = attn.__dict__.pop("_kimi_packed_gate")[0]
    wk_norm, wp_out, pre_normed = attn.indexer._pop_kimi_packed_kw(x)
    assert pre_normed is True

    torch.testing.assert_close(q_norm, ref_q, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_norm, ref_k, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_pe_raw, ref_kpe_raw, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(gate, ref_gate, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(wk_norm, ref_wk, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(wp_out, ref_wp, atol=2e-2, rtol=2e-2)


def test_kimi_dsa_packed_fp8_mixed_online_gate_reclaim_and_reload(monkeypatch):
    if not is_sail():
        pytest.skip("SAIL PPU required for FP8 packed input projection")
    device = torch.device("cuda")
    torch.manual_seed(23)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")

    attn = _make_dummy_kimi_attn(device, gate_online_fp8=True, process_online_fp8=True)
    x = torch.randn(40, 512, device=device, dtype=torch.bfloat16)

    ref_qkv, _ = attn.fused_qkv_a_proj_with_mqa(x)
    ref_gate, _ = attn.g_proj(x)
    ref_wk, _ = attn.indexer.wk(x)
    ref_wp, _ = attn.indexer.weights_proj(x)

    assert pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_fp8_info[0] is not None
    assert attn._kimi_dsa_packed_fp8_info[1] is not None
    assert attn._kimi_dsa_packed_input_info[0] is None
    assert attn.g_proj.weight.dtype == torch.float8_e4m3fn
    assert (
        attn.g_proj.weight.data.data_ptr()
        == attn._kimi_dsa_packed_fp8_info[0][2112 : 2112 + 96].data_ptr()
    )
    assert not hasattr(attn.g_proj, "_reload_fp8_weight")

    # prepare_merged_k_gate must cleanly skip when wk is FP8-packed.
    attn.indexer.prepare_merged_k_gate()
    assert attn.indexer._wk_gate_weight is None

    # Bound modules still execute cleanly on fallback paths (e.g. Prefill).
    qkv_direct, _ = attn.fused_qkv_a_proj_with_mqa(x)
    gate_direct, _ = attn.g_proj(x)
    cos_qkv = torch.nn.functional.cosine_similarity(
        qkv_direct.float().reshape(-1), ref_qkv.float().reshape(-1), dim=0
    ).item()
    cos_gate = torch.nn.functional.cosine_similarity(
        gate_direct.float().reshape(-1), ref_gate.float().reshape(-1), dim=0
    ).item()
    assert cos_qkv >= 0.998
    assert cos_gate >= 0.998

    # Packed forward + prequantized input path.
    out = run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    assert out is not None
    q_norm, k_norm, k_pe = out
    gate = attn.__dict__.pop("_kimi_packed_gate")[0]
    wk_norm, wp_out, pre_normed = attn.indexer._pop_kimi_packed_kw(x)
    assert pre_normed is True
    assert torch.isfinite(q_norm).all() and torch.isfinite(k_norm).all()
    assert torch.isfinite(k_pe).all() and torch.isfinite(gate).all()
    assert torch.isfinite(wk_norm).all() and torch.isfinite(wp_out).all()

    # Check reload via finalize_kimi_dsa_weights_after_postprocess keeps FP8 buffer ptr.
    fp8_ptr = attn._kimi_dsa_packed_fp8_info[0].data_ptr()
    scale_ptr = attn._kimi_dsa_packed_fp8_info[1].data_ptr()
    fake_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    )
    new_qkv_w = (
        torch.randn(1536 + 512 + 64, 512, device=device, dtype=torch.bfloat16) * 0.02
    )
    attn.fused_qkv_a_proj_with_mqa.weight.weight_loader(
        attn.fused_qkv_a_proj_with_mqa.weight, new_qkv_w
    )
    finalize_kimi_dsa_weights_after_postprocess(fake_model)
    assert attn._kimi_dsa_packed_fp8_info[0].data_ptr() == fp8_ptr
    assert attn._kimi_dsa_packed_fp8_info[1].data_ptr() == scale_ptr
    assert not hasattr(attn.g_proj, "_reload_fp8_weight")
    clear_kimi_dsa_packed_stash(attn)


def test_kimi_dsa_prequant_decode_quant_before_ag_and_non_pop_on_failure(monkeypatch):
    if not is_sail():
        pytest.skip("SAIL PPU required for FP8 prequant input test")
    from sglang.kernels.ops.quantization.fp8_kernel import (
        sglang_per_token_quant_fp8,
    )

    device = torch.device("cuda")
    torch.manual_seed(31)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")

    attn = _make_dummy_kimi_attn(device)
    assert pack_kimi_dsa_input_weights(attn) is True
    assert can_use_kimi_dsa_prequant_input(attn) is True

    x = torch.randn(16, 512, device=device, dtype=torch.bfloat16)
    x_q, x_s = sglang_per_token_quant_fp8(x)

    ref_out = run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    clear_kimi_dsa_packed_stash(attn)

    # Matching prequant input is consumed and matches normal FP8 path closely.
    attn._kimi_prequant_input = (x_q, x_s)
    pq_out = run_kimi_dsa_packed_input_proj_with_norms(attn, x_q)
    assert pq_out is not None
    assert not hasattr(attn, "_kimi_prequant_input")
    for a, b in zip(pq_out, ref_out):
        torch.testing.assert_close(a, b, atol=2e-2, rtol=2e-2)
    clear_kimi_dsa_packed_stash(attn)

    # Precondition failure (flag disabled) must NOT pop _kimi_prequant_input.
    attn._kimi_prequant_input = (x_q, x_s)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "0")
    assert run_kimi_dsa_packed_input_proj_with_norms(attn, x_q) is None
    assert getattr(attn, "_kimi_prequant_input", None) == (x_q, x_s)
    clear_kimi_dsa_packed_stash(attn)
    assert not hasattr(attn, "_kimi_prequant_input")


def test_sail_indexer_q_quant_head_gate_exact():
    device = torch.device("cuda")
    torch.manual_seed(41)
    for rows in (1, 16, 40, 128):
        n_heads, head_dim = 32, 128
        query = torch.randn(
            rows, n_heads, head_dim, device=device, dtype=torch.bfloat16
        )
        weights_raw = torch.randn(rows, n_heads, device=device, dtype=torch.bfloat16)
        softmax_scale = head_dim**-0.5

        q_fp8, head_gate = indexer_q_quant_head_gate(
            query, weights_raw, softmax_scale, scale_fmt=None
        )
        assert q_fp8.dtype == torch.float8_e4m3fn
        assert head_gate.dtype == torch.float32
        assert q_fp8.shape == (rows, n_heads, head_dim)
        assert head_gate.shape == (rows, n_heads, 1)

        # Compare against independent per-head-block FP8 quant + scale * weights_raw.
        qf = query.float()
        amax = qf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        q_scale = amax / 448.0
        ref_q_fp8 = (qf / q_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        ref_gate = (
            weights_raw.float().unsqueeze(-1)
            * (n_heads**-0.5)
            * softmax_scale
            * q_scale
        )

        torch.testing.assert_close(
            q_fp8.float(), ref_q_fp8.float(), atol=1e-2, rtol=2e-2
        )
        torch.testing.assert_close(head_gate, ref_gate, atol=2e-2, rtol=2e-2)


def test_born_q_prepare_q_priority_sentinel_and_fallback():
    device = torch.device("cuda")
    backend = object.__new__(DeepseekSparseAttnBackend)
    backend._sail_q8_born_q_buf = None
    backend._sail_q8_born_q_stash = None
    backend._sail_q8_born_q_sentinel = None
    backend._q8kv8_born_q_sentinel = None
    backend.device = device

    # 1. Stashed 1-kernel born-FP8 Q is popped with highest priority, and the
    #    stride-0 sentinel consumes only 2 bytes of VRAM while poisoning reads with NaN.
    q_born = torch.ones((4, 96, 576), device=device, dtype=torch.float8_e4m3fn)
    sentinel = backend.sail_q8_born_q_sentinel(4, 96, 512, device)
    assert sentinel.shape == (4, 96, 512)
    assert sentinel.stride() == (0, 0, 0)
    assert sentinel.untyped_storage().nbytes() == 2
    assert torch.isnan(sentinel).all()
    q_rope = torch.zeros((4, 96, 64), device=device, dtype=torch.bfloat16)
    fb = SimpleNamespace(_q8kv8_alt_q_fp8=None)

    backend.sail_q8_stash_born_q(q_born, layer_id=7)
    out = backend._sail_q8_prepare_q(
        q_all=None, q_nope=sentinel, q_rope=q_rope, layer_id=7, forward_batch=fb
    )
    assert out is q_born
    assert backend._sail_q8_born_q_stash is None

    # 2. Missing stash with NaN sentinel MUST fail fast rather than computing NaN attention.
    with pytest.raises(RuntimeError, match="sentinel"):
        backend._sail_q8_prepare_q(
            q_all=None, q_nope=sentinel, q_rope=q_rope, layer_id=7, forward_batch=fb
        )

    # 3. Colleague 2-kernel _q8kv8_alt_q_fp8 fallback still works cleanly.
    q_alt = torch.ones((4, 96, 576), device=device, dtype=torch.float8_e4m3fn)
    fb2 = SimpleNamespace(_q8kv8_alt_q_fp8=(4, 7, q_alt))
    q_valid = torch.zeros((4, 96, 512), device=device, dtype=torch.bfloat16)
    out2 = backend._sail_q8_prepare_q(
        q_all=None, q_nope=q_valid, q_rope=q_rope, layer_id=7, forward_batch=fb2
    )
    assert out2 is q_alt
    assert fb2._q8kv8_alt_q_fp8 is None


def test_split_q_nope_pe_with_k_pe_raw_and_none_latent():
    device = torch.device("cuda")
    dummy = SimpleNamespace(qk_nope_head_dim=128, qk_rope_head_dim=64, kv_lora_rank=512)
    q = torch.randn(4, 96, 192, device=device, dtype=torch.bfloat16)
    k_pe_raw = torch.randn(4, 64, device=device, dtype=torch.bfloat16)
    q_nope, q_pe, k_pe = DeepseekMLAForwardMixin._split_q_nope_pe(
        dummy, q, None, k_pe_raw=k_pe_raw
    )
    assert q_nope.shape == (4, 96, 128)
    assert q_pe.shape == (4, 96, 64)
    assert k_pe.shape == (4, 1, 64)
    torch.testing.assert_close(k_pe.squeeze(1), k_pe_raw)


def test_packed_fp8_loader_ipc_guards_and_env_off_isolation(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "0")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")
    attn = _make_dummy_kimi_attn(device)
    assert pack_kimi_dsa_input_weights(attn) is False
    x = torch.randn(8, 512, device=device, dtype=torch.bfloat16)
    assert run_kimi_dsa_packed_input_proj(attn, x) is None
    assert run_kimi_dsa_packed_input_proj_with_norms(attn, x) is None

    if is_sail():
        monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
        monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")
        fake_cfg = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiK3LinearForCausalLM"])
        )
        with pytest.raises(ValueError, match="SGLANG_SAIL_KIMI_DSA_PACKED_FP8"):
            sail_reject_kimi_w8a8_loader(fake_cfg, "safetensors_direct")
        with pytest.raises(Exception, match="SGLANG_SAIL_KIMI_DSA_PACKED_FP8"):
            sail_reject_kimi_w8a8_ipc(fake_cfg, where="unit_test")


def test_non_kimi_model_excluded_even_when_packed_flag_on(monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")

    attn = _make_dummy_kimi_attn(device)
    attn._supports_kimi_dsa_packed = False
    x = torch.randn(8, 512, device=device, dtype=torch.bfloat16)

    assert pack_kimi_dsa_input_weights(attn) is False
    assert can_use_kimi_dsa_prequant_input(attn) is False
    assert run_kimi_dsa_packed_input_proj(attn, x) is None
    assert run_kimi_dsa_packed_input_proj_with_norms(attn, x) is None

    fake_model = SimpleNamespace(
        model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)])
    )
    finalize_kimi_dsa_weights_after_postprocess(fake_model)
    assert not hasattr(attn, "_kimi_dsa_packed_input_info")


def test_prefill_skips_packed_proj_and_compute_output_gate_joins_alt_stream(
    monkeypatch,
):
    from sglang.srt.environ import envs
    from sglang.srt.models.kimi_k3 import KimiK3MLAAttention

    device = torch.device("cuda")
    assert envs.SGLANG_SAIL_KIMI_DSA_BORN_Q_1K.get() is False

    # 1. Prefill (extend) mode in prepare_qkv_latent must NOT enter packed proj.
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    called = []
    monkeypatch.setattr(
        "sglang.srt.models.kimi_k3.run_kimi_dsa_packed_input_proj",
        lambda attn, x: called.append(x) or torch.zeros_like(x),
    )
    monkeypatch.setattr(
        "sglang.srt.models.kimi_k3.is_sail",
        lambda: True,
    )
    dummy_parent_out = torch.ones((4, 8), device=device, dtype=torch.bfloat16)

    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    monkeypatch.setattr(
        DeepseekV2AttentionMLA,
        "prepare_qkv_latent",
        lambda self, hidden_states, forward_batch: dummy_parent_out,
    )
    obj = object.__new__(KimiK3MLAAttention)
    x = torch.randn((4, 8), device=device, dtype=torch.bfloat16)
    fb_prefill = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode_or_idle=lambda: False,
            is_target_verify=lambda: False,
        )
    )
    out = obj.prepare_qkv_latent(x, fb_prefill)
    assert out is dummy_parent_out
    assert called == []

    # 2. _compute_output_gate must wait on any forked alt stream before returning packed gate.
    waited = []
    alt_stream = torch.cuda.Stream(device=device)
    gate_val = torch.randn((4, 96), device=device, dtype=torch.bfloat16)
    obj._gate_pending_stream = alt_stream
    obj._kimi_packed_gate = (gate_val, x.data_ptr(), x.shape[0])
    cur_stream = torch.cuda.current_stream(device=device)
    orig_wait = cur_stream.wait_stream
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda: SimpleNamespace(wait_stream=lambda s: (waited.append(s), orig_wait(s))),
    )
    got_gate = obj._compute_output_gate(x)
    assert got_gate is gate_val
    assert waited == [alt_stream]
    assert obj._gate_pending_stream is None
