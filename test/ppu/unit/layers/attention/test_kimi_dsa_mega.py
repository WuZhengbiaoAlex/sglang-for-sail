# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Kimi-K3.1 Mega DSA helpers, PPU Q-prep, and hardening guards."""

import math
import os
import types
import unittest
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.attention import kimi_dsa_mega as km
from sglang.srt.utils import is_sail


@unittest.skipUnless(torch.cuda.is_available() and is_sail(), "requires SAIL PPU")
class TestKimiDSAMegaPPU(unittest.TestCase):
    def test_w_vc_fp8_prepare_and_cuda_graph_reload_safety(self):
        """P0-3: prepare_kimi_mega_w_vc_fp8 updates existing buffers in place across reloads."""
        if not km.has_kimi_mega_fp8_einsum():
            self.skipTest("deep_gemm.fp8_einsum unavailable")
        device = torch.device("cuda")
        torch.manual_seed(11)
        prev = os.environ.get("SGLANG_SAIL_KIMI_MEGA_DSA")
        prev_nope = km._FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED
        os.environ["SGLANG_SAIL_KIMI_MEGA_DSA"] = "1"
        try:
            owner = SimpleNamespace()
            w = torch.randn(96, 512, 128, dtype=torch.bfloat16, device=device) * 0.1
            km._FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED = False
            self.assertFalse(km.prepare_kimi_mega_w_vc_fp8(owner, w))
            self.assertFalse(hasattr(owner, "_kimi_mega_w_vc_fp8"))
            km._FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED = True
            self.assertTrue(km.prepare_kimi_mega_w_vc_fp8(owner, w))
            self.assertTrue(km.has_prepared_kimi_mega_w_vc_fp8(owner, w))
            fp8_ptr = owner._kimi_mega_w_vc_fp8.data_ptr()
            sf_ptr = owner._kimi_mega_w_vc_sf.data_ptr()

            # Capture a CUDA graph calling project_kimi_mega_v_fp8
            a_bf16 = torch.randn(16, 96, 512, dtype=torch.bfloat16, device=device) * 0.2
            a_amax = a_bf16.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
            a_sf = (a_amax / 448.0).to(torch.float32).contiguous()
            a_fp8 = (a_bf16.float() / a_sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            # Warmup
            _ = km.project_kimi_mega_v_fp8(a_fp8, a_sf, owner)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = km.project_kimi_mega_v_fp8(a_fp8, a_sf, owner)
            g.replay()
            torch.cuda.synchronize()
            out_before = out_g.clone()

            # Reload weights in place (2x scale) and refresh FP8 buffers
            w.mul_(2.0)
            self.assertTrue(km.prepare_kimi_mega_w_vc_fp8(owner, w))
            # Storage addresses MUST remain unchanged for captured graph safety
            self.assertEqual(owner._kimi_mega_w_vc_fp8.data_ptr(), fp8_ptr)
            self.assertEqual(owner._kimi_mega_w_vc_sf.data_ptr(), sf_ptr)

            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(
                torch.allclose(out_g, out_before * 2.0, atol=5e-2, rtol=3e-2)
            )
        finally:
            km._FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED = prev_nope
            if prev is None:
                os.environ.pop("SGLANG_SAIL_KIMI_MEGA_DSA", None)
            else:
                os.environ["SGLANG_SAIL_KIMI_MEGA_DSA"] = prev

    def test_dequant_fp8_to_bf16_fallback(self):
        """P0-2: dequant_kimi_mega_fp8_to_bf16 accurately recovers BF16 output."""
        device = torch.device("cuda")
        torch.manual_seed(19)
        x = torch.randn(8, 96, 512, dtype=torch.bfloat16, device=device) * 0.5
        amax = x.float().abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        sf = (amax / 448.0).to(torch.float32)
        x_fp8 = (x.float() / sf).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        rec = km.dequant_kimi_mega_fp8_to_bf16(x_fp8, sf.squeeze(-1))
        self.assertEqual(rec.dtype, torch.bfloat16)
        cos = torch.nn.functional.cosine_similarity(
            rec.float().flatten(), x.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos, 0.999)

    def test_born_fp8_q_and_dcp8_base2_lse_combine(self):
        """P0-1: Mega decode returns base-2 LSE matching standard quantized decode."""
        from sglang.kernels.ops.attention.mla_qk_prep import (
            absorbed_bmm_concat_cast_q_fp8,
            concat_and_cast_q_fp8_heads,
        )

        device = torch.device("cuda")
        torch.manual_seed(42)
        batch, heads, k_dim, n_dim, rope_dim, dv_out = 32, 96, 128, 512, 64, 128
        sm_scale = 576**-0.5

        q_nope = (
            torch.randn(batch, heads, k_dim, dtype=torch.bfloat16, device=device) * 0.4
        )
        q_pe = (
            torch.randn(batch, heads, rope_dim, dtype=torch.bfloat16, device=device)
            * 0.4
        )
        w_kc = (
            torch.randn(heads, k_dim, n_dim, dtype=torch.bfloat16, device=device) * 0.1
        )
        w_vc = (
            torch.randn(heads, n_dim, dv_out, dtype=torch.bfloat16, device=device) * 0.1
        )

        q_fp8_born = torch.empty(
            batch, heads, n_dim + rope_dim, dtype=torch.float8_e4m3fn, device=device
        )
        absorbed_bmm_concat_cast_q_fp8(q_fp8_born, q_nope, w_kc, q_pe, heads)

        q_nope_ref = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
        q_fp8_2k = torch.empty_like(q_fp8_born)
        concat_and_cast_q_fp8_heads(q_fp8_2k, q_nope_ref, q_pe)
        cos_q = torch.nn.functional.cosine_similarity(
            q_fp8_born.float().flatten(), q_fp8_2k.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_q, 0.9999)

        prev_env = os.environ.get("SGLANG_SAIL_KIMI_MEGA_DSA")
        os.environ["SGLANG_SAIL_KIMI_MEGA_DSA"] = "1"
        try:
            if not km.is_kimi_mega_dsa_eligible(heads, 576, 512, is_sail=True):
                self.skipTest("flash_mla Mega decode unavailable")

            kv_pages, page_size = 64, 64
            kv_fp8 = (
                torch.randn(
                    kv_pages, page_size, 1, 576, dtype=torch.bfloat16, device=device
                )
                * 0.5
            ).to(torch.float8_e4m3fn)
            full_idx = torch.randint(
                0, kv_pages * page_size, (batch, 2048), dtype=torch.int32, device=device
            )
            owner = SimpleNamespace()
            km.prepare_kimi_mega_w_vc_fp8(owner, w_vc)

            kv64 = kv_fp8.to(torch.float64).reshape(-1, 576)
            q64 = q_fp8_born.to(torch.float64)
            wvc64 = w_vc.to(torch.float64)
            ref = torch.zeros(batch, heads, dv_out, dtype=torch.float64, device=device)
            for b in range(batch):
                ids = (
                    torch.cat(
                        [
                            full_idx[b, r * 256 : (r + 1) * 256]
                            for r in range(8)
                            if r != 3
                        ]
                    )
                    if b == 0
                    else full_idx[b]
                )
                k = kv64[ids]
                p = torch.softmax(torch.matmul(q64[b], k.T) * sm_scale, dim=-1)
                ref[b] = torch.einsum("hr,hrd->hd", torch.matmul(p, k[:, :512]), wvc64)

            for emit_fp8 in (True, False):
                if emit_fp8 and not km.has_kimi_mega_fp8_einsum():
                    continue
                shard_outs, shard_lses = [], []
                for rank in range(8):
                    s_idx = torch.full(
                        (batch, 256), -1, dtype=torch.int32, device=device
                    )
                    s_len = torch.full((batch,), 256, dtype=torch.int32, device=device)
                    s_idx[:] = full_idx[:, rank * 256 : (rank + 1) * 256]
                    if rank == 3:
                        s_idx[0] = -1
                        s_len[0] = 0
                    o, out_sf, lse_b2 = km.forward_kimi_mega_dsa_decode(
                        q_fp8=q_fp8_born,
                        kv_cache=kv_fp8,
                        indices_2d=s_idx,
                        kv_dim=576,
                        sm_scale=sm_scale,
                        v_head_dim=512,
                        topk_length=s_len,
                        emit_fp8=emit_fp8,
                        convert_lse_base2=True,
                    )
                    if rank == 3:
                        self.assertTrue(torch.all(torch.isneginf(lse_b2[0])))
                    if emit_fp8:
                        self.assertEqual(o.dtype, torch.float8_e4m3fn)
                        self.assertIsNotNone(out_sf)
                        proj = km.project_kimi_mega_v_fp8(o, out_sf, owner)
                    else:
                        self.assertEqual(o.dtype, torch.bfloat16)
                        proj = torch.bmm(o.transpose(0, 1), w_vc).transpose(0, 1)
                    shard_outs.append(proj.float())
                    shard_lses.append(lse_b2.float())

                # Base-2 LSE combine (matching is_mla_dcp_lse_base_on_e=False)
                stacked_lse = torch.stack(shard_lses, dim=0)  # [8, B, H]
                stacked_out = torch.stack(shard_outs, dim=0)  # [8, B, H, Dv]
                max_lse = stacked_lse.max(dim=0, keepdim=True).values
                w_lse = torch.exp((stacked_lse - max_lse) * math.log(2.0))
                w_lse = w_lse / w_lse.sum(dim=0, keepdim=True)
                combined = (stacked_out * w_lse.unsqueeze(-1)).sum(dim=0)
                cos = torch.nn.functional.cosine_similarity(
                    combined.to(torch.float64).flatten(), ref.flatten(), dim=0
                ).item()
                self.assertGreater(
                    cos, 0.998, f"emit_fp8={emit_fp8} base-2 LSE combine cos={cos}"
                )
        finally:
            if prev_env is None:
                os.environ.pop("SGLANG_SAIL_KIMI_MEGA_DSA", None)
            else:
                os.environ["SGLANG_SAIL_KIMI_MEGA_DSA"] = prev_env


def test_dcp_layout_unaffected_by_kimi_mega_env(monkeypatch):
    """P0-1: is_mla_dcp_lse_base_on_e must NOT flip on SGLANG_SAIL_KIMI_MEGA_DSA."""
    from sglang.srt.layers.dcp import layout as dcp_layout

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setattr(
        dcp_layout, "get_platform", lambda: SimpleNamespace(is_sail=True)
    )
    monkeypatch.setattr(
        dcp_layout,
        "get_exec",
        lambda: SimpleNamespace(
            kernel=SimpleNamespace(dsa_decode_backend="flashmla_sparse_q8")
        ),
    )
    assert dcp_layout.is_mla_dcp_lse_base_on_e("nsa") is False


def test_born_q_sentinel_guard_raises_without_stash():
    """P0-4: _sail_q8_prepare_q must raise RuntimeError if NaN sentinel arrives unmatched."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU device required")
    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    backend = object.__new__(DeepseekSparseAttnBackend)
    backend._q8kv8_born_q_sentinel = None
    backend._sail_q8_born_q_stash = None
    backend._sail_q8_q_graph_buf = None
    backend._sail_q8_born_q_buf = None

    sentinel = backend.q8kv8_born_q_sentinel(4, 96, 512, torch.device("cuda"))
    q_rope = torch.zeros((4, 96, 64), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(RuntimeError, match="NaN sentinel without matching stash"):
        backend._sail_q8_prepare_q(
            q_all=None, q_nope=sentinel, q_rope=q_rope, layer_id=3
        )

    # Double-stash without pop must also raise immediately
    dummy_q = torch.zeros((4, 96, 576), dtype=torch.float8_e4m3fn, device="cuda")
    backend.sail_q8_stash_born_q(dummy_q, layer_id=3)
    with pytest.raises(RuntimeError, match="never consumed"):
        backend.sail_q8_stash_born_q(dummy_q, layer_id=4)
    backend.sail_q8_clear_born_q_stash()
    assert backend._sail_q8_born_q_stash is None


def test_kimi_dsa_packed_input_proj_accuracy_reload_and_graph(monkeypatch):
    """P0-3 & P0-5: pre-packed weights return full [T, 2112] and survive CUDA Graph + reload."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU device required")
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        clear_kimi_dsa_packed_stash,
        pack_kimi_dsa_input_weights,
        run_kimi_dsa_packed_input_proj,
    )

    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")
    torch.manual_seed(0)
    device = "cuda"
    K = 512
    qkv_a = torch.nn.Linear(K, 2112, bias=False, device=device, dtype=torch.bfloat16)
    g_proj = torch.nn.Linear(K, 1536, bias=False, device=device, dtype=torch.bfloat16)
    wk = torch.nn.Linear(K, 128, bias=False, device=device, dtype=torch.bfloat16)
    wp = torch.nn.Linear(K, 32, bias=False, device=device, dtype=torch.bfloat16)
    indexer = SimpleNamespace(use_dsa_indexer_fusion=False, wk=wk, weights_proj=wp)
    attn = SimpleNamespace(
        use_dsa=True,
        use_output_gate=True,
        _kimi_split_gguf_kv_b=False,
        _use_min_latency_fused_a_gemm=False,
        fused_qkv_a_proj_with_mqa=qkv_a,
        g_proj=g_proj,
        indexer=indexer,
    )
    x = torch.randn(32, K, device=device, dtype=torch.bfloat16)

    # Before pack_kimi_dsa_input_weights, forward returns None cleanly (no lazy forward alloc)
    assert run_kimi_dsa_packed_input_proj(attn, x) is None

    ref_qkv = torch.nn.functional.linear(x, qkv_a.weight)
    ref_g = torch.nn.functional.linear(x, g_proj.weight)
    ref_k = torch.nn.functional.linear(x, wk.weight)
    ref_w = torch.nn.functional.linear(x, wp.weight)

    assert pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_has_gate is True
    merged_ptr = attn._kimi_dsa_packed_input_info[0].data_ptr()

    out_qkv = run_kimi_dsa_packed_input_proj(attn, x)
    assert (
        out_qkv is not None and out_qkv.shape == (32, 2112) and out_qkv.is_contiguous()
    )
    assert torch.allclose(out_qkv, ref_qkv, atol=2e-2, rtol=2e-2)
    assert torch.allclose(attn._kimi_packed_gate[0], ref_g, atol=2e-2, rtol=2e-2)
    assert torch.allclose(indexer._kimi_packed_kw[0], ref_k, atol=2e-2, rtol=2e-2)
    assert torch.allclose(indexer._kimi_packed_kw[1], ref_w, atol=2e-2, rtol=2e-2)

    # Zero-extra-memory view check: all sub-weights share merged storage.
    base_ptr = qkv_a.weight.data.untyped_storage().data_ptr()
    assert g_proj.weight.data.untyped_storage().data_ptr() == base_ptr
    assert wk.weight.data.untyped_storage().data_ptr() == base_ptr
    assert wp.weight.data.untyped_storage().data_ptr() == base_ptr

    # CUDA Graph capture -> weight replacement + post-load repack -> replay keeps address!
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_graph = run_kimi_dsa_packed_input_proj(attn, x)
    g.replay()
    torch.cuda.synchronize()
    assert torch.allclose(out_graph, ref_qkv, atol=2e-2, rtol=2e-2)

    # Simulate weight replacement + post_load_weights() repack
    qkv_a.weight = torch.nn.Parameter(ref_qkv.new_zeros(2112, K))
    # Before repack, pointer check catches replacement cleanly
    assert run_kimi_dsa_packed_input_proj(attn, x) is None
    assert pack_kimi_dsa_input_weights(attn) is True
    # Merged buffer address MUST stay identical so captured CUDA Graph sees new weights!
    assert attn._kimi_dsa_packed_input_info[0].data_ptr() == merged_ptr
    g.replay()
    torch.cuda.synchronize()
    assert out_graph.abs().max().item() == 0.0

    clear_kimi_dsa_packed_stash(attn)
    assert "_kimi_packed_gate" not in attn.__dict__
    assert "_kimi_packed_kw" not in indexer.__dict__


def test_kimi_dsa_packed_fused_split_and_3norms_exact(monkeypatch):
    """P0-5: run_kimi_dsa_packed_input_proj_with_norms returns (q, k_nope, k_pe) directly."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU device required")
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        clear_kimi_dsa_packed_stash,
        pack_kimi_dsa_input_weights,
        run_kimi_dsa_packed_input_proj_with_norms,
    )
    from sglang.srt.layers.layernorm import LayerNorm, RMSNorm

    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")
    torch.manual_seed(7)
    device = "cuda"

    class _DummyLinear(torch.nn.Module):
        def __init__(self, out_f, in_f):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(out_f, in_f, device=device, dtype=torch.bfloat16) * 0.02
            )
            self.bias = None

    class _DummyIndexer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.use_dsa_indexer_fusion = False
            self.wk = _DummyLinear(128, 7168)
            self.weights_proj = _DummyLinear(32, 7168)
            self.k_norm = LayerNorm(128, dtype=torch.float32).to(device)
            self.k_norm.weight.data.normal_()
            self.k_norm.bias.data.normal_()

    class _DummyAttn(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.use_dsa = True
            self.use_output_gate = True
            self.q_lora_rank = 1536
            self.kv_lora_rank = 512
            self.qk_rope_head_dim = 64
            self.fused_qkv_a_proj_with_mqa = _DummyLinear(2112, 7168)
            self.g_proj = _DummyLinear(1536, 7168)
            self.q_a_layernorm = RMSNorm(1536, eps=1e-6).to(
                device=device, dtype=torch.bfloat16
            )
            self.kv_a_layernorm = RMSNorm(512, eps=1e-6).to(
                device=device, dtype=torch.bfloat16
            )
            self.q_a_layernorm.weight.data.normal_()
            self.kv_a_layernorm.weight.data.normal_()
            self.indexer = _DummyIndexer()

    attn = _DummyAttn()
    x = torch.randn(32, 7168, device=device, dtype=torch.bfloat16)

    ref_qkv = torch.nn.functional.linear(x, attn.fused_qkv_a_proj_with_mqa.weight)
    ref_q = attn.q_a_layernorm(ref_qkv[:, :1536].contiguous())
    ref_kv = attn.kv_a_layernorm(ref_qkv[:, 1536:2048].contiguous())
    ref_kpe = ref_qkv[:, 2048:].contiguous()
    ref_g = torch.nn.functional.linear(x, attn.g_proj.weight)
    ref_k = attn.indexer.k_norm(torch.nn.functional.linear(x, attn.indexer.wk.weight))
    ref_w = torch.nn.functional.linear(x, attn.indexer.weights_proj.weight)

    assert pack_kimi_dsa_input_weights(attn) is True
    ret = run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    assert ret is not None
    q_o, kv_o, kpe_o = ret
    assert "_kimi_packed_normed_qkv" not in attn.__dict__
    g_o = attn._kimi_packed_gate[0]
    k_o, w_o, _, _, pre_normed = attn.indexer._kimi_packed_kw
    assert pre_normed is True
    assert q_o.is_contiguous() and kv_o.is_contiguous() and kpe_o.is_contiguous()
    assert g_o.is_contiguous() and k_o.is_contiguous() and w_o.is_contiguous()
    assert torch.allclose(q_o, ref_q, atol=3e-2, rtol=3e-2)
    assert torch.allclose(kv_o, ref_kv, atol=3e-2, rtol=3e-2)
    assert torch.allclose(kpe_o, ref_kpe, atol=2e-2, rtol=2e-2)
    assert torch.allclose(g_o, ref_g, atol=2e-2, rtol=2e-2)
    assert torch.allclose(k_o, ref_k, atol=3e-2, rtol=3e-2)
    assert torch.allclose(w_o, ref_w, atol=2e-2, rtol=2e-2)
    clear_kimi_dsa_packed_stash(attn)
    assert "_kimi_packed_gate" not in attn.__dict__
    assert "_kimi_packed_kw" not in attn.indexer.__dict__


def test_env_off_isolation(monkeypatch):
    """P1-4: With both env flags OFF, all Mega & packed fast paths report disabled."""
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "0")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "0")
    assert km.is_kimi_mega_dsa_enabled() is False
    assert km.is_kimi_mega_dsa_eligible(96, 576, 512, is_sail=True) is False
    assert km.is_kimi_dsa_packed_proj_enabled() is False
    dummy = SimpleNamespace(use_dsa=True)
    assert km.pack_kimi_dsa_input_weights(dummy) is False
    assert km.prepare_kimi_mega_w_vc_fp8(dummy, None) is False


def test_sail_indexer_q_quant_head_gate_exact():
    """1b: Fused indexer_q_quant_head_gate matches act_quant + _scale_head_gates."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU device required")
    from sglang.kernels.ops.attention.dsa.head_gate import indexer_q_quant_head_gate
    from sglang.kernels.ops.quantization.act_quant_triton import act_quant

    device = torch.device("cuda")
    torch.manual_seed(123)
    heads, dim = 32, 128
    softmax_scale = dim**-0.5
    for num_tokens in (1, 16, 64, 384):
        query = (
            torch.randn(num_tokens, heads, dim, dtype=torch.bfloat16, device=device)
            * 0.5
        )
        weights_raw = (
            torch.randn(num_tokens, heads, dtype=torch.bfloat16, device=device) * 0.5
        )
        for scale_fmt in (None, "ue8m0"):
            q_ref, q_scale = act_quant(query, dim, scale_fmt)
            w_ref = (
                (weights_raw * heads**-0.5).unsqueeze(-1) * q_scale * softmax_scale
            ).to(torch.float32)
            q_fused, w_fused = indexer_q_quant_head_gate(
                query, weights_raw, softmax_scale, scale_fmt
            )
            assert torch.equal(q_fused.view(torch.uint8), q_ref.view(torch.uint8)), (
                f"q_fp8 mismatch for T={num_tokens}, scale_fmt={scale_fmt}"
            )
            assert torch.allclose(w_fused, w_ref, atol=1e-6, rtol=1e-5), (
                f"weights max_diff={(w_fused - w_ref).abs().max().item()}"
            )


def test_prepare_merged_k_gate_preserves_packed_weights(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        _get_valid_packed_input_info,
        pack_kimi_dsa_input_weights,
    )

    device = torch.device("cuda")
    k_dim = 256

    class DummyLin(torch.nn.Module):
        def __init__(self, out_f):
            super().__init__()
            self.weight = torch.nn.Parameter(
                torch.randn(out_f, k_dim, device=device, dtype=torch.bfloat16) * 0.02
            )
            self.bias = None
            self.quant_method = None

    class DummyIdx:
        use_dsa_indexer_fusion = False
        rocm_nope_prologue = None
        bf16_head_gate = True
        skip_rope = True
        head_dim = 128
        n_heads = 32
        _wk_gate_weight = None

        def __init__(self):
            self.wk = DummyLin(128)
            self.weights_proj = DummyLin(32)

    class DummyAttn:
        use_dsa = True
        use_output_gate = True

        def __init__(self):
            self.fused_qkv_a_proj_with_mqa = DummyLin(2112)
            self.g_proj = DummyLin(256)
            self.indexer = DummyIdx()

    attn = DummyAttn()
    assert pack_kimi_dsa_input_weights(attn)
    orig_wk_ptr = attn.indexer.wk.weight.data.data_ptr()
    orig_wp_ptr = attn.indexer.weights_proj.weight.data.data_ptr()
    Indexer.prepare_merged_k_gate(attn.indexer)
    assert attn.indexer.wk.weight.data.data_ptr() == orig_wk_ptr
    assert attn.indexer.weights_proj.weight.data.data_ptr() == orig_wp_ptr
    assert _get_valid_packed_input_info(attn) is not None
    assert attn.indexer._wk_gate_weight is attn.indexer._kimi_packed_wk_gate


def test_kimi_mega_dcp_partial_rejects_attn_sink(monkeypatch):
    """P2-6: DCP partial decode with attn_sink must not double-count sink across ranks."""
    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    assert (
        kdm.is_kimi_mega_dsa_eligible(
            96, 576, 512, is_sail=True, dcp_partial=True, has_attn_sink=True
        )
        is False
    )
    if kdm._flashmla is not None and hasattr(
        kdm._flashmla, "fused_norm_rope_attn_rope_cast"
    ):
        monkeypatch.setattr(kdm, "_FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED", True)
        assert (
            kdm.is_kimi_mega_dsa_eligible(
                96, 576, 512, is_sail=True, dcp_partial=True, has_attn_sink=False
            )
            is True
        )
        assert (
            kdm.is_kimi_mega_dsa_eligible(
                96, 576, 512, is_sail=True, dcp_partial=False, has_attn_sink=True
            )
            is True
        )


def test_flashmla_kv_padded_heads_requires_kimi_k31(monkeypatch):
    """P2-7: native 96-head override on SAIL applies only when kimi_k31=True and Mega FlashMLA is installed."""
    import sglang.srt.layers.attention.dsa_backend as dsa_backend
    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    monkeypatch.setattr(dsa_backend, "_is_sail", True)
    monkeypatch.setattr(dsa_backend, "_is_cuda", False)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setattr(kdm, "_FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED", False)
    assert dsa_backend._flashmla_kv_padded_heads(96, kimi_k31=True) == 128
    monkeypatch.setattr(kdm, "_FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED", True)
    assert dsa_backend._flashmla_kv_padded_heads(96, kimi_k31=True) == 96
    assert dsa_backend._flashmla_kv_padded_heads(96, kimi_k31=False) == 128
    assert dsa_backend._flashmla_kv_padded_heads(96) == 128


def test_kimi_packed_proj_skips_in_piecewise_or_breakable_cuda_graph(monkeypatch):
    """P2-4: packed input projections must not stash state inside piecewise/breakable graphs."""
    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    monkeypatch.setattr(
        kdm, "is_in_kimi_piecewise_or_breakable_cuda_graph", lambda: True
    )
    x = torch.randn(4, 16, dtype=torch.bfloat16)

    class Dummy:
        pass

    attn = Dummy()
    assert kdm.run_kimi_dsa_packed_input_proj(attn, x) is None
    assert kdm.run_kimi_dsa_packed_input_proj_with_norms(attn, x) is None
    assert "_kimi_packed_gate" not in attn.__dict__


def test_kimi_v4_fp8_packed_input_and_q_b_proj_qrep(monkeypatch):
    """Verify v4 channel-wise FP8 packed input + fused q_a_layernorm->FP8 + FP8 q_b_proj_qrep."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU required")
    import torch.nn as nn
    import torch.nn.functional as F

    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    if not kdm._can_use_sail_kimi_w8a8_dense():
        pytest.skip("SAIL SM>=89 JIT DeepGEMM required")

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_QB_FP8", "1")

    device = torch.device("cuda")
    torch.manual_seed(0)
    k_dim = 7168

    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(dim, dtype=torch.bfloat16, device=device) * 0.1 + 1.0
            )
            self.variance_epsilon = eps

    class PlainLin:
        def __init__(self, n, k):
            self.weight = nn.Parameter(
                torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02
            )
            self.bias = None
            self.quant_method = None

    class DummyIndexer:
        def __init__(self):
            self.use_dsa_indexer_fusion = False
            self.wk = PlainLin(128, k_dim)
            self.weights_proj = PlainLin(32, k_dim)
            self.k_norm = nn.LayerNorm(
                128, eps=1e-6, device=device, dtype=torch.bfloat16
            )

    class DummyAttn:
        def __init__(self):
            self.use_dsa = True
            self.use_output_gate = True
            self.q_lora_rank = 1536
            self.kv_lora_rank = 512
            self.qk_rope_head_dim = 64
            self.fused_qkv_a_proj_with_mqa = PlainLin(2112, k_dim)
            self.g_proj = PlainLin(1536, k_dim)
            self.indexer = DummyIndexer()
            self.q_a_layernorm = RMSNorm(1536)
            self.kv_a_layernorm = RMSNorm(512)
            self.q_b_proj_qrep_weight = (
                torch.randn(18432, 1536, dtype=torch.bfloat16, device=device) * 0.02
            )

    attn = DummyAttn()
    w_qkv_ref = attn.fused_qkv_a_proj_with_mqa.weight.detach().clone()
    w_g_ref = attn.g_proj.weight.detach().clone()

    assert kdm.pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_input_info[0] is None
    assert attn._kimi_dsa_packed_fp8_info is not None
    fp8_ptr_before = attn._kimi_dsa_packed_fp8_info[0].data_ptr()
    assert kdm.pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_fp8_info[0].data_ptr() == fp8_ptr_before

    assert kdm.prepare_kimi_mega_q_b_proj_fp8(attn) is True
    qb_ptr_before = attn._kimi_mega_qb_qrep_fp8.data_ptr()
    assert kdm.prepare_kimi_mega_q_b_proj_fp8(attn) is True
    assert attn._kimi_mega_qb_qrep_fp8.data_ptr() == qb_ptr_before

    x = torch.randn(64, k_dim, dtype=torch.bfloat16, device=device)
    q_out, kv_out, kpe_out = kdm.run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    assert attn._kimi_mega_q_lora_fp8 is not None
    assert attn._kimi_mega_q_lora_fp8[2] == q_out.data_ptr()

    # Check fused packed FP8 + 3-norm accuracy against BF16 reference
    qkv_ref = F.linear(x, w_qkv_ref)
    q_ref = qkv_ref[:, :1536].float()
    q_ref = (
        q_ref
        * torch.rsqrt((q_ref * q_ref).mean(dim=-1, keepdim=True) + 1e-6)
        * attn.q_a_layernorm.weight.float()
    ).to(torch.bfloat16)
    cos_q = F.cosine_similarity(
        q_out.float().reshape(-1), q_ref.float().reshape(-1), dim=0
    ).item()
    assert cos_q >= 0.999, f"packed fp8 q_out cos={cos_q}"

    g_ref = F.linear(x, w_g_ref)
    cos_g = F.cosine_similarity(
        attn._kimi_packed_gate[0].float().reshape(-1), g_ref.float().reshape(-1), dim=0
    ).item()
    assert cos_g >= 0.999, f"packed fp8 g_out cos={cos_g}"

    # Consume stashed q_fp8 in q_b_proj_qrep FP8 path
    qb_out = kdm.run_kimi_mega_q_b_proj_qrep_fp8(attn, q_out)
    assert qb_out is not None
    assert "_kimi_mega_q_lora_fp8" not in attn.__dict__
    qb_ref = F.linear(q_out, attn.q_b_proj_qrep_weight)
    cos_qb = F.cosine_similarity(
        qb_out.float().reshape(-1), qb_ref.float().reshape(-1), dim=0
    ).item()
    assert cos_qb >= 0.999, f"q_b_proj_qrep fp8 cos={cos_qb}"


def test_kimi_dsa_packed_fp8_mixed_online_gate_reclaim_and_reload(monkeypatch):
    """Mixed OnlineChannelwiseFp8 g_proj + BF16 qkv_a/wk/wp packs to FP8 with BF16 reclaim."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU required")
    import torch.nn as nn
    import torch.nn.functional as F

    import sglang.srt.layers.attention.kimi_dsa_mega as kdm
    from sglang.srt.layers.quantization.online_channelwise_fp8 import (
        OnlineChannelwiseFp8LinearMethod,
    )

    if not kdm._can_use_sail_kimi_w8a8_dense():
        pytest.skip("SAIL SM>=89 JIT DeepGEMM required")

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")

    device = torch.device("cuda")
    torch.manual_seed(17)
    k_dim = 7168

    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(dim, dtype=torch.bfloat16, device=device) * 0.1 + 1.0
            )
            self.variance_epsilon = eps

    class LinMod(nn.Module):
        def __init__(self, n, k, quant_method=None):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02,
                requires_grad=False,
            )
            self.bias = None
            self.quant_method = quant_method

    class DummyIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_dsa_indexer_fusion = False
            self.wk = LinMod(128, k_dim)
            self.weights_proj = LinMod(32, k_dim)
            self.k_norm = nn.LayerNorm(
                128, eps=1e-6, device=device, dtype=torch.bfloat16
            )

    class DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_dsa = True
            self.use_output_gate = True
            self.q_lora_rank = 1536
            self.kv_lora_rank = 512
            self.qk_rope_head_dim = 64
            self.fused_qkv_a_proj_with_mqa = LinMod(2112, k_dim)
            self.g_proj = LinMod(
                1536, k_dim, quant_method=OnlineChannelwiseFp8LinearMethod()
            )
            self.indexer = DummyIndexer()
            self.q_a_layernorm = RMSNorm(1536)
            self.kv_a_layernorm = RMSNorm(512)

    attn = DummyAttn()
    w_qkv_ref = attn.fused_qkv_a_proj_with_mqa.weight.detach().clone()
    w_g_ref = attn.g_proj.weight.detach().clone()
    w_wk_ref = attn.indexer.wk.weight.detach().clone()
    w_wp_ref = attn.indexer.weights_proj.weight.detach().clone()

    # Pre-quantize g_proj into OnlineChannelwiseFp8 (matching dense W8A8)
    attn.g_proj.quant_method.process_weights_after_loading(attn.g_proj)
    assert attn.g_proj.weight.dtype == torch.float8_e4m3fn

    assert kdm.pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_has_gate is True
    assert attn._kimi_dsa_packed_input_info[0] is None
    assert attn._kimi_dsa_packed_fp8_info is not None

    w_fp8, w_sf, _, _ = attn._kimi_dsa_packed_fp8_info
    base_storage = w_fp8.untyped_storage().data_ptr()
    # >=64-row modules share packed FP8 storage (zero BF16 duplicate)
    for mod in (attn.fused_qkv_a_proj_with_mqa, attn.g_proj, attn.indexer.wk):
        assert mod.weight.dtype == torch.float8_e4m3fn
        assert mod.weight.untyped_storage().data_ptr() == base_storage
        assert getattr(mod.quant_method, "is_online_channelwise_fp8", False) is True
    # Tiny weights_proj (32 < 64) remains plain BF16
    assert attn.indexer.weights_proj.weight.dtype == torch.bfloat16

    x = torch.randn(48, k_dim, dtype=torch.bfloat16, device=device)

    # Standalone g_proj forward works after rebinding to packed FP8 view
    g_standalone = attn.g_proj.quant_method.apply(attn.g_proj, x)
    g_ref = F.linear(x, w_g_ref)
    cos_g_standalone = F.cosine_similarity(
        g_standalone.float().reshape(-1), g_ref.float().reshape(-1), dim=0
    ).item()
    assert cos_g_standalone >= 0.999, f"standalone g_proj cos={cos_g_standalone}"

    # Packed forward numerical parity
    q_out, kv_out, kpe_out = kdm.run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    qkv_ref = F.linear(x, w_qkv_ref)
    q_ref = qkv_ref[:, :1536].float()
    q_ref = (
        q_ref
        * torch.rsqrt((q_ref * q_ref).mean(dim=-1, keepdim=True) + 1e-6)
        * attn.q_a_layernorm.weight.float()
    ).to(torch.bfloat16)
    kv_ref = qkv_ref[:, 1536:2048].float()
    kv_ref = (
        kv_ref
        * torch.rsqrt((kv_ref * kv_ref).mean(dim=-1, keepdim=True) + 1e-6)
        * attn.kv_a_layernorm.weight.float()
    ).to(torch.bfloat16)
    kpe_ref = qkv_ref[:, 2048:]
    k_idx_ref = attn.indexer.k_norm(F.linear(x, w_wk_ref))
    wp_ref = F.linear(x, w_wp_ref)

    for name, got, ref in (
        ("q_out", q_out, q_ref),
        ("kv_out", kv_out, kv_ref),
        ("kpe_out", kpe_out, kpe_ref),
        ("g_out", attn._kimi_packed_gate[0], g_ref),
        ("k_idx", attn.indexer._kimi_packed_kw[0], k_idx_ref),
        ("wp_out", attn.indexer._kimi_packed_kw[1], wp_ref),
    ):
        cos = F.cosine_similarity(
            got.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos >= 0.999, f"{name} cos={cos}"
    kdm.clear_kimi_dsa_packed_stash(attn)

    # Reload stability: in-place refresh keeps w_fp8 / w_sf data_ptr invariant
    w_fp8_ptr = w_fp8.data_ptr()
    w_sf_ptr = w_sf.data_ptr()
    attn.fused_qkv_a_proj_with_mqa.quant_method = None
    attn.fused_qkv_a_proj_with_mqa.weight = nn.Parameter(
        w_qkv_ref * 2.0, requires_grad=False
    )
    assert kdm.pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_fp8_info[0].data_ptr() == w_fp8_ptr
    assert attn._kimi_dsa_packed_fp8_info[1].data_ptr() == w_sf_ptr
    _, _, kpe_reloaded = kdm.run_kimi_dsa_packed_input_proj_with_norms(attn, x)
    cos_reload = F.cosine_similarity(
        kpe_reloaded.float().reshape(-1), (kpe_ref * 2.0).float().reshape(-1), dim=0
    ).item()
    assert cos_reload >= 0.999, f"reload kpe cos={cos_reload}"
    kdm.clear_kimi_dsa_packed_stash(attn)


def test_kimi_dsa_packed_bf16_with_online_fp8_gate_falls_back_3way(monkeypatch):
    """PACKED_FP8=0 with OnlineChannelwiseFp8 g_proj packs 3-way BF16 leaving g_proj intact."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU required")
    import torch.nn as nn

    import sglang.srt.layers.attention.kimi_dsa_mega as kdm
    from sglang.srt.layers.quantization.online_channelwise_fp8 import (
        OnlineChannelwiseFp8LinearMethod,
    )

    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "0")

    device = torch.device("cuda")
    torch.manual_seed(23)
    k_dim = 512

    class LinMod(nn.Module):
        def __init__(self, n, k, quant_method=None):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02,
                requires_grad=False,
            )
            self.bias = None
            self.quant_method = quant_method

    g_proj = LinMod(1536, k_dim, quant_method=OnlineChannelwiseFp8LinearMethod())
    g_proj.quant_method.process_weights_after_loading(g_proj)
    orig_g_ptr = g_proj.weight.data.data_ptr()
    orig_g_scale_ptr = g_proj.channel_scale.data_ptr()

    qkv_a = LinMod(2112, k_dim)
    wk = LinMod(128, k_dim)
    wp = LinMod(32, k_dim)
    indexer = SimpleNamespace(use_dsa_indexer_fusion=False, wk=wk, weights_proj=wp)
    attn = SimpleNamespace(
        use_dsa=True,
        use_output_gate=True,
        _kimi_split_gguf_kv_b=False,
        _use_min_latency_fused_a_gemm=False,
        fused_qkv_a_proj_with_mqa=qkv_a,
        g_proj=g_proj,
        indexer=indexer,
    )

    x = torch.randn(16, k_dim, dtype=torch.bfloat16, device=device)
    ref_qkv = torch.nn.functional.linear(x, qkv_a.weight)

    assert kdm.pack_kimi_dsa_input_weights(attn) is True
    assert attn._kimi_dsa_packed_has_gate is False
    merged, n_qkv, n_g, n_k, n_w = attn._kimi_dsa_packed_input_info
    assert merged is not None and merged.dtype == torch.bfloat16
    assert (n_qkv, n_g, n_k, n_w) == (2112, 0, 128, 32)
    assert merged.shape == (2112 + 128 + 32, k_dim)

    # g_proj FP8 weight & scale remain completely untouched
    assert g_proj.weight.dtype == torch.float8_e4m3fn
    assert g_proj.weight.data.data_ptr() == orig_g_ptr
    assert g_proj.channel_scale.data_ptr() == orig_g_scale_ptr

    out_qkv = kdm.run_kimi_dsa_packed_input_proj(attn, x)
    assert out_qkv is not None
    assert attn._kimi_packed_gate is None
    assert torch.allclose(out_qkv, ref_qkv, atol=2e-2, rtol=2e-2)
    kdm.clear_kimi_dsa_packed_stash(attn)


def test_kimi_mega_q_b_proj_fp8_drop_bf16_replica_and_empty_batch(monkeypatch):
    """drop_bf16_replica=True reclaims q_b_proj_qrep_weight, preserves local shard, handles T=0."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU required")
    import torch.nn as nn
    import torch.nn.functional as F

    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    if not kdm._can_use_sail_kimi_w8a8_dense():
        pytest.skip("SAIL SM>=89 JIT DeepGEMM required")

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_QB_FP8", "1")

    device = torch.device("cuda")
    torch.manual_seed(31)
    n_full, n_local, k_dim = 18432, 2304, 1536
    w_qrep = torch.randn(n_full, k_dim, dtype=torch.bfloat16, device=device) * 0.02
    w_qrep_ref = w_qrep.detach().clone()
    orig_qrep_storage_ptr = w_qrep.untyped_storage().data_ptr()

    # Simulate model_runner aliasing q_b_proj.weight onto rank-2 slice of q_b_proj_qrep_weight
    rank = 2
    local_ref = w_qrep_ref[rank * n_local : (rank + 1) * n_local].clone()
    q_b_proj = SimpleNamespace(
        weight=nn.Parameter(
            w_qrep[rank * n_local : (rank + 1) * n_local], requires_grad=False
        )
    )
    assert q_b_proj.weight.data.untyped_storage().data_ptr() == orig_qrep_storage_ptr

    attn = SimpleNamespace(q_b_proj=q_b_proj, q_b_proj_qrep_weight=w_qrep)
    assert kdm.prepare_kimi_mega_q_b_proj_fp8(attn, drop_bf16_replica=True) is True
    assert attn.q_b_proj_qrep_weight is None
    assert attn._kimi_mega_qb_qrep_fp8 is not None
    # Local 1/8 shard must be preserved bit-for-bit and detached from replica storage
    assert torch.equal(attn.q_b_proj.weight.data, local_ref)
    assert (
        attn.q_b_proj.weight.data.untyped_storage().data_ptr() != orig_qrep_storage_ptr
    )

    # Empty batch T=0 returns (0, N) BF16 cleanly
    x_empty = torch.empty((0, k_dim), dtype=torch.bfloat16, device=device)
    out_empty = kdm.run_kimi_mega_q_b_proj_qrep_fp8(attn, x_empty)
    assert out_empty is not None
    assert out_empty.shape == (0, n_full) and out_empty.dtype == torch.bfloat16

    # Non-empty batch accuracy parity
    x = torch.randn(32, k_dim, dtype=torch.bfloat16, device=device)
    out = kdm.run_kimi_mega_q_b_proj_qrep_fp8(attn, x)
    assert out is not None and out.shape == (32, n_full)
    ref = F.linear(x, w_qrep_ref)
    cos = F.cosine_similarity(
        out.float().reshape(-1), ref.float().reshape(-1), dim=0
    ).item()
    assert cos >= 0.999, f"q_b_proj_qrep drop_bf16_replica cos={cos}"


def test_kimi_dsa_prequant_decode_quant_before_ag_path(monkeypatch):
    """DECODE_QUANT_BEFORE_AG prequantized (x_fp8, x_sf) skips full-tensor quant with parity."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA/PPU required")
    import torch.nn as nn
    import torch.nn.functional as F

    import sglang.kernels.ops.quantization.fp8_kernel as fp8_kernel
    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    if not kdm._can_use_sail_kimi_w8a8_dense():
        pytest.skip("SAIL SM>=89 JIT DeepGEMM required")

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_QB_FP8", "1")

    device = torch.device("cuda")
    torch.manual_seed(43)
    k_dim = 7168

    class RMSNorm(nn.Module):
        def __init__(self, dim, eps=1e-6):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(dim, dtype=torch.bfloat16, device=device) * 0.1 + 1.0
            )
            self.variance_epsilon = eps

    class PlainLin(nn.Module):
        def __init__(self, n, k):
            super().__init__()
            self.weight = nn.Parameter(
                torch.randn(n, k, dtype=torch.bfloat16, device=device) * 0.02,
                requires_grad=False,
            )
            self.bias = None
            self.quant_method = None

    class DummyIndexer(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_dsa_indexer_fusion = False
            self.wk = PlainLin(128, k_dim)
            self.weights_proj = PlainLin(32, k_dim)
            self.k_norm = nn.LayerNorm(
                128, eps=1e-6, device=device, dtype=torch.bfloat16
            )

    class DummyAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_dsa = True
            self.use_output_gate = True
            self.q_lora_rank = 1536
            self.kv_lora_rank = 512
            self.qk_rope_head_dim = 64
            self.fused_qkv_a_proj_with_mqa = PlainLin(2112, k_dim)
            self.g_proj = PlainLin(1536, k_dim)
            self.indexer = DummyIndexer()
            self.q_a_layernorm = RMSNorm(1536)
            self.kv_a_layernorm = RMSNorm(512)
            self.q_b_proj_qrep_weight = (
                torch.randn(18432, 1536, dtype=torch.bfloat16, device=device) * 0.02
            )

    attn = DummyAttn()
    w_qkv_ref = attn.fused_qkv_a_proj_with_mqa.weight.detach().clone()
    w_g_ref = attn.g_proj.weight.detach().clone()
    w_wk_ref = attn.indexer.wk.weight.detach().clone()
    w_wp_ref = attn.indexer.weights_proj.weight.detach().clone()

    assert kdm.can_use_kimi_dsa_prequant_input(attn) is False
    assert kdm.pack_kimi_dsa_input_weights(attn) is True
    assert kdm.prepare_kimi_mega_q_b_proj_fp8(attn, drop_bf16_replica=True) is True
    assert kdm.can_use_kimi_dsa_prequant_input(attn) is True

    # Prequantize input beforehand (simulating sail_decode_sp_fp8 quant-before-AG)
    x = torch.randn(64, k_dim, dtype=torch.bfloat16, device=device)
    x_fp8, x_sf = fp8_kernel.sglang_per_token_quant_fp8(x.contiguous())

    # Spy on sglang_per_token_quant_fp8: must NOT be called during prequantized forward
    quant_calls = []

    def _forbid_quant(*args, **kwargs):
        quant_calls.append((args, kwargs))
        raise AssertionError(
            "sglang_per_token_quant_fp8 must not run on prequant input"
        )

    monkeypatch.setattr(fp8_kernel, "sglang_per_token_quant_fp8", _forbid_quant)

    attn._kimi_prequant_input = (x_fp8, x_sf)
    ret = kdm.run_kimi_dsa_packed_input_proj_with_norms(attn, x_fp8)
    assert ret is not None
    assert len(quant_calls) == 0
    assert "_kimi_prequant_input" not in attn.__dict__

    q_out, kv_out, kpe_out = ret
    assert attn._kimi_packed_gate[1] == x_fp8.data_ptr()
    assert attn.indexer._kimi_packed_kw[2] == x_fp8.data_ptr()

    qkv_ref = F.linear(x, w_qkv_ref)
    q_ref = qkv_ref[:, :1536].float()
    q_ref = (
        q_ref
        * torch.rsqrt((q_ref * q_ref).mean(dim=-1, keepdim=True) + 1e-6)
        * attn.q_a_layernorm.weight.float()
    ).to(torch.bfloat16)
    kv_ref = qkv_ref[:, 1536:2048].float()
    kv_ref = (
        kv_ref
        * torch.rsqrt((kv_ref * kv_ref).mean(dim=-1, keepdim=True) + 1e-6)
        * attn.kv_a_layernorm.weight.float()
    ).to(torch.bfloat16)
    kpe_ref = qkv_ref[:, 2048:]
    g_ref = F.linear(x, w_g_ref)
    k_idx_ref = attn.indexer.k_norm(F.linear(x, w_wk_ref))
    wp_ref = F.linear(x, w_wp_ref)

    for name, got, ref in (
        ("q_out", q_out, q_ref),
        ("kv_out", kv_out, kv_ref),
        ("kpe_out", kpe_out, kpe_ref),
        ("g_out", attn._kimi_packed_gate[0], g_ref),
        ("k_idx", attn.indexer._kimi_packed_kw[0], k_idx_ref),
        ("wp_out", attn.indexer._kimi_packed_kw[1], wp_ref),
    ):
        cos = F.cosine_similarity(
            got.float().reshape(-1), ref.float().reshape(-1), dim=0
        ).item()
        assert cos >= 0.999, f"prequant {name} cos={cos}"
    kdm.clear_kimi_dsa_packed_stash(attn)


def test_forward_kimi_mega_dsa_decode_lse_base2_dispatch(monkeypatch):
    """Verify native lse_base2 skips post-kernel scaling and falls back cleanly on older builds."""
    import types

    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    calls = []

    def _fake_decode(**kwargs):
        calls.append(kwargs)
        q = kwargs["q"]
        out = torch.zeros((q.shape[0], q.shape[1], 512), dtype=torch.bfloat16)
        lse = torch.full((q.shape[0], q.shape[1]), 2.0, dtype=torch.float32)
        return out, None, lse

    fake_backend_new = types.SimpleNamespace(
        supports_native_fp8_lse_base2=True,
        fused_norm_rope_attn_rope_cast_decode_fp8_base2=object(),
    )
    fake_mod_new = types.SimpleNamespace(decode=_fake_decode, _backend=fake_backend_new)
    fake_fm_new = types.SimpleNamespace(fused_norm_rope_attn_rope_cast=fake_mod_new)

    q = torch.zeros((4, 96, 576), dtype=torch.float8_e4m3fn)
    kv = torch.zeros((8, 64, 1, 576), dtype=torch.float8_e4m3fn)
    idx = torch.zeros((4, 256), dtype=torch.int32)

    monkeypatch.setattr(kdm, "_flashmla", fake_fm_new)
    monkeypatch.setattr(kdm, "_FLASHMLA_LSE_BASE2_SUPPORTED", None)
    _, _, lse_native = kdm.forward_kimi_mega_dsa_decode(
        q_fp8=q, kv_cache=kv, indices_2d=idx, kv_dim=576, sm_scale=0.1, v_head_dim=512
    )
    assert calls[-1].get("lse_base2") is True
    assert torch.allclose(lse_native, torch.full_like(lse_native, 2.0))

    # Older FlashMLA build without supports_native_fp8_lse_base2 must fall back to lse * _LOG2E
    fake_mod_old = types.SimpleNamespace(
        decode=_fake_decode, _backend=types.SimpleNamespace()
    )
    fake_fm_old = types.SimpleNamespace(fused_norm_rope_attn_rope_cast=fake_mod_old)
    monkeypatch.setattr(kdm, "_flashmla", fake_fm_old)
    monkeypatch.setattr(kdm, "_FLASHMLA_LSE_BASE2_SUPPORTED", None)
    _, _, lse_fallback = kdm.forward_kimi_mega_dsa_decode(
        q_fp8=q, kv_cache=kv, indices_2d=idx, kv_dim=576, sm_scale=0.1, v_head_dim=512
    )
    assert "lse_base2" not in calls[-1]
    assert torch.allclose(lse_fallback, torch.full_like(lse_fallback, 2.0 * kdm._LOG2E))


def test_p0_1_eager_split_q_nope_pe_with_k_pe_raw_and_none_latent():
    """P0-1: eager / non-alt_stream path must pass k_pe_raw when latent_cache is None."""
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
        DeepseekMLAForwardMixin,
    )

    dummy = types.SimpleNamespace(
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        kv_lora_rank=512,
    )
    q = torch.randn(4, 12, 192, dtype=torch.bfloat16)
    k_pe_raw = torch.randn(4, 64, dtype=torch.bfloat16)
    q_nope, q_pe, k_pe = DeepseekMLAForwardMixin._split_q_nope_pe(
        dummy, q, None, k_pe_raw
    )
    assert q_nope.shape == (4, 12, 128)
    assert q_pe.shape == (4, 12, 64)
    assert k_pe.shape == (4, 1, 64)
    assert torch.equal(k_pe[:, 0, :], k_pe_raw)

    # Verify source call-site at fallback line passes k_pe_raw.
    import inspect

    src = inspect.getsource(DeepseekMLAForwardMixin.forward_absorb_prepare)
    assert "self._split_q_nope_pe(q, latent_cache, k_pe_raw)" in src
    assert "self._split_q_nope_pe(q, latent_cache)" not in src


def test_p0_2_indexer_packed_kw_not_preempted_and_fp8_clears_wk_gate(monkeypatch):
    """P0-2: FP8 packed clears _wk_gate_weight; Indexer.forward does not preempt stashed _kimi_packed_kw."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        pack_kimi_dsa_input_weights,
    )

    device = torch.device("cuda")
    k_dim = 256
    qkv_a = types.SimpleNamespace(
        weight=torch.nn.Parameter(
            torch.randn(2112, k_dim, device=device, dtype=torch.bfloat16),
            requires_grad=False,
        ),
        bias=None,
        quant_method=None,
    )
    g_proj = types.SimpleNamespace(
        weight=torch.nn.Parameter(
            torch.randn(192, k_dim, device=device, dtype=torch.bfloat16),
            requires_grad=False,
        ),
        bias=None,
        quant_method=None,
    )
    wk = types.SimpleNamespace(
        weight=torch.nn.Parameter(
            torch.randn(128, k_dim, device=device, dtype=torch.bfloat16),
            requires_grad=False,
        ),
        bias=None,
        quant_method=None,
    )
    wp = types.SimpleNamespace(
        weight=torch.nn.Parameter(
            torch.randn(32, k_dim, device=device, dtype=torch.bfloat16),
            requires_grad=False,
        ),
        bias=None,
        quant_method=None,
    )
    indexer = types.SimpleNamespace(
        wk=wk,
        weights_proj=wp,
        use_dsa_indexer_fusion=False,
        _wk_gate_weight=torch.randn(160, k_dim, device=device, dtype=torch.bfloat16),
    )
    attn = types.SimpleNamespace(
        use_dsa=True,
        use_output_gate=True,
        fused_qkv_a_proj_with_mqa=qkv_a,
        g_proj=g_proj,
        indexer=indexer,
    )
    assert pack_kimi_dsa_input_weights(attn) is True
    assert indexer._wk_gate_weight is None
    assert indexer._kimi_packed_wk_gate is None

    # Verify Indexer.forward_cuda guards _wk_gate_weight shortcut against stashed _kimi_packed_kw.
    import inspect

    fwd_src = inspect.getsource(Indexer.forward_cuda)
    assert "self._wk_gate_weight is not None" in fwd_src
    assert "self._peek_kimi_packed_kw(x) is None" in fwd_src


def test_p0_3_and_p1_1_default_loader_order_weight_loader_and_reload(monkeypatch):
    """P0-3 & P1-1: DefaultModelLoader order (pending OnlineChannelwiseFp8), weight_loader preservation,
    weights_proj staleness detection, and host-staged reload refresh."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        _get_valid_packed_input_info,
        finalize_kimi_dsa_weights_after_postprocess,
        pack_kimi_dsa_input_weights,
    )
    from sglang.srt.layers.quantization.online_channelwise_fp8 import (
        OnlineChannelwiseFp8LinearMethod,
        host_staged_reload_context,
    )

    device = torch.device("cuda")
    k_dim = 256

    def _make_mod(n: int, online_fp8: bool = False):
        m = torch.nn.Module()
        p = torch.nn.Parameter(
            torch.randn(n, k_dim, device=device, dtype=torch.bfloat16) * 0.05,
            requires_grad=False,
        )
        sentinel_loader = object()
        p.weight_loader = sentinel_loader
        m.register_parameter("weight", p)
        m.bias = None
        m.quant_method = OnlineChannelwiseFp8LinearMethod() if online_fp8 else None
        return m, sentinel_loader

    # Simulate DefaultModelLoader order: qkv_a & g_proj already have OnlineChannelwiseFp8LinearMethod
    # attached in __init__, still hold BF16 weights during post_load_weights() BEFORE postprocess_weights().
    qkv_a, qkv_loader = _make_mod(2112, online_fp8=True)
    g_proj, g_loader = _make_mod(192, online_fp8=True)
    wk, wk_loader = _make_mod(128, online_fp8=False)
    wp, wp_loader = _make_mod(32, online_fp8=False)
    indexer = torch.nn.Module()
    indexer.wk = wk
    indexer.weights_proj = wp
    indexer.use_dsa_indexer_fusion = False
    attn = torch.nn.Module()
    attn.use_dsa = True
    attn.use_output_gate = True
    attn.fused_qkv_a_proj_with_mqa = qkv_a
    attn.g_proj = g_proj
    attn.indexer = indexer
    layer = torch.nn.Module()
    layer.self_attn = attn
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([layer])
    model = torch.nn.Module()
    model.model = inner

    # Step 1: post_load_weights calls pack_kimi_dsa_input_weights BEFORE process_weights_after_loading.
    assert pack_kimi_dsa_input_weights(attn) is True
    assert qkv_a.weight.dtype == torch.float8_e4m3fn
    assert g_proj.weight.dtype == torch.float8_e4m3fn
    assert wk.weight.dtype == torch.float8_e4m3fn
    assert wp.weight.dtype == torch.bfloat16
    # P1-1: Parameter identity & custom weight_loader preserved.
    assert qkv_a.weight.weight_loader is qkv_loader
    assert g_proj.weight.weight_loader is g_loader
    assert wk.weight.weight_loader is wk_loader
    assert wp.weight.weight_loader is wp_loader

    # Step 2: postprocess_weights calls process_weights_after_loading (must no-op safely).
    for m in (qkv_a, g_proj, wk):
        m.quant_method.process_weights_after_loading(m)
    assert _get_valid_packed_input_info(attn) is not None
    w_fp8_ptr = attn._kimi_dsa_packed_fp8_info[0].data_ptr()
    w_sf_ptr = attn._kimi_dsa_packed_fp8_info[1].data_ptr()

    # P1-1: Replacing weights_proj tensor invalidates cached packed FP8 until refreshed.
    wp.weight.data = wp.weight.data.clone().mul_(2.0)
    assert _get_valid_packed_input_info(attn) is None
    assert pack_kimi_dsa_input_weights(attn) is True
    assert _get_valid_packed_input_info(attn) is not None
    assert attn._kimi_dsa_packed_fp8_info[0].data_ptr() == w_fp8_ptr

    # P1-1: Host-staged disk reload preserves packed buffers during load and refreshes after postprocess.
    with host_staged_reload_context(model, device):
        assert qkv_a.weight.device.type == "cpu"
        # post_load_weights during reload must defer without wiping _kimi_dsa_packed_fp8_info.
        assert pack_kimi_dsa_input_weights(attn) is False
        assert attn._kimi_dsa_packed_fp8_info is not None
        wp.weight.data.add_(0.01)
        for m in (qkv_a, g_proj, wk):
            assert m.quant_method.postprocess_on_host_if_staged(m, device) is True
        finalize_kimi_dsa_weights_after_postprocess(model)

    assert _get_valid_packed_input_info(attn) is not None
    assert attn._kimi_dsa_packed_fp8_info[0].data_ptr() == w_fp8_ptr
    assert attn._kimi_dsa_packed_fp8_info[1].data_ptr() == w_sf_ptr


def test_p1_2_qb_proj_reclaimed_fallback_error_and_reload_refresh(monkeypatch):
    """P1-2: Explicit RuntimeError if BF16 replica reclaimed + in-place reload refresh."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_QB_FP8", "1")
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        prepare_kimi_mega_q_b_proj_fp8,
        refresh_kimi_mega_q_b_proj_fp8_from_local,
    )
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

    device = torch.device("cuda")
    local_w = torch.randn(64, 128, device=device, dtype=torch.bfloat16) * 0.1
    qrep_w = torch.cat([local_w, local_w * 0.5], dim=0).contiguous()
    attn = types.SimpleNamespace(
        q_b_proj=types.SimpleNamespace(
            weight=torch.nn.Parameter(qrep_w[:64], requires_grad=False)
        ),
        q_b_proj_qrep=None,
        q_b_proj_qrep_weight=qrep_w,
        num_local_heads=4,
        dcp_size=2,
        qk_head_dim=32,
    )
    assert prepare_kimi_mega_q_b_proj_fp8(attn, drop_bf16_replica=True) is True
    assert attn.q_b_proj_qrep_weight is None
    fp8_ptr = attn._kimi_mega_qb_qrep_fp8.data_ptr()
    sf_ptr = attn._kimi_mega_qb_qrep_sf.data_ptr()

    # Fallback when FP8 path returns None must raise RuntimeError, not TypeError.
    attn._kimi_mega_qb_qrep_fp8 = None
    with pytest.raises(RuntimeError, match="reclaimed"):
        DeepseekV2AttentionMLA.q_b_proj_replicated_forward(
            attn, torch.randn(2, 128, device=device, dtype=torch.bfloat16)
        )

    # Restore and verify in-place reload refresh from local shard keeps data_ptr invariant.
    attn.q_b_proj_qrep_weight = qrep_w.clone()
    assert prepare_kimi_mega_q_b_proj_fp8(attn, drop_bf16_replica=True) is True
    fp8_ptr = attn._kimi_mega_qb_qrep_fp8.data_ptr()
    sf_ptr = attn._kimi_mega_qb_qrep_sf.data_ptr()
    attn.q_b_proj.weight.data.mul_(2.0)

    class _DummyDCP:
        def all_gather(self, t, dim=0):
            return torch.cat([t, t], dim=dim)

    assert (
        refresh_kimi_mega_q_b_proj_fp8_from_local(attn, dcp_group=_DummyDCP()) is True
    )
    assert attn.q_b_proj_qrep_weight is None
    assert attn._kimi_mega_qb_qrep_fp8.data_ptr() == fp8_ptr
    assert attn._kimi_mega_qb_qrep_sf.data_ptr() == sf_ptr


def test_p1_3_prequant_stash_not_popped_on_precondition_failure(monkeypatch):
    """P1-3: run_kimi_dsa_packed_input_proj_with_norms must peek before pop."""
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_PROJ", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_DSA_PACKED_FP8", "1")
    from sglang.srt.layers.attention.kimi_dsa_mega import (
        run_kimi_dsa_packed_input_proj_with_norms,
    )

    x_q = torch.empty((4, 128), dtype=torch.float8_e4m3fn)
    x_s = torch.ones((4, 1), dtype=torch.float32)
    attn = types.SimpleNamespace(
        _kimi_prequant_input=(x_q, x_s),
        _kimi_dsa_packed_input_info=None,
    )
    assert run_kimi_dsa_packed_input_proj_with_norms(attn, x_q) is None
    # Stash must remain intact for fallback if preconditions failed.
    assert getattr(attn, "_kimi_prequant_input", None) == (x_q, x_s)


def test_p1_4_and_p2_1_alt_stream_born_q_compat_and_bf16_head_gate_guard(monkeypatch):
    """P1-4 & P2-1: _decode_absorb_on_alt_stream compat + bf16_head_gate guard."""
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla,
    )

    monkeypatch.setattr(forward_mla, "_ENABLE_DSA_Q8KV8_BORN_FP8_Q", True)
    monkeypatch.setattr(forward_mla, "_is_sail", True)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    dummy_mla = types.SimpleNamespace(
        use_deep_gemm_bmm=False,
        w_kc=torch.empty(1, dtype=torch.bfloat16),
    )
    monkeypatch.setattr(forward_mla, "is_kv_b_lora_active", lambda _s: False)
    assert (
        forward_mla.DeepseekMLAForwardMixin._decode_absorb_on_alt_stream(dummy_mla)
        is True
    )

    # P2-1: _can_use_sail_fused_q_head_gate must reject bf16_head_gate=False.
    monkeypatch.setattr(
        "sglang.srt.layers.attention.dsa.dsa_indexer.is_sail", lambda: True
    )
    q = torch.empty((4, 32, 128), dtype=torch.bfloat16)
    w = torch.empty((4, 32), dtype=torch.bfloat16)
    idx_ok = types.SimpleNamespace(
        use_fp8=True,
        bf16_head_gate=True,
        bf16_indexer=False,
        use_fp4=False,
        use_int8=False,
        skip_rope=True,
        head_dim=128,
        block_size=128,
    )
    idx_bad = types.SimpleNamespace(**{**idx_ok.__dict__, "bf16_head_gate": False})
    assert Indexer._can_use_sail_fused_q_head_gate(idx_ok, q, w, False) is True
    assert Indexer._can_use_sail_fused_q_head_gate(idx_bad, q, w, False) is False


def test_r2_p1_1_sentinel_not_allocated_when_flags_off():
    """R2 P1-1: init_cuda_graph_state must gate _q8kv8_born_q_sentinel on env flags."""
    import inspect

    from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

    src = inspect.getsource(DeepseekSparseAttnBackend.init_cuda_graph_state)
    idx_flag = src.find("envs.SGLANG_SAIL_KIMI_MEGA_DSA.get()")
    idx_alloc = src.find("self._q8kv8_born_q_sentinel = torch.full(")
    assert idx_flag != -1 and idx_alloc != -1 and idx_flag < idx_alloc


def test_r2_p1_3_unified_backend_resolve_and_tbo_guard(monkeypatch):
    """R2 P1-3: _resolve_dsa_backend prefers forward_batch.attn_backend and TBO disables FP8 epilogue."""
    from sglang.srt.models.deepseek_common.attention_forward_methods import (
        forward_mla,
    )

    fb_backend = types.SimpleNamespace(tag="from_fb")
    global_backend = types.SimpleNamespace(tag="from_global")
    monkeypatch.setattr(forward_mla, "get_attn_backend", lambda: global_backend)
    fb = types.SimpleNamespace(attn_backend=fb_backend, forward_mode=None)
    assert forward_mla._resolve_dsa_backend(fb) is fb_backend

    # Wrapper unwrapping via full_attn_backend + _select_backend
    inner = types.SimpleNamespace(tag="selected")
    wrapper = types.SimpleNamespace(
        full_attn_backend=types.SimpleNamespace(_select_backend=lambda _m: inner)
    )
    fb_wrap = types.SimpleNamespace(attn_backend=wrapper, forward_mode="decode")
    assert forward_mla._resolve_dsa_backend(fb_wrap) is inner

    # TBO must disable FP8 epilogue
    monkeypatch.setattr(forward_mla, "_is_sail", True)
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    dummy_mla = types.SimpleNamespace(
        w_vc=torch.empty((96, 512, 128), dtype=torch.bfloat16),
        use_deep_gemm_bmm=False,
        v_head_dim=128,
        kv_lora_rank=512,
    )
    monkeypatch.setattr(forward_mla, "is_kv_b_lora_active", lambda _s: False)
    monkeypatch.setattr(forward_mla, "kv_b_lora_correction", lambda _s: None)
    fb_tbo = types.SimpleNamespace(can_run_tbo=True)
    assert (
        forward_mla.DeepseekMLAForwardMixin._can_consume_kimi_mega_fp8_output(
            dummy_mla, fb_tbo, is_dcp_decode=False
        )
        is False
    )


def test_r2_p2_1_p2_2_strict_fallback_and_explicit_flashmla_attr(monkeypatch):
    """R2 P2-1 & P2-2: STRICT flag raises on fallback; explicit supports_kimi_h96_nope_decode takes priority."""
    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_STRICT", "1")
    with pytest.raises(RuntimeError, match="STRICT"):
        kdm.handle_kimi_mega_fallback("missing_stash")

    # Explicit supports_kimi_h96_nope_decode=False must override supports_native_fp8_lse_base2=True
    fake_backend = types.SimpleNamespace(
        supports_native_fp8_lse_base2=True,
        supports_kimi_h96_nope_decode=False,
    )
    fake_mod = types.SimpleNamespace(_backend=fake_backend, decode=lambda: None)
    monkeypatch.setattr(
        kdm, "_flashmla", types.SimpleNamespace(fused_norm_rope_attn_rope_cast=fake_mod)
    )
    monkeypatch.setattr(kdm, "_FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED", None)
    assert kdm.supports_flashmla_kimi_mega_nope() is False

    fake_backend.supports_kimi_h96_nope_decode = True
    monkeypatch.setattr(kdm, "_FLASHMLA_KIMI_MEGA_NOPE_SUPPORTED", None)
    assert kdm.supports_flashmla_kimi_mega_nope() is True


def test_r2_p2_4_p2_5_unconditional_shard_slice_and_h96_tile_scope():
    """R2 P2-4 & P2-5: weights_raw shard slicing is unconditional; SAIL Q-prep tile heuristic is H=96 scoped."""
    import inspect

    from sglang.kernels.ops.attention.mla_qk_prep import absorbed_bmm_concat_cast_q_fp8
    from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer

    idx_src = inspect.getsource(Indexer.forward_cuda)
    assert "weights_raw.shape[0] == full_query_rows" in idx_src
    qprep_src = inspect.getsource(absorbed_bmm_concat_cast_q_fp8)
    assert "if _IS_SAIL and num_heads == 96:" in qprep_src


def test_r2_p2_9_qb_proj_reload_aborts_on_rank_mismatch(monkeypatch):
    """R2 P2-9: cross-rank all_reduce consensus prevents all_gather deadlock if any rank is not ready."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_DSA", "1")
    monkeypatch.setenv("SGLANG_SAIL_KIMI_MEGA_QB_FP8", "1")
    import sglang.srt.layers.attention.kimi_dsa_mega as kdm

    device = torch.device("cuda")
    w = torch.randn(64, 128, device=device, dtype=torch.bfloat16)
    attn = types.SimpleNamespace(
        q_b_proj=types.SimpleNamespace(
            weight=torch.nn.Parameter(w, requires_grad=False)
        ),
        q_b_proj_qrep_weight=None,
        _kimi_mega_qb_qrep_fp8=torch.empty(
            (128, 128), dtype=torch.float8_e4m3fn, device=device
        ),
        _kimi_mega_qb_qrep_sf=torch.empty((128, 1), dtype=torch.float32, device=device),
    )
    gather_called = []

    class _MismatchDCP:
        world_size = 2

        def all_reduce(self, t):
            return torch.ones_like(t)  # only 1 of 2 ranks ready

        def all_gather(self, t, dim=0):
            gather_called.append(True)
            return t

    assert (
        kdm.refresh_kimi_mega_q_b_proj_fp8_from_local(attn, dcp_group=_MismatchDCP())
        is False
    )
    assert not gather_called


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__]))
