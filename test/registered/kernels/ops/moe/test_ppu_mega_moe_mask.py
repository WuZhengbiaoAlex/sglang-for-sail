"""Accuracy and graph-replay unit tests for PPU MegaMoE fused padding masks."""

import unittest

import torch

from sglang.kernels.ops.moe.ppu_mega_moe_mask import (
    fuse_mega_moe_post_combine_mask_,
    fuse_mega_moe_pre_dispatch_mask,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_sail
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=60, suite="extra-test-1-gpu-ppu")


def _device() -> torch.device:
    if not (is_sail() and torch.accelerator.is_available()):
        raise unittest.SkipTest("PPU accelerator is required")
    return torch.accelerator.current_accelerator()


def _ref_pre_dispatch(
    routed_input: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    valid_token_count: torch.Tensor,
    topk_ids_dtype: torch.dtype,
):
    num_tokens = routed_input.shape[0]
    valid_rows = (
        torch.arange(num_tokens, device=routed_input.device) < valid_token_count
    )
    out_input = routed_input.masked_fill(~valid_rows[:, None], 0).contiguous()
    out_ids = (
        topk_ids.to(topk_ids_dtype).masked_fill(~valid_rows[:, None], -1).contiguous()
    )
    out_weights = (
        topk_weights.to(torch.float32)
        .masked_fill(~valid_rows[:, None], 0)
        .contiguous()
    )
    return out_input, out_ids, out_weights


def _ref_post_combine(
    y: torch.Tensor,
    valid_token_count: torch.Tensor,
    routed_scaling_factor: float = 1.0,
):
    num_tokens = y.shape[0]
    valid_rows = torch.arange(num_tokens, device=y.device) < valid_token_count
    out = y.clone()
    out.masked_fill_(~valid_rows[:, None], 0)
    if routed_scaling_factor != 1.0:
        out.mul_(routed_scaling_factor)
    return out


class TestPPUMegaMoEMask(CustomTestCase):
    def test_env_flag_default_off_and_override(self):
        self.assertFalse(envs.SGLANG_OPT_SAIL_MEGAMOE_FUSED_PAD_MASK.default)
        with envs.SGLANG_OPT_SAIL_MEGAMOE_FUSED_PAD_MASK.override(True):
            self.assertTrue(envs.SGLANG_OPT_SAIL_MEGAMOE_FUSED_PAD_MASK.get())
        with envs.SGLANG_OPT_SAIL_MEGAMOE_FUSED_PAD_MASK.override(False):
            self.assertFalse(envs.SGLANG_OPT_SAIL_MEGAMOE_FUSED_PAD_MASK.get())

    def test_pre_dispatch_parity_nan_safety_and_dtypes(self):
        device = _device()
        torch.manual_seed(42)
        num_tokens, hidden_dim, top_k = 20, 3584, 16
        for valid_count in (0, 1, 7, 20, 32):
            for ids_dtype in (torch.int32, torch.int64):
                for weights_dtype in (torch.bfloat16, torch.float32):
                    for count_dtype in (torch.int32, torch.int64):
                        routed_input = torch.randn(
                            (num_tokens, hidden_dim),
                            dtype=torch.bfloat16,
                            device=device,
                        )
                        topk_ids = torch.randint(
                            0, 256, (num_tokens, top_k), dtype=ids_dtype, device=device
                        )
                        topk_weights = torch.randn(
                            (num_tokens, top_k), dtype=weights_dtype, device=device
                        )
                        if valid_count < num_tokens:
                            routed_input[valid_count:] = float("nan")
                            topk_weights[valid_count:] = float("nan")
                        count_tensor = torch.tensor(
                            valid_count, dtype=count_dtype, device=device
                        )
                        ref_in, ref_ids, ref_w = _ref_pre_dispatch(
                            routed_input,
                            topk_ids,
                            topk_weights,
                            count_tensor,
                            torch.int64,
                        )
                        got_in, got_ids, got_w = fuse_mega_moe_pre_dispatch_mask(
                            routed_input,
                            topk_ids,
                            topk_weights,
                            count_tensor,
                            topk_ids_dtype=torch.int64,
                        )
                        self.assertTrue(got_in.is_contiguous())
                        self.assertTrue(got_ids.is_contiguous())
                        self.assertTrue(got_w.is_contiguous())
                        self.assertEqual(got_ids.dtype, torch.int64)
                        self.assertEqual(got_w.dtype, torch.float32)
                        self.assertFalse(torch.isnan(got_in).any().item())
                        self.assertFalse(torch.isnan(got_w).any().item())
                        self.assertTrue(torch.equal(got_in, ref_in))
                        self.assertTrue(torch.equal(got_ids, ref_ids))
                        self.assertTrue(torch.equal(got_w, ref_w))

    def test_pre_dispatch_non_contiguous_and_multi_shapes(self):
        device = _device()
        torch.manual_seed(101)
        for num_tokens, hidden_dim, top_k, valid_count in (
            (1, 256, 4, 1),
            (13, 1536, 8, 5),
            (64, 3584, 16, 41),
            (160, 7168, 8, 128),
        ):
            base_in = torch.randn(
                (num_tokens, hidden_dim + 64), dtype=torch.bfloat16, device=device
            )
            routed_input = base_in[:, :hidden_dim]
            base_ids = torch.randint(
                0, 128, (num_tokens, top_k + 4), dtype=torch.int32, device=device
            )
            topk_ids = base_ids[:, :top_k]
            base_w = torch.randn(
                (num_tokens, top_k + 4), dtype=torch.bfloat16, device=device
            )
            topk_weights = base_w[:, :top_k]
            routed_input[valid_count:] = float("inf")
            count_tensor = torch.tensor(valid_count, dtype=torch.int32, device=device)

            ref_in, ref_ids, ref_w = _ref_pre_dispatch(
                routed_input, topk_ids, topk_weights, count_tensor, torch.int64
            )
            got_in, got_ids, got_w = fuse_mega_moe_pre_dispatch_mask(
                routed_input,
                topk_ids,
                topk_weights,
                count_tensor,
                topk_ids_dtype=torch.int64,
            )
            self.assertTrue(torch.equal(got_in, ref_in))
            self.assertTrue(torch.equal(got_ids, ref_ids))
            self.assertTrue(torch.equal(got_w, ref_w))

    def test_post_combine_parity_and_scaling(self):
        device = _device()
        torch.manual_seed(77)
        for num_tokens, hidden_dim in ((16, 2048), (20, 3584), (160, 7168)):
            for valid_count in (0, 1, num_tokens // 2, num_tokens):
                for scale in (1.0, 2.5):
                    base = torch.randn(
                        (num_tokens, hidden_dim + 32),
                        dtype=torch.bfloat16,
                        device=device,
                    )
                    y = base[:, :hidden_dim].clone()
                    if valid_count < num_tokens:
                        y[valid_count:] = float("nan")
                    count_tensor = torch.tensor(
                        valid_count, dtype=torch.int32, device=device
                    )
                    ref = _ref_post_combine(y, count_tensor, scale)
                    got = fuse_mega_moe_post_combine_mask_(y, count_tensor, scale)
                    self.assertIs(got, y)
                    self.assertFalse(torch.isnan(got).any().item())
                    self.assertTrue(torch.equal(got, ref))

    def test_graph_capture_and_dynamic_valid_count_replay(self):
        device = _device()
        torch.manual_seed(2026)
        num_tokens, hidden_dim, top_k = 32, 3584, 16
        routed_in = torch.randn(
            (num_tokens, hidden_dim), dtype=torch.bfloat16, device=device
        )
        ids_in = torch.randint(
            0, 256, (num_tokens, top_k), dtype=torch.int32, device=device
        )
        w_in = torch.randn((num_tokens, top_k), dtype=torch.bfloat16, device=device)
        y_buf = torch.randn(
            (num_tokens, hidden_dim), dtype=torch.bfloat16, device=device
        )
        count_buf = torch.tensor(16, dtype=torch.int32, device=device)

        # Warmup before capture.
        out_in, out_ids, out_w = fuse_mega_moe_pre_dispatch_mask(
            routed_in, ids_in, w_in, count_buf, topk_ids_dtype=torch.int64
        )
        fuse_mega_moe_post_combine_mask_(y_buf, count_buf, 1.0)
        torch.accelerator.synchronize()

        dev_mod = torch.get_device_module(device)
        graph_cls = getattr(dev_mod, "Graph", None)
        if graph_cls is None:
            graph_cls = next(
                (getattr(dev_mod, n) for n in dir(dev_mod) if n.endswith("Graph")),
                None,
            )
        if graph_cls is None or not hasattr(dev_mod, "graph"):
            self.skipTest("Device graph capture API unavailable")
        graph = graph_cls()
        with dev_mod.graph(graph):
            cap_in, cap_ids, cap_w = fuse_mega_moe_pre_dispatch_mask(
                routed_in, ids_in, w_in, count_buf, topk_ids_dtype=torch.int64
            )
            fuse_mega_moe_post_combine_mask_(y_buf, count_buf, 1.5)

        for live_count in (0, 5, 19, 32):
            fresh_in = torch.randn_like(routed_in)
            fresh_w = torch.randn_like(w_in)
            fresh_y = torch.randn_like(y_buf)
            if live_count < num_tokens:
                fresh_in[live_count:] = float("nan")
                fresh_w[live_count:] = float("nan")
                fresh_y[live_count:] = float("nan")
            routed_in.copy_(fresh_in)
            w_in.copy_(fresh_w)
            y_buf.copy_(fresh_y)
            count_buf.fill_(live_count)

            graph.replay()
            torch.accelerator.synchronize()

            ref_in, ref_ids, ref_w = _ref_pre_dispatch(
                fresh_in, ids_in, fresh_w, count_buf, torch.int64
            )
            ref_y = _ref_post_combine(fresh_y, count_buf, 1.5)
            self.assertTrue(torch.equal(cap_in, ref_in))
            self.assertTrue(torch.equal(cap_ids, ref_ids))
            self.assertTrue(torch.equal(cap_w, ref_w))
            self.assertTrue(torch.equal(y_buf, ref_y))


if __name__ == "__main__":
    unittest.main()
