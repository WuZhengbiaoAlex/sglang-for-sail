"""Unit tests for K3.1 PD CP-interleave, Mooncake transfer, DcpTopKMerge SM cap,
DFLASH sliding-only metadata skip, missing draft KV warning, and defer_prealloc.

PYTHONPATH=python python3 test/registered/ppu/test_k31_890l_pd_optimizations.py -v
"""

import logging
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.disaggregation.utils import should_bypass_dsa_cp_prefix_cache
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.flashmla_backend import (
    SailFlashMLABackend,
)
from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import DcpTopKMerge
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_ppu_ci

register_ppu_ci(
    est_time=30,
    suite="extra-test-1-gpu-ppu",
)


class TestK31890LPDOptimizations(unittest.TestCase):
    def test_cp_interleave_non_sharded_exempt_from_radix_bypass(self):
        """Any CP_N with cp_tp_group_sharing + interleave + non-sharded KV keeps radix cache."""
        disagg = SimpleNamespace(disaggregation_mode="prefill")
        for cp_size in (4, 8, 16, 32):
            parallel = SimpleNamespace(
                enable_prefill_cp=True,
                enable_cp_tp_group_sharing=True,
                cp_strategy="interleave",
                enable_kv_cache_sharding=False,
                attn_cp_size=cp_size,
            )
            with (
                patch(
                    "sglang.srt.disaggregation.utils.get_parallel",
                    return_value=parallel,
                ),
                patch(
                    "sglang.srt.disaggregation.utils.get_disagg",
                    return_value=disagg,
                ),
            ):
                self.assertFalse(should_bypass_dsa_cp_prefix_cache(is_dsa=True))

    def test_non_exempt_cp_modes_still_bypass_radix_cache(self):
        disagg = SimpleNamespace(disaggregation_mode="prefill")
        for cp_strategy, sharded, sharing in (
            ("ring", False, True),
            ("interleave", True, True),
            ("interleave", False, False),
        ):
            parallel = SimpleNamespace(
                enable_prefill_cp=True,
                enable_cp_tp_group_sharing=sharing,
                cp_strategy=cp_strategy,
                enable_kv_cache_sharding=sharded,
                attn_cp_size=16,
            )
            with (
                patch(
                    "sglang.srt.disaggregation.utils.get_parallel",
                    return_value=parallel,
                ),
                patch(
                    "sglang.srt.disaggregation.utils.get_disagg",
                    return_value=disagg,
                ),
            ):
                self.assertTrue(should_bypass_dsa_cp_prefix_cache(is_dsa=True))

    def test_mooncake_effective_src_attn_tp_dedup_under_cp_sharing(self):
        """Under CP-TP sharing, only 1/ratio ranks send replicated MLA KV while all send sharded state."""
        parallel = SimpleNamespace(
            enable_cp_tp_group_sharing=True,
            enable_dsa_cache_layer_split=False,
            enable_prefill_cp=True,
        )
        for cp_size, dst_tp in ((4, 2), (8, 4), (16, 8), (16, 4)):
            ratio = cp_size // dst_tp
            kv_senders = 0
            state_senders = 0
            for cp_rank in range(cp_size):
                mgr = MooncakeKVManager.__new__(MooncakeKVManager)
                mgr.attn_tp_size = 1
                mgr.attn_cp_size = cp_size
                mgr.attn_cp_rank = cp_rank
                mgr.is_hybrid_mla_backend = True
                mgr.kv_args = SimpleNamespace(engine_rank=cp_rank)
                info = SimpleNamespace(dst_attn_tp_size=dst_tp)
                with (
                    patch(
                        "sglang.srt.disaggregation.mooncake.conn.get_parallel",
                        return_value=parallel,
                    ),
                    patch(
                        "sglang.srt.disaggregation.common.conn.get_parallel",
                        return_value=parallel,
                    ),
                ):
                    self.assertEqual(mgr._effective_src_attn_tp(), (cp_size, cp_rank))
                    skip_kv, skip_state = mgr._get_dsa_cache_transfer_skip_flags(info)
                if not skip_kv:
                    kv_senders += 1
                    self.assertEqual(cp_rank % ratio, 0)
                if not skip_state:
                    state_senders += 1
            self.assertEqual(kv_senders, dst_tp)
            self.assertEqual(state_senders, cp_size)

    def test_dcp_topk_merge_caps_max_rows_by_device_sm_count(self):
        """DcpTopKMerge.create must derive CTA cap dynamically from multi_processor_count."""
        for sm_count, world, req_max_rows, expected_cap in (
            (36, 8, 256, 108),   # 890L (36 SM) x 3 CTAs/SM = 108
            (36, 16, 256, 36),   # 890L (36 SM) x 1 CTA/SM = 36 (world=16)
            (132, 8, 256, 256),  # H100 (132 SM) x 3 = 396 -> keeps 256
            (78, 8, 512, 234),   # 78 SM x 3 = 234
        ):
            group = SimpleNamespace(
                world_size=world,
                rank_in_group=0,
                device=torch.device("cpu"),
                cpu_group=object(),
                device_group=SimpleNamespace(group_name="test_dcp"),
            )
            fake_props = SimpleNamespace(multi_processor_count=sm_count)
            captured = {}

            def _fake_numel(w, max_rows, topk, cand_k):
                captured["max_rows"] = max_rows
                return 16

            fake_handle = MagicMock()
            fake_handle.multicast_ptr = 0
            fake_handle.buffer_ptrs = [1] * world
            fake_buf = torch.zeros(16, dtype=torch.int64)

            with (
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_dcp_sharded.get_platform",
                    return_value=SimpleNamespace(is_gfx95=False),
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_dcp_sharded.megakernel_enabled",
                    return_value=(world == 16),
                ),
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_dcp_sharded.in_the_same_node_as",
                    return_value=[True] * world,
                ),
                patch(
                    "torch.cuda.get_device_properties",
                    return_value=fake_props,
                ),
                patch("torch.cuda.synchronize"),
                patch(
                    "sglang.srt.layers.attention.dsa.dsa_dcp_sharded.dcp_topk_merge_buffer_numel",
                    side_effect=_fake_numel,
                ),
                patch(
                    "torch.distributed._symmetric_memory.empty",
                    return_value=fake_buf,
                ),
                patch(
                    "torch.distributed._symmetric_memory.rendezvous",
                    return_value=fake_handle,
                ),
            ):
                merge = DcpTopKMerge.create(
                    group, dcp_rank=0, topk=2048, max_rows=req_max_rows
                )
            self.assertIsNotNone(merge)
            self.assertEqual(captured["max_rows"], expected_cap)
            self.assertEqual(merge.max_rows, expected_cap)

    def test_sail_flashmla_sliding_only_dflash_skips_unused_kv_indices(self):
        """Sliding-only DFLASH MLA skips create_flashmla_kv_indices_triton & get_mla_metadata."""
        backend = SailFlashMLABackend.__new__(SailFlashMLABackend)
        backend.is_dflash_mla_sliding_only = True
        backend.cuda_graph_kv_indices = torch.zeros((32, 8), dtype=torch.int32)
        with patch(
            "sglang.srt.hardware_backend.sail.attention.flashmla_backend.create_flashmla_kv_indices_triton"
        ) as mock_triton:
            backend._apply_decode_target_verify_metadata(
                plan=None,
                bs=8,
                req_pool_indices=torch.arange(8, dtype=torch.int32),
                seq_lens=torch.full((8,), 1024, dtype=torch.int32),
                seq_lens_cpu=None,
                forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            )
            mock_triton.assert_not_called()
        self.assertIsNone(backend.forward_metadata.flashmla_metadata)
        self.assertEqual(tuple(backend.forward_metadata.block_kv_indices.shape), (8, 1))

    def test_disagg_missing_draft_kv_logs_warning_when_pp1(self):
        """PP=1 decode expecting draft KV paired with draftless prefill must warn loudly."""
        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr.prefill_info_table = {}
        mgr.pp_size = 1
        mgr.dcp_size = 1
        mgr.attn_cp_size = 1
        mgr.attn_tp_size = 8
        mgr.attn_dp_size = 1
        mgr.is_mla_backend = False
        mgr.is_hybrid_mla_backend = True
        mgr.kv_cache_dtype_str = "fp8_e4m3"
        mgr.kv_layout = None
        mgr.dsv41_spec_layout = None
        mgr.spec_kv_layout = {"algo": "dflash", "block_size": 5}
        mgr.kv_args = SimpleNamespace(page_size=64, state_types=())
        mgr._check_qsa_attention_mode = MagicMock()
        mgr._check_prefill_state_entries = MagicMock()
        mgr._resolve_rank_mapping = MagicMock()

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "dp_size": 1,
            "attn_tp_size": 8,
            "attn_cp_size": 1,
            "pp_size": 1,
            "page_size": 64,
            "kv_cache_dtype": "fp8_e4m3",
            "follow_bootstrap_room": False,
            "spec_kv_layout": None,
        }
        with (
            patch(
                "sglang.srt.disaggregation.common.conn.requests.get",
                return_value=fake_resp,
            ),
            self.assertLogs(
                "sglang.srt.disaggregation.common.conn", level=logging.WARNING
            ) as cm,
        ):
            self.assertTrue(mgr.try_ensure_parallel_info("127.0.0.1:18998"))
        self.assertTrue(any("spec_kv_layout=None" in line for line in cm.output))

    def test_defer_prealloc_env_override_and_default(self):
        with patch.dict(
            os.environ,
            {"SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION": "0"},
            clear=False,
        ):
            os.environ.pop("SGLANG_OPT_DISAGG_DECODE_DEFER_PREALLOC", None)
            self.assertFalse(envs.SGLANG_OPT_DISAGG_DECODE_DEFER_PREALLOC.get())
            os.environ["SGLANG_OPT_DISAGG_DECODE_DEFER_PREALLOC"] = "1"
            self.assertTrue(envs.SGLANG_OPT_DISAGG_DECODE_DEFER_PREALLOC.get())

    def test_flashkda_prefers_native_fast_track_and_falls_back_to_split_track(self):
        """FlashKDAKernel picks single-call native track_state when PLA supports it,
        and falls back to split-track on older PLA builds."""
        from sglang.srt.layers.attention.linear.kernels.kda_flashkda import (
            FlashKDAKernel,
        )

        kernel = FlashKDAKernel()
        q = torch.zeros((1, 130, 3, 128), dtype=torch.bfloat16)
        k = torch.zeros_like(q)
        v = torch.zeros_like(q)
        g = torch.zeros_like(q)
        beta = torch.zeros((1, 130, 3), dtype=torch.bfloat16)
        ssm_states = torch.zeros((4, 3, 128, 128), dtype=torch.float32)
        cache_indices = torch.tensor([1], dtype=torch.int32)
        qsl = torch.tensor([0, 130], dtype=torch.int32)
        track_state = torch.zeros((1, 3, 128, 128), dtype=torch.float32)
        track_chunk_idx = torch.tensor([2], dtype=torch.int32)

        with (
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashkda.is_sail",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashkda.ppu_pla_prefill_gate_open",
                return_value=True,
            ),
            patch.object(
                FlashKDAKernel, "_can_sail_pla_native_track", return_value=True
            ),
            patch.object(
                FlashKDAKernel, "_flashkda_extend", return_value=v
            ) as mock_ext,
        ):
            kernel.extend(
                q, k, v, g, beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=qsl,
                lower_bound=-5.0,
                extend_seq_lens_cpu=[130],
                return_intermediate_states=True,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
                track_chunk_idx_cpu=(2,),
            )
            mock_ext.assert_called_once()
            _, kw = mock_ext.call_args
            self.assertIs(kw["track_state"], track_state)
            self.assertIs(kw["track_chunk_idx"], track_chunk_idx)
            self.assertNotIn("track_chunk_idx_cpu", kw)

        with (
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashkda.is_sail",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_flashkda.ppu_pla_prefill_gate_open",
                return_value=True,
            ),
            patch.object(
                FlashKDAKernel, "_can_sail_pla_native_track", return_value=False
            ),
            patch.object(
                FlashKDAKernel, "_flashkda_extend", return_value=v
            ) as mock_ext,
        ):
            kernel.extend(
                q, k, v, g, beta,
                ssm_states=ssm_states,
                cache_indices=cache_indices,
                query_start_loc=qsl,
                lower_bound=-5.0,
                extend_seq_lens_cpu=[130],
                return_intermediate_states=True,
                track_state=track_state,
                track_chunk_idx=track_chunk_idx,
                track_chunk_idx_cpu=(2,),
            )
            mock_ext.assert_called_once()
            _, kw = mock_ext.call_args
            self.assertIs(kw["track_state"], track_state)
            self.assertEqual(kw["track_chunk_idx_cpu"], (2,))
            self.assertNotIn("track_chunk_idx", kw)

    def test_dsa_and_dflash_triton_kernels_do_not_specialize_on_bs(self):
        """Decode/verify/draft metadata Triton kernels must not specialize on bs,
        otherwise each unseen batch size triggers a >1s serving-time JIT stall."""
        from sglang.kernels.ops.attention.dsa.metadata import (
            _fused_dsa_decode_metadata_kernel,
            _fused_dsa_draft_extend_metadata_kernel,
            _fused_dsa_target_verify_metadata_kernel,
        )
        from sglang.kernels.ops.speculative.dflash import (
            _prepare_dflash_mamba_commit_kernel,
        )

        for kernel, arg_name in (
            (_fused_dsa_decode_metadata_kernel, "bs"),
            (_fused_dsa_target_verify_metadata_kernel, "bs"),
            (_fused_dsa_draft_extend_metadata_kernel, "bs"),
            (_prepare_dflash_mamba_commit_kernel, "batch_size"),
        ):
            self.assertNotIn(arg_name, kernel.constexprs)
            self.assertIn(arg_name, kernel.do_not_specialize)
        self.assertIn("max_splits", _fused_dsa_target_verify_metadata_kernel.do_not_specialize)


if __name__ == "__main__":
    unittest.main()
