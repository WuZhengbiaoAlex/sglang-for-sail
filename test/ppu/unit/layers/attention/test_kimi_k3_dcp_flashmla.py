"""Check the PPU dense MLA DCP partial against FP32 for eager and graph replay."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.sail.attention import flashmla_backend as sail
from sglang.srt.model_executor.forward_mode import ForwardMode


@unittest.skipUnless(
    torch.cuda.is_available() and "890" in torch.cuda.get_device_name(),
    "requires an M890 PPU and its FlashMLA build",
)
class TestKimiK3DcpFlashMLA(unittest.TestCase):
    def test_verify_last_rank(self):
        self._check_replay(ForwardMode.TARGET_VERIFY, 7)

    def test_decode_first_rank(self):
        self._check_replay(ForwardMode.DECODE, 0)

    def _check_replay(self, mode, rank):
        torch.manual_seed(17)
        device = torch.device("cuda")
        world, heads = 8, 96
        width = 8 if mode.is_target_verify() else 1
        backend = sail.SailFlashMLABackend.__new__(sail.SailFlashMLABackend)
        backend.device = device
        backend.is_k3_dcp_target = True
        backend.is_dflash_mla_draft = False
        backend.is_draft_runner = backend.skip_prefill = False
        backend.num_q_heads, backend.dcp_world_size = heads // world, world
        backend.kv_lora_rank, backend.max_context_len = 512, 1024
        backend.num_draft_tokens = width
        backend._eager_kv_indices_buf = None
        backend.runner_ids = SimpleNamespace(full_v2p_table=None)
        # Virtual pages are 8 * 64 tokens. Both sequences use nonconsecutive pages.
        pages = torch.tensor([[3, 5], [1, 4]], device=device)
        pos = torch.arange(1024, device=device)
        backend.req_to_token = (pages[:, pos // 512] * 512 + pos % 512).int()
        cache = torch.randn(384, 1, 576, device=device, dtype=torch.bfloat16)
        backend.token_to_kv_pool = SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda _: SimpleNamespace(key=lambda: cache)
            )
        )
        backend.init_cuda_graph_state(max_bs=2, max_num_tokens=16)
        layer = SimpleNamespace(
            tp_q_head_num=heads,
            v_head_dim=512,
            head_dim=576,
            scaling=576**-0.5,
            layer_id=0,
        )
        # Include two padding rows, which must stay neutral in the cross-rank merge.
        query = torch.randn(
            2 * width + 2, heads, 576, device=device, dtype=torch.bfloat16
        )
        batch = SimpleNamespace(
            batch_size=2,
            spec_info=SimpleNamespace(draft_token_num=width),
            forward_mode=mode,
            req_pool_indices=torch.tensor([1, 0], device=device),
            seq_lens=torch.tensor([0, 507], device=device),
        )

        def forward():
            run = (
                backend.forward_extend
                if batch.forward_mode.is_target_verify()
                else backend.forward_decode
            )
            return run(query, None, None, layer, batch, False)

        def check(out, lse):
            for row in range(query.shape[0]):
                req, j = divmod(row, width)
                if req < batch.batch_size:
                    end = int(batch.seq_lens[req]) + (
                        j + 1 if mode.is_target_verify() else 0
                    )
                    positions = torch.arange(end, device=device)[rank::world]
                if req >= batch.batch_size or not positions.numel():
                    self.assertTrue((out[row] == 0).all())
                    self.assertTrue(torch.isneginf(lse[row]).all())
                    continue
                physical = (
                    backend.req_to_token[batch.req_pool_indices[req], positions]
                    // world
                )
                keys = cache[physical.long(), 0].float()
                scores = query[row].float() @ keys.T * layer.scaling
                expected = scores.softmax(-1) @ keys[:, :512]
                torch.testing.assert_close(
                    out[row].view(heads, 512).float(), expected, atol=0.025, rtol=0.025
                )
                torch.testing.assert_close(
                    lse[row], scores.logsumexp(-1), atol=0.015, rtol=0.005
                )

        with patch.object(
            sail, "get_parallel", return_value=SimpleNamespace(dcp_rank=rank)
        ):
            backend.init_forward_metadata(batch)
            check(*forward())
            backend.init_forward_metadata_out_graph(batch, in_capture=True)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                backend.init_forward_metadata_in_graph(batch)
                out, lse = forward()
            for lengths, requests in [([0, 507], [1, 0]), ([514, 6], [0, 1])]:
                batch.seq_lens.copy_(torch.tensor(lengths, device=device))
                batch.req_pool_indices.copy_(torch.tensor(requests, device=device))
                backend.init_forward_metadata_out_graph(batch)
                graph.replay()
                check(out, lse)
            batch.batch_size = 0
            batch.forward_mode = ForwardMode.IDLE
            backend.init_forward_metadata(batch)
            check(*forward())
            backend.init_forward_metadata_out_graph(batch)
            check(*forward())


if __name__ == "__main__":
    unittest.main()
