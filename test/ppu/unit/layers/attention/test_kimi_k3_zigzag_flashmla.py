"""Check causal K3 MLA with unequal request widths, paged prefixes and DP padding."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.sail.attention.flashattention_backend import (
    SailFlashAttentionBackend,
)


@unittest.skipUnless(
    torch.cuda.is_available() and "890" in torch.cuda.get_device_name(),
    "requires an M890 PPU and its FlashMLA build",
)
class TestKimiK3ZigzagFlashMLA(unittest.TestCase):
    def test_causal_paged_halves(self):
        device = torch.device("cuda")
        torch.manual_seed(117)
        heads, width, v_width = 96, 576, 512
        scale = width**-0.5
        # Different prefixes, nonconsecutive physical pages, and an equal-width
        # run exercise both single-request and grouped rectangular launches.
        prev_widths, next_widths = [8, 8, 3], [7, 8, 5]
        prev_ends, next_ends = [68, 44, 30], [82, 79, 64]
        tables = torch.tensor(
            [[4, 1], [0, 5], [3, 2]], dtype=torch.int32, device=device
        )
        cache = torch.randn(6, 64, 1, width, dtype=torch.bfloat16, device=device)
        rows = sum(prev_widths + next_widths)
        query = torch.randn(rows + 4, heads, width, dtype=torch.bfloat16, device=device)
        meta = SimpleNamespace(
            actual_seq_q_prev_list=prev_widths,
            actual_seq_q_next_list=next_widths,
            kv_len_prev_tensor=torch.tensor(
                prev_ends, dtype=torch.int32, device=device
            ),
            kv_len_next_tensor=torch.tensor(
                next_ends, dtype=torch.int32, device=device
            ),
        )
        result = SailFlashAttentionBackend._forward_k3_paged_mla_cp(
            query[..., :v_width], query[..., v_width:], cache, tables, meta, scale
        )
        row = 0
        for widths, ends in ((prev_widths, prev_ends), (next_widths, next_ends)):
            for request, (count, end) in enumerate(zip(widths, ends)):
                keys = cache[tables[request].long(), :, 0].reshape(-1, width).float()
                for visible in range(end - count + 1, end + 1):
                    scores = (query[row].float() @ keys[:visible].T) * scale
                    expected = scores.softmax(-1) @ keys[:visible, :v_width]
                    torch.testing.assert_close(
                        result[row].float(), expected, atol=0.02, rtol=0.02
                    )
                    row += 1
        self.assertTrue((result[rows:] == 0).all())


if __name__ == "__main__":
    unittest.main()
