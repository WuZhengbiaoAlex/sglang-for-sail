from __future__ import annotations

from itertools import groupby
from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.sail.attention.flash_attention import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
    get_scheduler_metadata,
)
from sglang.srt.hardware_backend.sail.attention.flash_mla import (
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from sglang.srt.layers.attention.flashattention_backend import (
    FlashAttentionBackend,
    FlashAttentionMultiStepBackend,
)
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner


class SailFlashAttentionBackend(FlashAttentionBackend):
    """FlashAttention backend running on the SAIL FA3 build."""

    def __init__(self, model_runner: ModelRunner, *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        parallel = get_parallel()
        if (
            self.use_mla
            and parallel.enable_prefill_cp
            and parallel.cp_strategy == "zigzag"
            and "KimiK3ForConditionalGeneration"
            in (model_runner.model_config.hf_config.architectures or ())
        ):
            if self.kv_cache_dtype != torch.bfloat16:
                raise ValueError("SAIL K3 zigzag MLA prefill requires a BF16 KV cache.")
            if self.page_size % 16:
                raise ValueError(
                    "SAIL K3 zigzag MLA prefill requires --page-size divisible by 16."
                )
            self._forward_paged_mla_cp = self._forward_k3_paged_mla_cp

    @staticmethod
    def _forward_k3_paged_mla_cp(q_nope, q_rope, kv_cache, page_table, meta, scaling):
        # SAIL FA3 has no qv operand. Dense FlashMLA consumes [latent, RoPE]
        # together and uses the latent part of the same paged K as the value.
        q = torch.cat((q_nope, q_rope), dim=-1)
        head_dim_v = q_nope.shape[-1]
        result = torch.empty_like(q_nope, memory_format=torch.contiguous_format)
        row = 0
        for widths, ends in (
            (meta.actual_seq_q_prev_list, meta.kv_len_prev_tensor),
            (meta.actual_seq_q_next_list, meta.kv_len_next_tensor),
        ):
            request = 0
            # FlashMLA takes rectangular [B, S, H, D] queries. Adjacent
            # requests with the same width share a launch. The lower-right
            # causal mask uses the KV end of this request's zigzag half.
            for width, group in groupby(widths):
                batch = sum(1 for _ in group)
                stop = request + batch
                if width:
                    rows = batch * width
                    cache_lens = ends[request:stop]
                    sched, splits = get_mla_metadata(cache_lens, width * q.size(1), 1)
                    out, _ = flash_mla_with_kvcache(
                        q=q[row : row + rows].view(batch, width, *q.shape[1:]),
                        k_cache=kv_cache,
                        block_table=page_table[request:stop],
                        cache_seqlens=cache_lens,
                        head_dim_v=head_dim_v,
                        tile_scheduler_metadata=sched,
                        num_splits=splits,
                        softmax_scale=scaling,
                        causal=True,
                    )
                    result[row : row + rows].copy_(out.flatten(0, 1))
                    row += rows
                request = stop
        result[row:].zero_()  # DP padding has no corresponding pagetable.
        return result

    def _init_flash_attention_functions(self, device_capability):
        if self.fa_impl_ver != 3:
            raise NotImplementedError(
                f"FA{self.fa_impl_ver} is not supported on SAIL; use fa3."
            )
        if self.fa3_upgrades_to_fa4:
            raise NotImplementedError("FA4 layers are not supported on SAIL.")
        self._fa_kernels = {3: (flash_attn_varlen_func, flash_attn_with_kvcache)}
        self._get_scheduler_metadata = get_scheduler_metadata
        self._get_fa_runtime_policy = None


class SailFlashAttentionMultiStepBackend(FlashAttentionMultiStepBackend):
    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        fa_impl_ver: int = 3,
    ):
        self.model_runner = model_runner
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.runner_ids = model_runner.runner_ids
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                SailFlashAttentionBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    fa_impl_ver=fa_impl_ver,
                )
            )
        self.attn_backend_list = self.attn_backends
        self.forward_metadata = None
