# SPDX-License-Identifier: Apache-2.0
"""Validate prefill CP for hybrid models that shard recurrent heads over CP."""

from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    resolved_view,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.runtime_context import get_platform

# These models shard token rows for attention and gather the sequence for
# recurrent heads. Other models keep the ordinary prefill CP path.
_KIMI_LINEAR_MODELS: set[str] = {
    "KimiLinearForCausalLM",
    "KimiK3LinearForCausalLM",
    "KimiK3ForConditionalGeneration",
}
_SUPPORTED_MODELS: set[str] = {
    "Glm5NextForConditionalGeneration",
    "Qwen4ExpForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
} | _KIMI_LINEAR_MODELS
# Models whose DSA layers run interleave CP; the others use zigzag.
_INTERLEAVE_MODELS: set[str] = {
    "Glm5NextForConditionalGeneration",
    "KimiK31ForConditionalGeneration",
}


def resolve_cp_tp_group_sharing(server_args: Any, model: Any) -> None:
    cfg, view = resolving_view(server_args), resolved_view(server_args)
    if not cfg.enable_prefill_cp or view.attn_cp_size <= 1:
        return
    arch = model.hf_config.architectures[0]
    if arch not in _SUPPORTED_MODELS:
        if mambaish_config(model) is not None:
            raise ValueError(
                f"Linear-attention prefill CP is not integrated with {arch}."
            )
        return
    is_kimi_linear = arch in _KIMI_LINEAR_MODELS
    # K3 and K3.1 on PPU shard the recurrent heads within each CP replica.
    # Their MLA layers retain the model-specific zigzag or interleave layout.
    replica_cp = (
        arch in ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration")
        and view.attn_dp_size > 1
        and get_platform().is_sail
    )
    replicas = view.attn_dp_size if replica_cp else 1
    if view.attn_cp_size * replicas != cfg.tp_size:
        raise ValueError(
            "CP-TP group sharing requires CP to cover every rank in the linear "
            f"attention group, got attn_cp_size={view.attn_cp_size}, "
            f"attn_dp_size={view.attn_dp_size}, tp_size={cfg.tp_size}."
        )
    if replica_cp and view.moe_a2a_backend not in ("deepep", "megamoe"):
        # Both PPU backends enforce EP=TP in handle_a2a_moe and dispatch
        # local token rows. The TP-only MoE gathers rows from unrelated DPs.
        raise ValueError(
            "Kimi CP with attention DP requires --moe-a2a-backend deepep or megamoe."
        )
    qwen_interleave_moe = (
        arch == "Qwen4ExpForConditionalGeneration"
        and cfg.cp_strategy == "interleave"
        and view.moe_a2a_backend == "megamoe"
    )
    strategy = (
        "interleave" if arch in _INTERLEAVE_MODELS or qwen_interleave_moe else "zigzag"
    )
    if cfg.cp_strategy != strategy:
        raise ValueError(f"CP-TP group sharing requires --cp-strategy {strategy}.")

    # This hook runs before speculative defaults and NEXTN alias resolution.
    # Native MTP keeps the target's CP/TP placement. DFLASH consumes the
    # target's gathered hidden states and runs its draft with ordinary TP.
    # Both integrated and PD prefill consume the CP-gathered target states.
    if cfg.speculative_algorithm is not None:
        # Native MTP with interleave CP and MegaMoE requires Mooncake PD prefill.
        if qwen_interleave_moe and cfg.disaggregation_mode != "prefill":
            raise ValueError(
                "--speculative-algorithm is not supported with interleave CP and MegaMoE "
                "unless running in disaggregation prefill mode."
            )
        if arch == "KimiK31ForConditionalGeneration":
            if cfg.speculative_algorithm.upper() != "DFLASH":
                raise ValueError(
                    "Kimi-K3.1 CP-TP group sharing only supports "
                    "--speculative-algorithm DFLASH."
                )
        elif (
            arch == "Qwen4ExpForConditionalGeneration"
            and cfg.speculative_algorithm.upper() == "DFLASH"
        ):
            raise ValueError("Qwen4 CP-TP group sharing supports native MTP only.")
        elif arch not in (
            "Glm5NextForConditionalGeneration",
            "Qwen4ExpForConditionalGeneration",
        ):
            raise ValueError(
                "--speculative-algorithm is not supported with CP-TP group sharing."
            )
        elif cfg.speculative_algorithm != "DFLASH" and (
            cfg.speculative_algorithm.upper() not in ("EAGLE", "NEXTN")
            or cfg.speculative_draft_model_path not in (None, cfg.model_path)
            or cfg.speculative_eagle_topk not in (None, 1)
        ):
            raise ValueError(
                "CP/TP group sharing only supports DFLASH or native MTP with top-k 1."
            )

    unsupported = {
        "enable-dsa-cache-layer-split": cfg.enable_dsa_cache_layer_split,
        "dcp-size > 1": cfg.dcp_size > 1,
        "enable-mixed-chunk": cfg.enable_mixed_chunk,
        "moe-dp-size > 1": cfg.moe_dp_size > 1,
    }
    if arch == "Qwen4ExpForConditionalGeneration" or is_kimi_linear:
        cp_ep = qwen_interleave_moe or replica_cp
        unsupported |= {
            # On the TP-only path:
            # The MoE runs TP experts on rows gathered over the TP group.
            "ep-size > 1": not cp_ep and view.ep_size > 1,
            "moe-a2a-backend": not cp_ep and view.moe_a2a_backend != "none",
            # Waterfill can turn on DeepEP and EP after this hook.
            "enable-waterfill": cfg.enable_waterfill,
            # Prefill only: a decode node serves plain TP.
            "disaggregation-mode decode": cfg.disaggregation_mode == "decode",
        }
        if qwen_interleave_moe:
            unsupported["pp-size > 1"] = cfg.pp_size > 1
            if cfg.disaggregation_mode == "prefill":
                unsupported["disaggregation-transfer-backend != mooncake"] = (
                    cfg.disaggregation_transfer_backend != "mooncake"
                )
        elif is_kimi_linear:
            unsupported |= {
                "pp-size > 1": cfg.pp_size > 1,
                "attn-dp-size > 1": view.attn_dp_size > 1 and not replica_cp,
                "disaggregation-mode != null": cfg.disaggregation_mode != "null",
            }
    elif arch == "Glm5NextForConditionalGeneration":
        if cfg.disaggregation_mode != "null":
            # PPU-only exemption mirroring the Qwen4Exp interleave-MegaMoE gate
            # and the upstream NPU ep-size carve-out: under interleave CP the
            # MoE keeps its MegaMoE EP expert partition instead of running TP
            # experts on TP-gathered rows, on the PD prefill worker only.
            glm_megamoe_ep = (
                get_platform().is_sail
                and cfg.cp_strategy == "interleave"
                and view.moe_a2a_backend == "megamoe"
                and cfg.disaggregation_mode == "prefill"
            )
            # Decode pairs with this prefill as plain TP whether it runs no
            # speculation or one of the algorithms the check above admits.
            unsupported |= {
                "disaggregation-mode decode": cfg.disaggregation_mode == "decode",
                "disaggregation-transfer-backend != mooncake": (
                    cfg.disaggregation_transfer_backend != "mooncake"
                ),
                "pp-size > 1": cfg.pp_size > 1,
                "dp-size > 1": cfg.dp_size > 1,
                "ep-size > 1": view.ep_size > 1 and not glm_megamoe_ep,
            }
    elif arch == "KimiK31ForConditionalGeneration":
        # Prefill only: the decode node serves TP (+ DCP).
        unsupported["disaggregation-mode decode"] = cfg.disaggregation_mode == "decode"
    for flag, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"--{flag} is not supported with CP-TP group sharing.")
    # Decode sees this prefill as TP cp_size, while its sender stages by
    # attention TP 1, so the two would pick different staging layouts.
    if cfg.disaggregation_mode == "prefill" and envs.SGLANG_DISAGG_STAGING_BUFFER.get():
        raise ValueError(
            "SGLANG_DISAGG_STAGING_BUFFER is not supported with CP-TP group sharing."
        )

    if (
        qwen_interleave_moe
        and cfg.speculative_algorithm is not None
        and view.speculative_moe_a2a_backend in (None, "megamoe", "mooncake", "pplx")
    ):
        raise ValueError(
            "Native MTP with interleave CP and MegaMoE on PD prefill requires "
            "a compatible draft MoE backend. "
            "Set --speculative-moe-a2a-backend deepep."
        )

    if (
        qwen_interleave_moe
        and cfg.speculative_algorithm is not None
        and view.speculative_moe_a2a_backend == "deepep"
        and cfg.deepep_mode == "normal"
    ):
        declare_resolution(
            server_args,
            "resolve_cp_tp_group_sharing",
            cuda_graph_config=with_phase(
                cfg.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
            ),
        )

    linear_config = mambaish_config(model)
    if arch in ("KimiK3LinearForCausalLM", "KimiK3ForConditionalGeneration"):
        prefill_backend, _ = attention_backends_of(view)
        if prefill_backend not in ("fa3", "fa4"):
            raise ValueError(
                "Kimi-K3 prefill CP requires --prefill-attention-backend fa3 or fa4 "
                "(or --attention-backend fa3 or fa4) for absorbed MLA."
            )
        if prefill_backend == "fa4":
            if not get_platform().is_sm100_or_sm110:
                raise ValueError(
                    "Kimi-K3 prefill CP with fa4 requires SM100/SM110 for absorbed MLA."
                )
            if (
                linear_config.kv_lora_rank != 512
                or linear_config.qk_rope_head_dim != 64
            ):
                raise ValueError(
                    "Kimi-K3 prefill CP with fa4 requires kv_lora_rank=512 "
                    "and qk_rope_head_dim=64."
                )
    if getattr(linear_config, "linear_num_key_heads", None) is not None:
        heads = {
            name: getattr(linear_config, name)
            for name in ("linear_num_key_heads", "linear_num_value_heads")
        }
    else:
        heads = {"num_heads": linear_config.linear_attn_config["num_heads"]}
    # All recurrent heads must be present in each group that shares a sequence.
    for name, count in heads.items():
        if count % view.attn_cp_size:
            raise ValueError(
                f"{name}={count} must be divisible by --attn-cp-size={view.attn_cp_size}."
            )

    fields = {"enable_cp_tp_group_sharing": True}
    if replica_cp:
        # The dense MLP consumes local CP rows. Its reduction must never sum
        # different sequences across the attention-DP boundary.
        fields["enable_dense_mlp_attn_tp"] = True
    if arch == "Qwen4ExpForConditionalGeneration" or is_kimi_linear:
        # These sequence collectives still have batch-dependent sizes.
        fields["cuda_graph_config"] = with_phase(
            cfg.cuda_graph_config, Phase.PREFILL, backend=Backend.DISABLED
        )
    declare_resolution(server_args, "resolve_cp_tp_group_sharing", **fields)
