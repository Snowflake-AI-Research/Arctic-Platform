from arctic_platform.inference.vllm import aligned_prefill_chunks
from arctic_platform.inference.vllm import config
from arctic_platform.inference.vllm import deepseek_v41_lora
from arctic_platform.inference.vllm import dense_prompt_logprobs
from arctic_platform.inference.vllm import gdn_batch_invariance
from arctic_platform.inference.vllm import glm5_batch_invariance
from arctic_platform.inference.vllm import glm5next_lora
from arctic_platform.inference.vllm import hybrid_state_fixes
from arctic_platform.inference.vllm import kv_group_size
from arctic_platform.inference.vllm import layer_digest
from arctic_platform.inference.vllm import mamba_batch_invariance
from arctic_platform.inference.vllm import mamba_completion_refresh
from arctic_platform.inference.vllm import moe_tile_configs
from arctic_platform.inference.vllm import mrope_yarn
from arctic_platform.inference.vllm import prefill_chunk_report
from arctic_platform.inference.vllm import required_patches
from arctic_platform.inference.vllm import router_replay
from arctic_platform.inference.vllm import spec_decode_grammar
from arctic_platform.inference.vllm import tp_spec_decode_sync
from arctic_platform.inference.vllm import xgrammar_stop_mask


def test_required_vllm_patches_are_applied_together(monkeypatch):
    calls = []
    monkeypatch.setattr(
        router_replay,
        "ensure_router_replay_vllm_patches",
        lambda: calls.append("router"),
    )
    monkeypatch.setattr(
        xgrammar_stop_mask,
        "ensure_xgrammar_stop_mask_fix",
        lambda: calls.append("xgrammar"),
    )
    monkeypatch.setattr(
        dense_prompt_logprobs,
        "ensure_dense_prompt_logprobs_patch",
        lambda: calls.append("dense_prompt_logprobs"),
    )
    monkeypatch.setattr(
        spec_decode_grammar,
        "ensure_spec_decode_grammar_fix",
        lambda: calls.append("spec_decode_grammar"),
    )
    monkeypatch.setattr(
        hybrid_state_fixes,
        "apply_hybrid_state_fixes",
        lambda: calls.append("hybrid_state"),
    )
    monkeypatch.setattr(
        tp_spec_decode_sync,
        "ensure_tp_spec_decode_sync",
        lambda: calls.append("tp_spec_decode_sync"),
    )
    monkeypatch.setattr(
        config,
        "ensure_dflash_max_position_patch",
        lambda: calls.append("dflash_max_position"),
    )
    monkeypatch.setattr(glm5next_lora, "ensure_glm5next_lora", lambda: calls.append("glm5next_lora"))
    monkeypatch.setattr(
        kv_group_size,
        "ensure_kv_group_size_patch",
        lambda: calls.append("kv_group_size"),
    )
    monkeypatch.setattr(
        mrope_yarn,
        "ensure_mrope_yarn_fix",
        lambda: calls.append("mrope_yarn"),
    )

    monkeypatch.setattr(
        mamba_completion_refresh,
        "ensure_mamba_completion_refresh",
        lambda: calls.append("mamba_completion_refresh"),
    )
    monkeypatch.setattr(
        deepseek_v41_lora,
        "ensure_deepseek_v41_lora",
        lambda: calls.append("deepseek_v41_lora"),
    )

    monkeypatch.setattr(
        glm5_batch_invariance,
        "ensure_glm5_batch_invariance",
        lambda: calls.append("glm5_batch_invariance"),
    )
    monkeypatch.setattr(
        gdn_batch_invariance,
        "ensure_gdn_batch_invariance",
        lambda: calls.append("gdn_batch_invariance"),
    )
    monkeypatch.setattr(
        mamba_batch_invariance,
        "ensure_mamba_batch_invariance",
        lambda: calls.append("mamba_batch_invariance"),
    )
    monkeypatch.setattr(
        moe_tile_configs,
        "ensure_moe_stock_tile_configs",
        lambda: calls.append("moe_tile_configs"),
    )

    monkeypatch.setattr(
        aligned_prefill_chunks,
        "ensure_aligned_prefill_chunks",
        lambda: calls.append("aligned_prefill_chunks"),
    )

    monkeypatch.setattr(
        prefill_chunk_report,
        "ensure_prefill_chunk_report",
        lambda: calls.append("prefill_chunk_report"),
    )

    monkeypatch.setattr(layer_digest, "ensure_layer_digest", lambda: calls.append("layer_digest"))

    required_patches.apply_required_vllm_patches()

    assert calls == [
        "router",
        "xgrammar",
        "dense_prompt_logprobs",
        "spec_decode_grammar",
        "hybrid_state",
        "tp_spec_decode_sync",
        "glm5next_lora",
        "kv_group_size",
        "dflash_max_position",
        "mrope_yarn",
        "mamba_completion_refresh",
        "deepseek_v41_lora",
        "glm5_batch_invariance",
        "gdn_batch_invariance",
        "mamba_batch_invariance",
        "moe_tile_configs",
        "aligned_prefill_chunks",
        "prefill_chunk_report",
        "layer_digest",
    ]
