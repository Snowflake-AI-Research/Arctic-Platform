import ast
import importlib.metadata
import inspect
import logging
import textwrap

import pytest

from arctic_platform.inference.vllm import aligned_prefill_chunks
from arctic_platform.inference.vllm import config
from arctic_platform.inference.vllm import decoded_tail_prefix_hit
from arctic_platform.inference.vllm import deepseek_v41_lora
from arctic_platform.inference.vllm import dense_prompt_logprobs
from arctic_platform.inference.vllm import dense_sample_logprobs
from arctic_platform.inference.vllm import flashmla_sparse_dcp
from arctic_platform.inference.vllm import gdn_batch_invariance
from arctic_platform.inference.vllm import glm5_batch_invariance
from arctic_platform.inference.vllm import glm5next_lora
from arctic_platform.inference.vllm import glm5next_mhc_post_pre
from arctic_platform.inference.vllm import hybrid_state_fixes
from arctic_platform.inference.vllm import kda_spec_single_state
from arctic_platform.inference.vllm import kv_group_size
from arctic_platform.inference.vllm import layer_digest
from arctic_platform.inference.vllm import mamba_completion_refresh
from arctic_platform.inference.vllm import mrope_yarn
from arctic_platform.inference.vllm import packed_kv_pages
from arctic_platform.inference.vllm import pp_kv_cache_groups
from arctic_platform.inference.vllm import pp_routed_experts
from arctic_platform.inference.vllm import prefill_chunk_report
from arctic_platform.inference.vllm import required_patches
from arctic_platform.inference.vllm import router_replay
from arctic_platform.inference.vllm import sampler_profile
from arctic_platform.inference.vllm import sparse_mla_verify_rows
from arctic_platform.inference.vllm import sparse_topk_order
from arctic_platform.inference.vllm import spec_decode_grammar
from arctic_platform.inference.vllm import tp_spec_decode_sync
from arctic_platform.inference.vllm import window_prefix_hits
from arctic_platform.inference.vllm import xgrammar_stop_mask


def test_required_vllm_patches_are_applied_together(monkeypatch):
    calls = []
    monkeypatch.setattr(
        router_replay,
        "ensure_router_replay_vllm_patches",
        lambda: calls.append("router"),
    )
    monkeypatch.setattr(
        pp_routed_experts,
        "ensure_pp_routed_experts",
        lambda: calls.append("pp_routed_experts"),
    )
    monkeypatch.setattr(
        pp_kv_cache_groups,
        "ensure_pp_kv_cache_groups_fix",
        lambda: calls.append("pp_kv_cache_groups"),
    )
    monkeypatch.setattr(
        decoded_tail_prefix_hit,
        "ensure_decoded_tail_prefix_hit",
        lambda: calls.append("decoded_tail_prefix_hit"),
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
        dense_sample_logprobs,
        "ensure_dense_sample_logprobs_patch",
        lambda: calls.append("dense_sample_logprobs"),
    )
    monkeypatch.setattr(
        flashmla_sparse_dcp,
        "ensure_flashmla_sparse_bf16_dcp",
        lambda: calls.append("flashmla_sparse_bf16_dcp"),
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
        sparse_topk_order,
        "apply_sparse_topk_order_fix",
        lambda: calls.append("sparse_topk_order"),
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
        packed_kv_pages,
        "ensure_packed_kv_pages_patch",
        lambda: calls.append("packed_kv_pages"),
    )
    monkeypatch.setattr(
        window_prefix_hits,
        "ensure_window_prefix_hits_patch",
        lambda: calls.append("window_prefix_hits"),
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
        kda_spec_single_state,
        "ensure_kda_spec_single_state_patch",
        lambda: calls.append("kda_spec_single_state"),
    )

    monkeypatch.setattr(
        sparse_mla_verify_rows,
        "ensure_sparse_mla_verify_rows_skip_dense_mha",
        lambda: calls.append("sparse_mla_verify_rows"),
    )
    monkeypatch.setattr(
        glm5next_mhc_post_pre,
        "ensure_glm5next_mhc_post_pre",
        lambda: calls.append("glm5next_mhc_post_pre"),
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
    monkeypatch.setattr(sampler_profile, "ensure_sampler_profile", lambda: calls.append("sampler_profile"))

    required_patches.apply_required_vllm_patches()

    assert calls == [
        "router",
        "pp_routed_experts",
        "pp_kv_cache_groups",
        "decoded_tail_prefix_hit",
        "xgrammar",
        "dense_prompt_logprobs",
        "dense_sample_logprobs",
        "flashmla_sparse_bf16_dcp",
        "spec_decode_grammar",
        "hybrid_state",
        "tp_spec_decode_sync",
        "sparse_topk_order",
        "glm5next_lora",
        "kv_group_size",
        "packed_kv_pages",
        "window_prefix_hits",
        "dflash_max_position",
        "mrope_yarn",
        "mamba_completion_refresh",
        "deepseek_v41_lora",
        "sparse_mla_verify_rows",
        "kda_spec_single_state",
        "glm5next_mhc_post_pre",
        "glm5_batch_invariance",
        "gdn_batch_invariance",
        "aligned_prefill_chunks",
        "prefill_chunk_report",
        "layer_digest",
        "sampler_profile",
    ]


def _stub_every_patch_helper(monkeypatch):
    # The helpers are whatever apply_required_vllm_patches imports, so the test holds on any base that adds one.
    calls = []
    source = textwrap.dedent(inspect.getsource(required_patches.apply_required_vllm_patches))
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom):
            module = importlib.import_module(node.module)
            for alias in node.names:

                def stub(name=alias.name):
                    calls.append(name)

                stub.__name__ = alias.name
                monkeypatch.setattr(module, alias.name, stub)
    return calls


class _Distribution:
    version = "9.9.9rc1"

    def __init__(self, direct_url):
        self.direct_url = direct_url

    def read_text(self, name):
        return self.direct_url if name == "direct_url.json" else None


@pytest.mark.parametrize(
    "distribution, identity",
    [
        (
            _Distribution('{"url": "https://example.com/a.git", "vcs_info": {"vcs": "git", "commit_id": "0123abcd"}}'),
            "Arctic-Platform 9.9.9rc1 (commit 0123abcd)",
        ),
        (_Distribution('{"url": "file:///src", "dir_info": {}}'), "Arctic-Platform 9.9.9rc1 (commit unknown)"),
        (_Distribution(None), "Arctic-Platform 9.9.9rc1 (commit unknown)"),
        (_Distribution("{"), "Arctic-Platform (unreadable metadata)"),
        (None, "Arctic-Platform (not installed)"),
    ],
    ids=["vcs-install", "directory-install", "wheel", "invalid-provenance", "not-installed"],
)
def test_one_startup_line_names_the_package_and_every_patch_it_ran(monkeypatch, caplog, distribution, identity):
    calls = _stub_every_patch_helper(monkeypatch)

    def find(name):
        if distribution is None:
            raise importlib.metadata.PackageNotFoundError(name)
        assert name == "arctic_platform"
        return distribution

    monkeypatch.setattr(importlib.metadata, "distribution", find)
    caplog.set_level(logging.INFO, logger="arctic_platform.inference")

    required_patches.apply_required_vllm_patches()
    required_patches.apply_required_vllm_patches()
    required_patches.log_required_vllm_patches()

    ran = list(dict.fromkeys(calls))
    assert [r.getMessage() for r in caplog.records if r.name == required_patches.logger.name] == [
        f"{identity} ran required vLLM patches: {', '.join(ran)}"
    ]
