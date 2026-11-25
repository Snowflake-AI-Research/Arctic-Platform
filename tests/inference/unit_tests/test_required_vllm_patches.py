import importlib.metadata
import logging

import pytest

from arctic_platform.inference.vllm import config
from arctic_platform.inference.vllm import deepseek_v41_lora
from arctic_platform.inference.vllm import dense_prompt_logprobs
from arctic_platform.inference.vllm import glm5next_lora
from arctic_platform.inference.vllm import hybrid_state_fixes
from arctic_platform.inference.vllm import kv_group_size
from arctic_platform.inference.vllm import mamba_completion_refresh
from arctic_platform.inference.vllm import mrope_yarn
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
    ]


PATCHES = [
    (router_replay, "ensure_router_replay_vllm_patches"),
    (xgrammar_stop_mask, "ensure_xgrammar_stop_mask_fix"),
    (dense_prompt_logprobs, "ensure_dense_prompt_logprobs_patch"),
    (spec_decode_grammar, "ensure_spec_decode_grammar_fix"),
    (hybrid_state_fixes, "apply_hybrid_state_fixes"),
    (tp_spec_decode_sync, "ensure_tp_spec_decode_sync"),
    (glm5next_lora, "ensure_glm5next_lora"),
    (kv_group_size, "ensure_kv_group_size_patch"),
    (config, "ensure_dflash_max_position_patch"),
    (mrope_yarn, "ensure_mrope_yarn_fix"),
    (mamba_completion_refresh, "ensure_mamba_completion_refresh"),
    (deepseek_v41_lora, "ensure_deepseek_v41_lora"),
]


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
    for module, name in PATCHES:

        def stub():
            pass

        stub.__name__ = name
        monkeypatch.setattr(module, name, stub)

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

    assert [r.getMessage() for r in caplog.records] == [
        f"{identity} ran required vLLM patches: {', '.join(name for _, name in PATCHES)}"
    ]
