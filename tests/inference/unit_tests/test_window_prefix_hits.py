"""Sliding-window prefix hits at the hash grain, with window blocks that fill the slab.

CPU only: vLLM's own planner and KV cache manager on a synthetic hybrid layout (sparse MLA with an
indexer and tail ring, Mamba-style linear attention, a sliding-window draft model) packed
block-outermost. A KV store records which token prefix each attention cache slot holds, written as
the engine would write it (draft query rows past the accepted tokens included), so every hit is
checked against the KV it would serve.
"""

import itertools
import os
from collections import defaultdict
from dataclasses import replace

import pytest
import torch

pytest.importorskip("vllm")

from vllm import envs  # noqa: E402
from vllm.config import VllmConfig  # noqa: E402
from vllm.config.cache import _layout_from_name  # noqa: E402
from vllm.config.speculative import SpeculativeConfig  # noqa: E402
from vllm.distributed.kv_events import BlockRemoved, BlockStored  # noqa: E402
from vllm.multimodal.inputs import MultiModalFeatureSpec, PlaceholderRange  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.utils.math_utils import cdiv  # noqa: E402
from vllm.v1.attention.backend import MultipleOf  # noqa: E402
from vllm.v1.core import kv_cache_planning as planning  # noqa: E402
from vllm.v1.core import kv_cache_utils  # noqa: E402
from vllm.v1.core.block_pool import BlockPool  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    CircularBufferManager, DFlashSlidingWindowManager, FullAttentionManager, MambaManager, SlidingWindowManager,
)
from vllm.v1.core.sched.scheduler import Scheduler  # noqa: E402
from vllm.v1.engine.core import EngineCore  # noqa: E402
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.request import Request  # noqa: E402

from arctic_platform.inference.vllm.mamba_completion_refresh import ensure_mamba_completion_refresh  # noqa: E402
from arctic_platform.inference.vllm.packed_kv_pages import PACKED_KV_PAGES_KEY  # noqa: E402
from arctic_platform.inference.vllm.packed_kv_pages import ensure_packed_kv_pages_patch  # noqa: E402
from arctic_platform.inference.vllm.window_prefix_hits import WINDOW_PREFIX_HITS_KEY  # noqa: E402
from arctic_platform.inference.vllm.window_prefix_hits import HashGrainSlidingWindowManager  # noqa: E402
from arctic_platform.inference.vllm.window_prefix_hits import HashGrainDFlashSlidingWindowManager  # noqa: E402
from arctic_platform.inference.vllm.window_prefix_hits import _cache_window_prefix  # noqa: E402
from arctic_platform.inference.vllm.window_prefix_hits import ensure_window_prefix_hits_patch  # noqa: E402

BLOCK = 640
MAX_MODEL_LEN = 262_144
BATCH_TOKENS = 8_192
NUM_SPEC = 7
CHUNK = 5_120
LAYOUT = _layout_from_name("BLHNC")
ATTENTION_LAYERS = range(3, 45, 4)
WINDOW = 2_048
MAMBA_PADDED_PAGE = BLOCK * 512 * 2
BF16, FP8 = torch.bfloat16, torch.float8_e4m3fn


@pytest.fixture(autouse=True, scope="module")
def patches():
    kv_cache_utils.init_none_hash(sha256)
    ensure_mamba_completion_refresh()
    ensure_packed_kv_pages_patch()
    ensure_window_prefix_hits_patch()


class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Spec:
    method = "dflash"
    num_speculative_tokens = NUM_SPEC
    draft_model_config = None
    disable_eagle_block_drop = False
    disable_lookahead_block_hashes = False
    use_dspark = SpeculativeConfig.use_dspark
    use_multi_module_mtp = SpeculativeConfig.use_multi_module_mtp

    def __init__(self):
        prefill = NUM_SPEC if self.method == "mtp" else 1
        self.speculator_config = _Ns(num_lookahead_tokens=NUM_SPEC + 1, num_prefill_lookahead_tokens=prefill,
                                     num_hash_lookahead_tokens=prefill if self.method == "mtp" else 0)


class _Config:
    """The VllmConfig fields the KV planner reads; derived properties are VllmConfig's own."""

    max_concurrent_batches = VllmConfig.max_concurrent_batches
    max_in_flight_tokens = VllmConfig.max_in_flight_tokens
    num_speculative_tokens = VllmConfig.num_speculative_tokens
    num_lookahead_tokens = VllmConfig.num_lookahead_tokens
    num_prefill_lookahead_tokens = VllmConfig.num_prefill_lookahead_tokens
    num_reprefillable_tokens = VllmConfig.num_reprefillable_tokens
    _resolve_num_hash_lookahead_tokens = VllmConfig._resolve_num_hash_lookahead_tokens
    use_v2_model_runner = True
    diffusion_config = None
    kv_transfer_config = None

    def __init__(self, dcp, draft, key, packed=True):
        self.additional_config = {PACKED_KV_PAGES_KEY: packed}
        if key is not None:
            self.additional_config[WINDOW_PREFIX_HITS_KEY] = key
        self.model_config = _Ns(
            max_model_len=MAX_MODEL_LEN, original_max_model_len=MAX_MODEL_LEN, supports_kv_cache_grouping=False
        )
        self.parallel_config = _Ns(tensor_parallel_size=dcp, decode_context_parallel_size=dcp, pipeline_parallel_size=1)
        self.cache_config = _Ns(
            block_size=BLOCK,
            enable_extensible_kv_cache=False,
            mamba_cache_mode="align",
            enable_prefix_caching=True,
            prefix_match_unit=None,
            prefix_cache_retention_interval=BLOCK * dcp,
            num_gpu_blocks_override=None,
            get_resolved_kv_cache_layout=lambda: LAYOUT,
        )
        self.scheduler_config = _Ns(
            policy="fcfs",
            max_num_batched_tokens=BATCH_TOKENS,
            async_scheduling=True,
            async_scheduling_depth=2,
            disable_hybrid_kv_cache_manager=False,
        )
        self.attention_config = _Ns(hisparse_config=None)
        self.device_config = _Ns(device_type="cuda")
        self.speculative_config = _Spec() if draft is not None else None
        self.num_hash_lookahead_tokens = self._resolve_num_hash_lookahead_tokens()


def layer_specs(dcp, draft, window=WINDOW):
    """Per-layer specs as the workers report them; ``draft`` is the draft KV dtype or None."""
    num_spec = 0 if draft is None else NUM_SPEC
    specs = {}
    for i in range(45):
        name = f"model.layers.{i}"
        if i in ATTENTION_LAYERS:
            latent = MLAAttentionSpec(
                block_size=BLOCK,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=512,
                dtype=BF16,
                cache_dtype_str="auto",
                block_stride_alignment=1024,
            )
            index = MLAAttentionSpec(
                block_size=BLOCK,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=132,
                dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER,
                tokens_per_state=4,
                block_stride_alignment=4224,
            )
            ring = 4 * (1 << (cdiv(4 + num_spec, 4) - 1).bit_length())
            tail = AttentionSpec(
                block_size=ring, num_kv_heads=2, head_size=128, head_size_v=0, dtype=BF16, dcp_sharded=False
            )
            specs |= {f"{name}.attn": FullAttentionManager.layer_config(latent),
                      f"{name}.index": FullAttentionManager.layer_config(index),
                      f"{name}.tail": CircularBufferManager.layer_config(tail)}
        else:
            state = MambaSpec(
                shapes=((3 + num_spec, 3072), (8, 128, 128)),
                dtypes=(BF16, torch.float32),
                block_size=BLOCK,
                page_size_padded=MAMBA_PADDED_PAGE,
            )
            specs[f"{name}.mamba"] = MambaManager.layer_config(
                state, enable_prefix_caching=True, num_speculative_blocks=num_spec,
                num_prefill_checkpoint_blocks=1, prefill_checkpoint_alignment=16)
    if draft is not None:
        for j in range(5):
            spec = AttentionSpec(
                block_size=BLOCK,
                num_kv_heads=1,
                head_size=128,
                dtype=draft,
                dcp_sharded=dcp == 1,
            )
            specs[f"draft.layers.{j}.attn"] = replace(
                SlidingWindowManager.layer_config(spec, sliding_window=window), is_draft=True)
    return specs


def plan(dcp, draft, key, packed=True, num_blocks=2_080, window=WINDOW):
    cfg = _Config(dcp, draft, key, packed)
    specs = layer_specs(dcp, draft, window)
    groups = planning.get_global_kv_cache_groups(cfg, [dict(specs)])
    stride = planning._pool_bytes_per_block(cfg, groups)
    (config,) = planning.get_kv_cache_configs(cfg, [dict(specs)], [num_blocks * stride], groups)
    return cfg, config, stride


def window_groups(config):
    return [g for g in config.kv_cache_groups if issubclass(g.manager_cls, SlidingWindowManager)]


def charge(cfg, config):
    """Blocks per request at max_model_len, summed over groups, as the planner charges them."""
    return sum(
        g.max_allocated_blocks_per_request(cfg)
        for g in config.kv_cache_groups
    )


CASES = [(dcp, draft) for dcp in (1, 8) for draft in (None, BF16, FP8)]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dcp,draft", CASES)
@pytest.mark.parametrize("key", [None, False])
def test_without_the_key_the_plan_and_managers_are_native(dcp, draft, key, packed):
    cfg = _Config(dcp, draft, key, packed)
    specs = layer_specs(dcp, draft)
    groups = planning.get_kv_cache_groups(cfg, dict(specs))
    assert groups == planning.get_kv_cache_groups._orig(cfg, dict(specs))
    assert not any(g.manager_cls is HashGrainSlidingWindowManager for g in groups)
    engine = Engine(dcp, draft, key, packed)
    assert all(type(m) is not HashGrainSlidingWindowManager for m in engine.managers)
    assert [type(m) for m in engine.windows] == ([] if draft is None else [SlidingWindowManager])


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dcp,draft", CASES)
def test_window_blocks_fill_the_slab(dcp, draft, packed):
    off_cfg, off, off_stride = plan(dcp, draft, None, packed)
    on_cfg, on, on_stride = plan(dcp, draft, True, packed)
    # Only the window group changes: its block grows inside the same slab, scheduler and hash blocks stay.
    assert on_stride == off_stride and on.num_blocks == off.num_blocks
    others = [g for g in on.kv_cache_groups if g not in window_groups(on)]
    assert others == [g for g in off.kv_cache_groups if g not in window_groups(off)]
    sched_on, sched_off = (kv_cache_utils.generate_scheduler_kv_cache_config([c]) for c in (on, off))
    sizes = kv_cache_utils.resolve_kv_cache_block_sizes(sched_off, off_cfg)
    assert kv_cache_utils.resolve_kv_cache_block_sizes(sched_on, on_cfg) == sizes
    alignment = kv_cache_utils.resolve_cache_hit_alignment_tokens(sched_on, on_cfg, *sizes)
    assert alignment == sizes[1] == BLOCK
    if draft is None:
        assert on.kv_cache_groups == off.kv_cache_groups
        return
    (window,) = window_groups(on)
    (native,) = window_groups(off)
    factor = {(1, BF16): 1, (1, FP8): 1, (8, BF16): 4, (8, FP8): 8}[dcp, draft]
    assert window.layer_names == native.layer_names
    assert window.block_size == BLOCK * factor
    assert window.page_size_bytes == native.page_size_bytes * factor <= on_stride
    assert window.manager_cls is HashGrainSlidingWindowManager
    # Window plus in-flight tokens, plus the blocks held for a hit at completion, in the grown block.
    block = BLOCK * factor
    held = cdiv(WINDOW - 1, block) + 1
    window_charge = cdiv(WINDOW - 1 + 2 * BATCH_TOKENS, block) + 1 + held
    native_charge = cdiv(WINDOW - 1 + 2 * BATCH_TOKENS, BLOCK) + 1 + cdiv(WINDOW - 1, BLOCK) + 1
    assert charge(on_cfg, on) == charge(off_cfg, off) - native_charge + window_charge
    tokens, _ = kv_cache_utils.get_kv_cache_capacity(on_cfg, on)
    assert tokens == int(on.num_blocks / charge(on_cfg, on) * MAX_MODEL_LEN)


def test_attention_free_model_has_no_cache_groups():
    assert planning.get_kv_cache_groups(_Config(1, None, True), {}) == []


def test_dflash_window_keeps_its_allocation_policy_with_hash_grain_hits():
    cfg = _Config(8, BF16, True)
    specs = layer_specs(8, BF16)
    params = DFlashSlidingWindowManager.config(
        sliding_window=WINDOW, num_speculative_tokens=NUM_SPEC,
        max_in_flight_steps=2, num_lookahead_tokens=NUM_SPEC + 1,
    )
    specs = {
        name: replace(layer, manager_config=params) if layer.is_draft else layer
        for name, layer in specs.items()
    }
    groups = planning.get_kv_cache_groups(cfg, specs)
    window = next(group for group in groups if group.manager_cls is HashGrainDFlashSlidingWindowManager)
    assert window.manager_config.params == params.params
    assert window.block_size == BLOCK * 4
    assert window.manager_cls.max_admission_blocks(
        window.manager_config, window.block_size, BATCH_TOKENS, MAX_MODEL_LEN
    ) == (
        DFlashSlidingWindowManager.max_admission_blocks(
            window.manager_config, window.block_size, BATCH_TOKENS, MAX_MODEL_LEN
        )
    )


@pytest.mark.parametrize("value", ["true", 1, None, []])
def test_non_boolean_option_is_rejected_at_config_creation(value):
    with pytest.raises(ValueError, match="arctic_window_prefix_hits.*boolean"):
        VllmConfig(additional_config={WINDOW_PREFIX_HITS_KEY: value})


def test_prebuilt_config_is_revalidated_before_cache_initialization():
    config = _Ns(additional_config={WINDOW_PREFIX_HITS_KEY: "true"})
    with pytest.raises(ValueError, match="arctic_window_prefix_hits.*boolean"):
        EngineCore._initialize_kv_caches(object.__new__(EngineCore), config)


@pytest.mark.parametrize("constraint", ["none", "layer_outer", "head_interleaved", "pipeline", "fixed_kernel", "td"])
def test_window_growth_respects_the_worker_layout_and_kernel(constraint, monkeypatch):
    cfg = _Config(2, BF16, True)
    block_size = 64 if constraint == "fixed_kernel" else 16
    cfg.cache_config.block_size = block_size
    layout = {"layer_outer": "LBHNC", "head_interleaved": "BHLNC"}.get(constraint, "BLHNC")
    cfg.cache_config.get_resolved_kv_cache_layout = lambda: _layout_from_name(layout)
    cfg.parallel_config.pipeline_parallel_size = 2 if constraint == "pipeline" else 1
    monkeypatch.setattr(envs, "VLLM_TRITON_USE_TD", constraint == "td")
    page = dict(block_size=block_size, num_kv_heads=1, head_size=64, dtype=BF16)
    fixed = MultipleOf(64) if constraint == "fixed_kernel" else None
    specs = {f"target.{i}": FullAttentionManager.layer_config(AttentionSpec(**page)) for i in range(2)}
    specs.update(
        {
            f"draft.{i}": SlidingWindowManager.layer_config(
                AttentionSpec(**page, dcp_sharded=False, block_stride_alignment=fixed), sliding_window=128)
            for i in range(3)
        }
    )
    groups = planning.get_kv_cache_groups(cfg, specs)
    planning.validate_kv_cache_layout(cfg.cache_config.get_resolved_kv_cache_layout(), groups)
    windows = [g for g in groups if g.manager_cls is HashGrainSlidingWindowManager]
    if constraint == "pipeline":
        local = planning._project_kv_cache_groups_to_worker(groups, {"draft.1": specs["draft.1"]})
        assert planning._pool_bytes_per_block(cfg, local) == specs["draft.1"].spec.page_size_bytes
    # The single-layer window can grow into the second layer's unused space in a compact block-outer slab.
    assert sorted(g.block_size for g in windows) == [
        block_size,
        block_size * (2 if constraint == "none" else 1),
    ]


@pytest.mark.parametrize("prefix_match_unit,expected_size", [(None, 16), (16, 32)])
def test_window_growth_preserves_the_native_hash_grain(prefix_match_unit, expected_size):
    cfg = _Config(1, BF16, True)
    cfg.cache_config.prefix_match_unit = prefix_match_unit
    specs = {
        "target": FullAttentionManager.layer_config(AttentionSpec(block_size=32, num_kv_heads=4, head_size=64, dtype=BF16)),
        "draft": SlidingWindowManager.layer_config(AttentionSpec(block_size=16, num_kv_heads=1, head_size=64, dtype=BF16), sliding_window=128),
    }
    if prefix_match_unit is not None:
        # vLLM 0.35 only enables fine-grained hits with a Mamba group.
        with pytest.raises(ValueError, match="prefix_match_unit"):
            planning.get_kv_cache_groups(cfg, specs)
        return
    groups = planning.get_kv_cache_groups(cfg, specs)
    window = next(g for g in groups if g.layer_names == ["draft"])
    assert window.block_size == expected_size


@pytest.mark.parametrize("unsupported", ["kv_transfer", "priority"])
def test_refused_window_prefix_configurations(unsupported):
    cfg = _Config(8, BF16, True)
    cfg.speculative_config.method = "eagle"
    cfg.num_hash_lookahead_tokens = cfg._resolve_num_hash_lookahead_tokens()
    # Lookahead hashes prove the boundary token, so EAGLE drops nothing with them.
    assert len(planning.get_kv_cache_groups(cfg, layer_specs(8, BF16))) > 1
    if unsupported == "kv_transfer":
        cfg.kv_transfer_config = _Ns(kv_connector="NixlConnector")
    else:
        cfg.scheduler_config.policy = "priority"
    with pytest.raises(NotImplementedError, match=WINDOW_PREFIX_HITS_KEY):
        planning.get_kv_cache_groups(cfg, layer_specs(8, BF16))


class Engine:
    """The scheduler-side KV cache manager plus a store of what each attention slot holds."""

    def __init__(self, dcp, draft, key, packed=True, num_blocks=4_000, window=WINDOW, dense=False):
        cfg = _Config(dcp, draft, key, packed)
        if dense:
            # Every Mamba state stays cached, and full attention keys a finished request's computed tail (as a
            # decoded-tail prefix-hit patch does), so hits can land on any hash boundary of a finished request.
            cfg.cache_config.prefix_cache_retention_interval = None
        self.dense = dense
        specs = layer_specs(dcp, draft, window)
        groups = planning.get_global_kv_cache_groups(cfg, [dict(specs)])
        stride = planning._pool_bytes_per_block(cfg, groups)
        (config,) = planning.get_kv_cache_configs(cfg, [dict(specs)], [num_blocks * stride], groups)
        scheduler_config = kv_cache_utils.generate_scheduler_kv_cache_config([config])
        scheduler_block, hash_block = kv_cache_utils.resolve_kv_cache_block_sizes(scheduler_config, cfg)
        self.manager = KVCacheManager(
            scheduler_config,
            max_model_len=MAX_MODEL_LEN,
            scheduler_block_size=scheduler_block,
            hash_block_size=hash_block,
            max_in_flight_tokens=cfg.max_in_flight_tokens,
            enable_caching=True,
            num_hash_lookahead_tokens=cfg.num_hash_lookahead_tokens,
            dcp_world_size=dcp,
        )
        self.lookahead = cfg.num_lookahead_tokens
        self.hasher = kv_cache_utils.get_request_block_hasher(hash_block, sha256, cfg.num_hash_lookahead_tokens)
        self.managers = self.manager.coordinator.single_type_managers
        self.attention = [
            m for m in self.managers if isinstance(m, (FullAttentionManager, SlidingWindowManager))
        ]
        self.windows = [m for m in self.managers if isinstance(m, SlidingWindowManager)]
        self.kv = defaultdict(dict)  # block id -> {slot: fingerprint of the token prefix it holds}
        self.prefixes = {}
        self.peak = [0] * len(self.windows)
        self.requests = {}
        self.acceptance = itertools.cycle((7, 0, 3, 7, 1, 5, 2, 6, 4))

    def request(self, request_id, tokens):
        return Request(
            request_id=request_id,
            prompt_token_ids=list(tokens),
            sampling_params=SamplingParams(max_tokens=100_000),
            pooling_params=None,
            block_hasher=self.hasher,
        )

    def fingerprint(self, request, pos):
        prints = self.prefixes.setdefault(request.request_id, [])
        tokens = request.all_token_ids
        while len(prints) <= pos:
            prints.append(hash((prints[-1] if prints else 0, tokens[len(prints)])))
        return prints[pos]

    def _write(self, request, start, real, end, draft_rows):
        """KV for [start, real) is the prefix's own; rejected verify rows up to ``end`` and the draft
        model's query rows past it hold other values."""
        for manager in self.attention:
            table = manager.req_to_blocks[request.request_id]
            last = end + (draft_rows if isinstance(manager, SlidingWindowManager) else 0)
            for pos in range(start, min(last, len(table) * manager.block_size)):
                block = table[pos // manager.block_size]
                assert not block.is_null
                value = self.fingerprint(request, pos) if pos < real else ("draft", request.request_id, pos)
                self.kv[block.block_id][pos % manager.block_size] = value

    def _check(self, request, hit):
        """Every slot a hit serves holds the KV of the request's own prefix."""
        for manager in self.attention:
            lo = max(hit - manager.sliding_window_reach(manager.manager_config), 0) if isinstance(manager, SlidingWindowManager) else 0
            table = manager.req_to_blocks[request.request_id]
            for pos in range(lo, hit):
                block = table[pos // manager.block_size]
                assert not block.is_null, (manager.kv_cache_group_id, pos)
                assert self.kv[block.block_id].get(pos % manager.block_size) == self.fingerprint(request, pos), (
                    manager.kv_cache_group_id,
                    pos,
                )

    def step(self, request, num_tokens, hit=0, blocks=None, real=None):
        lookahead = self.lookahead if request.num_computed_tokens else 0
        assert self.manager.allocate_slots(request, num_tokens, hit, blocks, num_lookahead_tokens=lookahead)
        copies, retained = self.manager.take_kv_cache_block_copies()
        self.manager.new_step_starts()
        for i, window in enumerate(self.windows):
            live = {b.block_id for b in window.req_to_blocks[request.request_id] if not b.is_null}
            live |= {b.block_id for b in window._resume_window_holds[request.request_id].values()}
            live |= {c.src_block_id for c in copies if c.dst_block_id in live}
            self.peak[i] = max(self.peak[i], len(live))
        for copy in copies:
            self.kv[copy.dst_block_id] = dict(self.kv[copy.src_block_id])
        self.manager.block_pool.free_blocks(retained)
        if hit:
            self._check(request, hit)
        start = hit + request.num_computed_tokens
        end = start + num_tokens
        self._write(request, start, end if real is None else start + real, end, lookahead)
        request.num_computed_tokens = end

    def start(self, request_id, tokens, chunks=None):
        """Admit a request and prefill it (``chunks`` steps of it, if given); returns its prefix hit."""
        self.requests[request_id] = self.request(request_id, tokens)
        return self._prefill(self.requests[request_id], chunks)

    def _prefill(self, request, chunks=None):
        self.manager.new_step_starts()
        blocks, hit, _ = self.manager.get_computed_blocks(request)
        self.step(request, min(CHUNK, request.num_tokens - hit), hit, blocks)
        for _ in itertools.repeat(None) if chunks is None else range(chunks - 1):
            if request.num_computed_tokens == request.num_tokens:
                break
            self.step(request, min(CHUNK, request.num_tokens - request.num_computed_tokens))
        return hit

    def preempt(self, request_id):
        """Free a running request and admit it again, as the scheduler's preemption does."""
        request = self.requests[request_id]
        self.manager.free(request)
        request.num_computed_tokens = 0
        return self._prefill(request)

    def decode(self, request_id, tokens):
        """Each step computes the last sampled token; with a draft model it also verifies NUM_SPEC drafts,
        of which a cycling number (0 to 7) are accepted. The last sampled token stays uncomputed."""
        request = self.requests[request_id]
        tokens = list(tokens)
        while tokens:
            start = request.num_computed_tokens
            if start == request.num_tokens:
                request.append_output_token_ids(tokens.pop(0))
            elif not self.lookahead:
                self.step(request, 1)
                request.append_output_token_ids(tokens.pop(0))
            else:
                accepted = min(next(self.acceptance), len(tokens) - 1)
                self.step(request, 1 + NUM_SPEC, real=1)
                for _ in range(accepted + 1):
                    request.append_output_token_ids(tokens.pop(0))
                # The accepted drafts are the tokens just appended, so the KV verified for them is their own.
                self._write(request, start + 1, start + 1 + accepted, start + 1 + accepted, 0)
                request.num_computed_tokens = start + 1 + accepted
                self.manager.cache_blocks(request, request.num_computed_tokens)

    def finish(self, request_id):
        request = self.requests.pop(request_id)
        unit = self.manager.block_pool.hash_block_size
        boundary = min(request.num_computed_tokens, request.num_tokens - 1) // unit * unit
        for manager in self.attention if self.dense else ():
            if type(manager) is FullAttentionManager and boundary % manager.block_size:
                block = manager.req_to_blocks[request.request_id][boundary // manager.block_size]
                manager.block_pool.cache_partial_block(
                    request, block, boundary, manager.kv_cache_group_id, manager.block_size
                )
        self.manager.free(request)
        return list(request.all_token_ids)

    def caps(self):
        return [window.max_admission_blocks_per_request for window in self.windows]


def _tokens(seed, n):
    return [(seed * 7_919 + i * 104_729) % 150_000 + 1 for i in range(n)]


@pytest.mark.parametrize("multimodal", [False, True])
def test_partial_keys_preserve_events_and_evict_together(multimodal):
    hasher = kv_cache_utils.get_request_block_hasher(16, sha256, 2)
    features = [
        MultiModalFeatureSpec(data=None, modality="image", identifier=f"image{i}",
                              mm_position=PlaceholderRange(offset=start, length=length))
        for i, (start, length) in enumerate(((5, 12), (22, 17), (45, 16)))
    ] if multimodal else None
    request = Request("producer", _tokens(8, 80), sampling_params=SamplingParams(max_tokens=1),
                      pooling_params=None, block_hasher=hasher, mm_features=features,
                      cache_salt="test-salt", session_id="test-session")
    pools = [BlockPool(4, True, 16, enable_kv_cache_events=True, num_hash_lookahead_tokens=2) for _ in range(2)]
    blocks = [pool.get_new_blocks(1)[0] for pool in pools]
    for end in (16, 32, 48):
        pools[0].cache_partial_block(request, blocks[0], end, 1, 64)
        _cache_window_prefix(pools[1], request, blocks[1], end, 1)
    native_events = [event for event in pools[0].take_events() if isinstance(event, BlockStored)]
    events = pools[1].take_events()
    assert events == native_events
    assert blocks[1].block_hash_num_tokens == 48
    assert all(pools[1].get_cached_block(h, [1]) == [blocks[1]] for h in request.block_hashes[:3])
    pools[1].evict_blocks({blocks[1].block_id})
    assert all(pools[1].get_cached_block(h, [1]) is None for h in request.block_hashes[:3])
    assert len([event for event in pools[1].take_events() if isinstance(event, BlockRemoved)]) == 3


def test_partial_keys_are_inserted_once_per_boundary_and_restored_on_promotion(monkeypatch):
    original_init = _Config.__init__

    def fine_hashes(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.cache_config.prefix_match_unit = 16

    monkeypatch.setattr(_Config, "__init__", fine_hashes)
    engine = Engine(8, FP8, True, dense=True)
    (window,) = engine.windows
    assert window.block_size == 5_120
    pool = engine.manager.block_pool
    insert = pool._insert_block_hash
    inserts = []

    def count_insert(key, block, num_tokens):
        if kv_cache_utils.get_group_id(key) == window.kv_cache_group_id:
            inserts.append(num_tokens)
        return insert(key, block, num_tokens)

    monkeypatch.setattr(pool, "_insert_block_hash", count_insert)
    request = engine.request("producer", _tokens(9, 5_120))
    for _ in range(320):
        engine.step(request, 16)
    block = window.req_to_blocks[request.request_id][0]
    assert block.block_hash_num_tokens == 5_120
    assert len(inserts) <= 640
    assert all(pool.get_cached_block(h, [window.kv_cache_group_id]) == [block] for h in request.block_hashes)


@pytest.mark.parametrize("enabled", [False, True])
def test_scheduler_saves_a_prompt_checkpoint_inside_the_window_block(enabled):
    engine = Engine(8, BF16, enabled, dense=True)
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.kv_cache_manager = engine.manager
    scheduler.cache_config = _Ns(block_size=BLOCK)
    scheduler.block_size, scheduler.hash_block_size = BLOCK * 8, BLOCK
    scheduler.use_eagle_block_drop = False
    scheduler.mamba_partial_cache_hit = engine.manager.coordinator.enable_partial_hash_hits
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.mamba_prefill_checkpoint_alignment = 16
    scheduler.mamba_shared_prefix_checkpoint = False
    scheduler.num_hash_lookahead_tokens = 0
    scheduler.max_num_scheduled_tokens = 512
    scheduler.scheduler_config = _Ns(long_prefill_token_threshold=0)
    prompt = _tokens(40, 4481)
    request = engine.request("producer", prompt)
    engine.requests["producer"] = request
    while request.num_computed_tokens < len(prompt):
        size = scheduler._mamba_block_aligned_split(request, min(512, len(prompt) - request.num_computed_tokens))
        assert size > 0
        engine.step(request, size)
    engine.decode("producer", _tokens(41, 8))
    engine.finish("producer")
    assert engine.start("sibling", prompt[:4480] + _tokens(42, 16)) == 4480
    if enabled:
        assert 4480 % engine.windows[0].block_size != 0


def two_turns(engine):
    hits = [engine.start("t1", _tokens(1, 3 * 5_120 + 900))]
    engine.decode("t1", _tokens(2, 2_000))
    history = engine.finish("t1")
    hits.append(engine.start("t2", history + _tokens(3, 100)))
    engine.finish("t2")
    return hits


def siblings(engine):
    """Requests that share a running request's prompt and diverge inside the block its decode is filling."""
    prompt = _tokens(10, 3 * 5_120 + 900)
    hits = [engine.start("a", prompt)]
    engine.decode("a", _tokens(11, 300))
    hits.append(engine.start("b", prompt[:16_100] + _tokens(12, 700)))
    engine.decode("b", _tokens(13, 50))
    hits.append(engine.preempt("b"))
    engine.decode("b", _tokens(23, 30))
    # The producer fills the block holding the prompt's last hash boundary, then a sibling diverges in it.
    engine.decode("a", _tokens(14, 1_700))
    hits.append(engine.start("c", prompt[:16_100] + _tokens(15, 900)))
    engine.decode("c", _tokens(16, 40))
    for request_id in ("a", "b", "c"):
        engine.finish(request_id)
    # A request aborted after its first prefill chunk, then one sharing its prefix.
    hits.append(engine.start("f", prompt[:12_000] + _tokens(21, 9_000), chunks=1))
    engine.finish("f")
    hits.append(engine.start("d", prompt[:16_100] + _tokens(17, 300)))
    engine.finish("d")
    # A hit inside the first window.
    short = _tokens(19, 1_500)
    hits.append(engine.start("x", short))
    engine.finish("x")
    hits.append(engine.start("y", short[:1_400] + _tokens(18, 200)))
    engine.finish("y")
    return hits


def many_turns(engine):
    """Twelve turns, each appending a reply and a user message; every third turn a sibling diverges first."""
    history = _tokens(20, 3_000)
    hits = []
    for turn in range(12):
        if turn % 3 == 2:
            cut = len(history) - 1_300 + 17 * turn
            hits.append(engine.start(f"s{turn}", history[:cut] + _tokens(100 + turn, 400)))
            engine.decode(f"s{turn}", _tokens(200 + turn, 150))
            engine.finish(f"s{turn}")
        hits.append(engine.start(f"m{turn}", history + _tokens(300 + turn, 300 + 211 * turn)))
        engine.decode(f"m{turn}", _tokens(400 + turn, 300 + 397 * turn))
        history = engine.finish(f"m{turn}")
        if turn == 5:
            hits.append(engine.start("resend", history))
            engine.finish("resend")
    return hits


HISTORIES = [two_turns, siblings, many_turns]


@pytest.mark.parametrize("history", HISTORIES)
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize(
    "dcp,draft,window,dense",
    [
        (8, BF16, WINDOW, False),
        (8, FP8, WINDOW, False),
        (1, BF16, WINDOW, False),
        (8, BF16, 2_562, False),
        (8, BF16, WINDOW, True),
        (8, FP8, WINDOW, True),
    ],
)
def test_hits_equal_the_engine_without_the_drafter(history, dcp, draft, window, dense, packed):
    reference = history(Engine(dcp, None, None, packed, dense=dense))
    engine = Engine(dcp, draft, True, packed, window=window, dense=dense)
    assert history(engine) == reference
    assert all(isinstance(m, HashGrainSlidingWindowManager) for m in engine.windows)
    # A window group's resident blocks, held tail and copy source stay within what admission reserves.
    assert all(peak <= cap for peak, cap in zip(engine.peak, engine.caps(), strict=True))
    assert sum(reference) > 0


@pytest.mark.parametrize("history", HISTORIES)
@pytest.mark.parametrize("draft", [BF16, FP8])
def test_native_window_hits_are_what_the_engine_gives_today(history, draft):
    """Today's 640-token window block (key off) also matches the drafter-free engine on these histories."""
    assert history(Engine(8, draft, None)) == history(Engine(8, None, None))


def test_self_only_window_hit_uses_one_table_entry_per_block():
    engine = Engine(8, BF16, True, window=1)
    prompt = _tokens(52, 5_121)
    engine.start("a", prompt)
    engine.finish("a")
    probe = engine.request("b", prompt)
    blocks, hit, _ = engine.manager.get_computed_blocks(probe)
    (window,) = engine.windows
    assert hit == 5_120
    assert len(blocks.blocks[window.kv_cache_group_id]) == hit // window.block_size
    assert engine.start("b", prompt) == hit


@pytest.mark.parametrize("draft", [BF16, FP8])
def test_a_sibling_in_the_producers_step_waits_for_the_same_hit(draft):
    """Both engines defer the producer's newly published Mamba checkpoint."""
    outcomes = []
    for engine in (Engine(8, None, None), Engine(8, draft, True)):
        prompt = _tokens(56, 12_300)
        engine.requests["producer"] = producer = engine.request("producer", prompt)
        engine.manager.new_step_starts()
        engine.step(producer, CHUNK)
        engine.step(producer, CHUNK)
        assert engine.manager.allocate_slots(producer, len(prompt) - 2 * CHUNK, num_lookahead_tokens=engine.lookahead)
        sibling = engine.request("sibling", prompt[:12_200] + _tokens(57, 400))
        blocks, hit, _ = engine.manager.get_computed_blocks(sibling)
        admitted = engine.manager.allocate_slots(sibling, sibling.num_tokens - hit, hit, blocks) is not None
        engine.manager.take_kv_cache_block_copies()
        engine.manager.new_step_starts()
        outcomes.append((hit, admitted, engine.manager.get_computed_blocks(sibling)[1]))
    assert outcomes[0] == outcomes[1] == (12_160, False, 12_160)


def test_a_copy_never_reads_rows_its_own_step_writes():
    """A hit inside a window block whose rows the producer writes in this step waits for the next step."""
    engine = Engine(8, BF16, True)
    prompt = _tokens(54, 1_500)
    producer = engine.request("producer", prompt)
    assert engine.manager.allocate_slots(producer, len(prompt))
    (window,) = engine.windows
    blocks, hit, _ = engine.manager.get_computed_blocks(engine.request("resume", prompt))
    assert hit == 1_280
    args = ("resume", hit + 1, blocks.blocks[window.kv_cache_group_id], hit, hit, hit + 1)
    assert window.get_num_blocks_to_allocate(*args) > engine.manager.block_pool.num_gpu_blocks
    engine.manager.new_step_starts()
    assert window.get_num_blocks_to_allocate(*args) <= engine.manager.block_pool.get_num_free_blocks()
    producer.num_computed_tokens = len(prompt)
    producer.append_output_token_ids(_tokens(55, 500))
    assert engine.manager.allocate_slots(producer, 500)
    # Rows written by earlier steps stay available while the producer keeps filling the block.
    assert window.get_num_blocks_to_allocate(*args) <= engine.manager.block_pool.get_num_free_blocks()


def test_window_hit_requires_lookahead_and_the_extra_retained_rows(monkeypatch):
    monkeypatch.setattr(_Spec, "method", "mtp")
    monkeypatch.setattr(_Spec, "draft_model_config", _Ns(hf_config=_Ns(num_nextn_predict_layers=NUM_SPEC)))
    engine = Engine(8, BF16, True, window=2_561)
    prompt = _tokens(63, 5_300)
    engine.start("producer", prompt)
    engine.finish("producer")
    (window,) = engine.windows
    assert window.manager_config.params.extra_retained_tokens == NUM_SPEC - 1

    def lookup(tokens):
        probe = engine.request("probe", tokens)
        groups, hits = engine.manager.coordinator.find_longest_cache_hit_per_group(probe.block_hashes, 5_120)
        return groups[window.kv_cache_group_id], hits[window.kv_cache_group_id]

    blocks, hit = lookup(prompt)
    assert hit == 5_120
    # The last token of the lookahead contributes to the boundary hash.
    assert lookup(prompt[: hit + NUM_SPEC - 1] + _tokens(64, 100))[1] < hit
    # The attention window needs only block 1. Its six extra retained rows reach into block 0.
    assert not blocks[0].is_null
    engine.manager.block_pool.evict_blocks({blocks[0].block_id})
    assert lookup(prompt)[1] < hit


def test_a_missing_window_block_fails_the_hit():
    engine = Engine(8, BF16, True)
    prompt = _tokens(30, 16_260)
    engine.start("a", prompt)
    engine.finish("a")
    (window,) = engine.windows
    # Evict the full block below the prompt's last hash boundary (16,000): the window [13,953, 16,000) needs it.
    probe = engine.request("probe", prompt[:16_100])
    blocks, hit, _ = engine.manager.get_computed_blocks(probe)
    assert hit == 16_000
    inner = blocks.blocks[window.kv_cache_group_id][(hit - 1) // window.block_size - 1]
    engine.manager.block_pool.evict_blocks({inner.block_id})
    _, hit, _ = engine.manager.get_computed_blocks(probe)
    assert hit < 16_000 - WINDOW
    assert engine.start("b", prompt[:16_100]) == hit


def test_the_completion_hold_keeps_the_window_of_a_prefix_inside_a_block():
    """Under eviction, the hold keeps both blocks a window ending inside a block needs until completion."""
    engine = Engine(8, BF16, True)
    prompt = _tokens(50, 16_260)  # last hash boundary 16,000 sits inside block [15,360, 17,920)
    engine.start("a", prompt)
    engine.decode("a", _tokens(51, 4_500))  # both window blocks of 16,000 have left the decode window
    pool = engine.manager.block_pool
    pool.evict_blocks({b.block_id for b in pool.blocks if b.ref_cnt == 0 and b.block_hash is not None})
    engine.finish("a")
    (window,) = engine.windows
    probe = engine.request("probe", prompt[:16_100])
    _, hits = engine.manager.coordinator.find_longest_cache_hit_per_group(probe.block_hashes, 16_099)
    assert hits[window.kv_cache_group_id] == 16_000


def test_a_weight_sync_clears_window_hits():
    engine = Engine(8, BF16, True)
    prompt = _tokens(40, 12_000)
    engine.start("a", prompt)
    engine.finish("a")
    assert engine.manager.reset_prefix_cache()
    assert engine.start("b", prompt) == 0


@pytest.mark.parametrize("causal,split_k", [(True, False), (True, True), (False, False)])
@pytest.mark.parametrize("fp8", [False, True])
def test_window_attention_output_does_not_depend_on_the_block_size(causal, split_k, fp8):
    """The window kernel reads the same positions at any block size: a grown block changes only addresses."""
    if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("needs a GPU or TRITON_INTERPRET=1")
    from vllm.v1.attention.ops.triton_unified_attention import unified_attention
    from vllm.v1.kv_cache_interface import KVQuantMode

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # The interpreter computes bfloat16 dots wrongly; the block-size claim is about the program, so fp32 there.
    dtype = BF16 if device == "cuda" else torch.float32
    storage_dtype = FP8 if fp8 else dtype
    descale = torch.ones(1, 1, device=device) if fp8 else None
    generator = torch.Generator().manual_seed(0)
    context, queries, heads, head_size = 6_000, NUM_SPEC + 1, 4, 128
    seq_len = context + queries
    keys, values = (torch.randn(seq_len, 1, head_size, generator=generator).to(storage_dtype) for _ in range(2))
    q = torch.randn(queries, heads, head_size, generator=generator).to(dtype).to(device)
    outputs = []
    for block in (BLOCK, (8 if fp8 else 4) * BLOCK):
        num_blocks = cdiv(seq_len, block)
        # Physical blocks in reverse order; unwritten slots and the null block 0 hold NaN.
        k = torch.full((num_blocks + 1, block, 1, head_size), float("nan"), dtype=storage_dtype)
        v = k.clone()
        table = torch.arange(num_blocks, 0, -1, dtype=torch.int32)
        for i in range(num_blocks):
            span = slice(i * block, min((i + 1) * block, seq_len))
            k[table[i], : span.stop - span.start] = keys[span]
            v[table[i], : span.stop - span.start] = values[span]
        # As the worker does, entries wholly below the window of the first query point at the null block.
        table[: max(context - (WINDOW - 1), 0) // block] = 0
        out = torch.full_like(q, float("nan"))
        segments = 16
        unified_attention(
            q=q,
            k=k.to(device),
            v=v.to(device),
            out=out,
            cu_seqlens_q=torch.tensor([0, queries], dtype=torch.int32, device=device),
            max_seqlen_q=queries,
            seqused_k=torch.tensor([seq_len], dtype=torch.int32, device=device),
            max_seqlen_k=seq_len,
            softmax_scale=head_size**-0.5,
            causal=causal,
            window_size=(WINDOW - 1, 0),
            block_table=table[None].to(device),
            softcap=0,
            q_descale=None,
            k_descale=descale,
            v_descale=descale,
            kv_quant_mode=KVQuantMode.FP8_PER_TENSOR if fp8 else KVQuantMode.NONE,
            seq_threshold_3D=queries if split_k else None,
            num_par_softmax_segments=segments,
            softmax_segm_output=torch.empty(queries, heads, segments, head_size, device=device),
            softmax_segm_max=torch.empty(queries, heads, segments, device=device),
            softmax_segm_expsum=torch.empty(queries, heads, segments, device=device),
        )
        outputs.append(out.cpu())
    assert torch.isfinite(outputs[0]).all()
    assert torch.equal(outputs[0], outputs[1])
    # And it is the window attention: within rounding of a float64 softmax over each query's window.
    for i, pos in enumerate(range(context, seq_len)):
        lo, hi = max(pos - (WINDOW - 1), 0), pos + 1 if causal else seq_len
        scores = q[i].cpu().double() @ keys[lo:hi, 0].double().T * head_size**-0.5
        expected = torch.softmax(scores, -1) @ values[lo:hi, 0].double()
        torch.testing.assert_close(outputs[0][i].double(), expected, rtol=0, atol=2e-2 if dtype == BF16 else 1e-5)


@pytest.mark.parametrize("draft", [None, BF16, FP8])
def test_a_later_chunk_keeps_an_earlier_interior_checkpoint(draft):
    engine = Engine(8, draft, True, dense=True)
    prompt = _tokens(60, 12_000)
    producer = engine.request("producer", prompt)
    engine.step(producer, 1_920)
    engine.step(producer, 6_400)
    # Full attention matches 5,120 tokens, but the last Mamba checkpoint before that is 1,920.
    sibling = engine.request("sibling", prompt[:5_200] + _tokens(61, 100))
    blocks, hit, _ = engine.manager.get_computed_blocks(sibling)
    assert hit == 1_920
    if engine.windows:
        # This sibling diverges inside the first window block, so a longer block hash cannot prove its hit.
        diverges = engine.request("diverges", prompt[:1_920] + _tokens(62, 4_000))
        _, hits = engine.manager.coordinator.find_longest_cache_hit_per_group(
            diverges.block_hashes, diverges.num_tokens - 1
        )
        assert hits[engine.windows[0].kv_cache_group_id] == 1_920
    engine.step(sibling, 1, hit, blocks)
