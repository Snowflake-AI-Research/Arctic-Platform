"""Packed hybrid KV pages: the planner charges what each cache group stores.

CPU only: vLLM's own planner, allocator and KV cache manager on a synthetic
hybrid layout (sparse MLA with a compressed indexer and tail ring, Mamba-style
linear attention, and a sliding-window draft model) packed block-outermost.
"""

from dataclasses import replace

import pytest
import torch

pytest.importorskip("vllm")

from vllm.config import DeviceConfig, VllmConfig  # noqa: E402
from vllm.config.cache import _layout_from_name  # noqa: E402
from vllm.model_executor.layers.mamba.abstract import MambaBase  # noqa: E402
from vllm.sampling_params import SamplingParams  # noqa: E402
from vllm.utils.hashing import sha256  # noqa: E402
from vllm.utils.math_utils import cdiv, round_up  # noqa: E402
from vllm.v1.core import kv_cache_planning as planning  # noqa: E402
from vllm.v1.core import kv_cache_utils  # noqa: E402
from vllm.v1.core.kv_cache_manager import KVCacheManager  # noqa: E402
from vllm.v1.engine.core import EngineCore  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import (  # noqa: E402
    CircularBufferManager,
    FullAttentionManager,
    MambaManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (  # noqa: E402
    AttentionSpec,
    MambaSpec,
    MLAAttentionSpec,
    SparseCacheRole,
)
from vllm.v1.request import Request  # noqa: E402
from vllm.v1.worker.utils import allocate_kv_cache  # noqa: E402

from arctic_platform.inference.vllm.mamba_completion_refresh import ensure_mamba_completion_refresh  # noqa: E402
from arctic_platform.inference.vllm.packed_kv_pages import (  # noqa: E402
    PACKED_KV_PAGES_KEY,
    ensure_packed_kv_pages_patch,
)

BLOCK = 640
MAX_MODEL_LEN = 262_144
BATCH_TOKENS = 8_192
NUM_SPEC = 7
LAYOUT = _layout_from_name("BLHNC")
ATTENTION_LAYERS = range(3, 45, 4)
WINDOW = 2_048
# Mamba states padded to the attention page, as the platform's hybrid alignment does.
MAMBA_PADDED_PAGE = BLOCK * 512 * 2


@pytest.fixture(autouse=True, scope="module")
def patches():
    kv_cache_utils.init_none_hash(sha256)
    ensure_mamba_completion_refresh()
    ensure_packed_kv_pages_patch()


class _Ns:
    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Spec:
    # vLLM 0.35 reads the drafter's lookahead margins from its speculator config.
    speculator_config = _Ns(
        num_lookahead_tokens=NUM_SPEC + 1,
        num_prefill_lookahead_tokens=1,
        num_hash_lookahead_tokens=0,  # DFlash draft KV does not depend on lookahead tokens
        num_scheduled_spec_tokens=NUM_SPEC,
    )
    method = "dflash"
    num_speculative_tokens = NUM_SPEC
    draft_model_config = None

    def uses_dynamic_speculative_decoding(self):
        return False


class _Config:
    """The VllmConfig fields the KV planner reads; derived properties are VllmConfig's own."""

    max_concurrent_batches = VllmConfig.max_concurrent_batches
    max_in_flight_tokens = VllmConfig.max_in_flight_tokens
    num_speculative_tokens = VllmConfig.num_speculative_tokens
    num_lookahead_tokens = VllmConfig.num_lookahead_tokens
    num_prefill_lookahead_tokens = VllmConfig.num_prefill_lookahead_tokens
    _resolve_num_hash_lookahead_tokens = VllmConfig._resolve_num_hash_lookahead_tokens
    num_reprefillable_tokens = VllmConfig.num_reprefillable_tokens
    num_scheduled_spec_tokens = VllmConfig.num_scheduled_spec_tokens
    use_v2_model_runner = True
    diffusion_config = None
    kv_transfer_config = None

    def __init__(self, dcp, draft, packed):
        self.additional_config = {} if packed is None else {PACKED_KV_PAGES_KEY: packed}
        self.model_config = _Ns(
            max_model_len=MAX_MODEL_LEN, original_max_model_len=MAX_MODEL_LEN, supports_kv_cache_grouping=False
        )
        self.parallel_config = _Ns(
            tensor_parallel_size=dcp, decode_context_parallel_size=dcp, pipeline_parallel_size=1
        )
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
            max_num_batched_tokens=BATCH_TOKENS, async_scheduling=True, async_scheduling_depth=2,
            disable_hybrid_kv_cache_manager=False,
        )
        self.attention_config = _Ns(hisparse_config=None)
        self.device_config = _Ns(device_type="cuda")
        self.speculative_config = _Spec() if draft is not None else None
        self.num_hash_lookahead_tokens = self._resolve_num_hash_lookahead_tokens()


def layer_specs(dcp, draft):
    """Per-layer KV cache configs as the workers report them; ``draft`` is the draft KV dtype or None."""
    num_spec = 0 if draft is None else NUM_SPEC
    specs = {}
    for i in range(45):
        name = f"model.layers.{i}"
        if i in ATTENTION_LAYERS:
            latent = MLAAttentionSpec(
                block_size=BLOCK, num_kv_heads=1, max_tp_shards=1, head_size=512, dtype=torch.bfloat16,
                cache_dtype_str="auto", block_stride_alignment=1024,
            )
            index = MLAAttentionSpec(
                block_size=BLOCK, num_kv_heads=1, max_tp_shards=1, head_size=132, dtype=torch.uint8,
                cache_role=SparseCacheRole.INDEXER, tokens_per_state=4, block_stride_alignment=4224,
            )
            ring = 4 * (1 << (cdiv(4 + num_spec, 4) - 1).bit_length())
            # vLLM 0.35: a tail ring is an attention page allocated by the circular-buffer manager.
            tail = AttentionSpec(
                block_size=ring, num_kv_heads=2, head_size=128, head_size_v=0, dtype=torch.bfloat16, dcp_sharded=False
            )
            specs |= {
                f"{name}.attn": FullAttentionManager.layer_config(latent),
                f"{name}.index": FullAttentionManager.layer_config(index),
                f"{name}.tail": CircularBufferManager.layer_config(tail),
            }
        else:
            state = MambaSpec(
                shapes=((3 + num_spec, 3073), (8, 128, 128)), dtypes=(torch.bfloat16, torch.float32),
                state_alignment=16, block_stride_alignment=16, block_size=BLOCK, page_size_padded=MAMBA_PADDED_PAGE,
            )
            specs[f"{name}.mamba"] = MambaManager.layer_config(
                state, enable_prefix_caching=True, num_speculative_blocks=num_spec, num_prefill_checkpoint_blocks=1,
                prefill_checkpoint_alignment=16,
            )
    if draft is not None:
        for j in range(5):
            window = AttentionSpec(
                block_size=BLOCK, num_kv_heads=1, head_size=128, dtype=draft, dcp_sharded=dcp == 1,
            )
            specs[f"draft.layers.{j}.attn"] = replace(
                SlidingWindowManager.layer_config(window, sliding_window=WINDOW), is_draft=True
            )
    return specs


def _with_spec(config, **changes):
    return replace(config, spec=replace(config.spec, **changes))


def plan(dcp, draft, packed):
    cfg = _Config(dcp, draft, packed)
    specs = layer_specs(dcp, draft)
    groups = planning.get_global_kv_cache_groups(cfg, [dict(specs)])
    stride = planning._pool_bytes_per_block(cfg, groups)
    (config,) = planning.get_kv_cache_configs(cfg, [dict(specs)], [2_000 * stride], groups)
    return cfg, config, stride


def charge(cfg, config):
    """Blocks per request at max_model_len, per group, as the planner charges them."""
    return [g.max_allocated_blocks_per_request(cfg) for g in config.kv_cache_groups]


def group_kinds(config):
    return [g.manager_cls.__name__ for g in config.kv_cache_groups]


def non_mamba(config):
    return [
        (g.layer_names, g.kv_cache_specs, g.manager_config)
        for g, kind in zip(config.kv_cache_groups, group_kinds(config))
        if kind != "MambaManager"
    ]


CASES = [(dcp, draft) for dcp in (1, 8) for draft in (None, torch.bfloat16, torch.float8_e4m3fn)]


@pytest.mark.parametrize("dcp,draft", CASES)
@pytest.mark.parametrize("setting", [None, False])
def test_disabled_matches_the_native_planner(dcp, draft, setting, monkeypatch):
    _, patched, stride = plan(dcp, draft, packed=setting)
    original = planning._get_packed_kv_cache_groups
    monkeypatch.setattr(planning, "_get_packed_kv_cache_groups", original._orig)
    _, vanilla, vanilla_stride = plan(dcp, draft, packed=setting)
    assert stride == vanilla_stride
    assert patched == vanilla


@pytest.mark.parametrize("layout", ["BLHNC", "LBHNC"])
def test_uniform_pages_keep_native_groups(layout):
    specs = {k: v for k, v in layer_specs(1, None).items() if k.endswith((".attn", ".mamba"))}
    cfg = _Config(1, None, packed=True)
    cfg.cache_config.get_resolved_kv_cache_layout = lambda: _layout_from_name(layout)
    enabled = planning.get_global_kv_cache_groups(cfg, [specs])
    cfg.additional_config.clear()
    assert enabled == planning.get_global_kv_cache_groups(cfg, [specs])


@pytest.mark.parametrize("value", ["true", 1, None, []])
def test_non_boolean_option_is_rejected_at_config_creation(value):
    with pytest.raises(ValueError, match="arctic_packed_kv_pages.*boolean"):
        VllmConfig(device_config=DeviceConfig(device="cpu"), additional_config={PACKED_KV_PAGES_KEY: value})


@pytest.mark.parametrize("value", [True, False])
def test_boolean_option_is_accepted_at_config_creation(value):
    config = VllmConfig(device_config=DeviceConfig(device="cpu"), additional_config={PACKED_KV_PAGES_KEY: value})
    assert config.additional_config[PACKED_KV_PAGES_KEY] is value


def test_prebuilt_config_is_revalidated_before_cache_initialization():
    config = _Ns(additional_config={PACKED_KV_PAGES_KEY: "true"})
    with pytest.raises(ValueError, match="arctic_packed_kv_pages.*boolean"):
        EngineCore._initialize_kv_caches(object.__new__(EngineCore), config)


def test_kv_transfer_keeps_native_groups():
    cfg = _Config(1, None, packed=True)
    cfg.kv_transfer_config = _Ns(kv_connector="NixlConnector")
    specs = layer_specs(1, None)
    enabled = planning.get_global_kv_cache_groups(cfg, [specs])
    cfg.additional_config.clear()
    assert enabled == planning.get_global_kv_cache_groups(cfg, [specs])


def test_mixed_state_sizes_keep_the_sliding_window_group():
    cfg = _Config(1, torch.bfloat16, packed=True)
    layers = layer_specs(1, torch.bfloat16)
    specs = {f"{role}{i}": layers[f"model.layers.3.{role}"] for i in range(2) for role in ("attn", "index")}
    specs.update({f"sw{i}": layers["draft.layers.0.attn"] for i in range(3)})
    for i, width in enumerate((4096, 4096, 8192, 8192, 8192, 8192)):
        specs[f"state{i}"] = _with_spec(layers["model.layers.0.mamba"], shapes=((width,),), dtypes=(torch.float32,))
    groups = planning.get_global_kv_cache_groups(cfg, [specs])
    assert [g.layer_names for g in groups if "sw0" in g.layer_names] == [["sw0", "sw1", "sw2"]]
    cfg.additional_config.clear()
    assert groups == planning.get_global_kv_cache_groups(cfg, [specs])


def test_regrouping_other_layers_falls_back_to_native():
    cfg = _Config(1, None, packed=False)
    layers = layer_specs(1, torch.bfloat16)
    specs = {"attn": layers["model.layers.3.attn"]}
    specs.update({f"sw{i}": layers["draft.layers.0.attn"] for i in range(9)})
    specs.update({
        f"state{i}": _with_spec(layers["model.layers.0.mamba"], page_size_padded=1_310_720)
        for i in range(12)
    })
    native = planning.get_global_kv_cache_groups(cfg, [specs])
    native_stride = planning._pool_bytes_per_block(cfg, native)
    cfg.additional_config[PACKED_KV_PAGES_KEY] = True
    enabled = planning.get_global_kv_cache_groups(cfg, [specs])
    assert enabled == native
    assert planning._pool_bytes_per_block(cfg, enabled) == native_stride
    assert sum(g.manager_cls is SlidingWindowManager for g in native) == 3


def test_changed_slab_width_falls_back_to_native():
    cfg = _Config(1, None, packed=False)
    layers = layer_specs(1, torch.bfloat16)
    specs = {
        "attn": layers["model.layers.3.attn"],
        "state": _with_spec(layers["model.layers.0.mamba"], page_size_padded=1_310_720),
    }
    native = planning.get_global_kv_cache_groups(cfg, [specs])
    native_stride = planning._pool_bytes_per_block(cfg, native)
    cfg.additional_config[PACKED_KV_PAGES_KEY] = True
    enabled = planning.get_global_kv_cache_groups(cfg, [specs])
    assert enabled == native
    assert planning._pool_bytes_per_block(cfg, enabled) == native_stride == 1_310_720


@pytest.mark.parametrize("dcp,draft", CASES)
def test_mamba_groups_charge_their_state_bytes(dcp, draft):
    cfg, before, stride = plan(dcp, draft, packed=False)
    _, after, packed_stride = plan(dcp, draft, packed=True)
    # Unpadded, 12 or 13 states share the slab the attention group sets: 3 Mamba groups, not 4.
    assert group_kinds(before).count("MambaManager") == 4
    assert group_kinds(after).count("MambaManager") == 3
    for group in after.kv_cache_groups:
        for spec in group.kv_cache_specs.values():
            if isinstance(spec, MambaSpec):
                assert spec.page_size_bytes == spec.real_page_size_bytes
    # The slab, every other group, the block sizes and the prefix-cache alignment do not move.
    assert packed_stride == stride
    assert non_mamba(after) == non_mamba(before)
    sizes = kv_cache_utils.resolve_kv_cache_block_sizes(before, cfg)
    assert kv_cache_utils.resolve_kv_cache_block_sizes(after, cfg) == sizes
    scheduler = kv_cache_utils.generate_scheduler_kv_cache_config
    assert kv_cache_utils.resolve_cache_hit_alignment_tokens(
        scheduler([after]), cfg, *sizes
    ) == kv_cache_utils.resolve_cache_hit_alignment_tokens(scheduler([before]), cfg, *sizes)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dcp,draft", CASES)
def test_capacity_is_the_per_group_charge(dcp, draft, packed):
    cfg, config, stride = plan(dcp, draft, packed)
    num_spec = 0 if draft is None else NUM_SPEC
    mamba_groups = 3 if packed else 4
    attention = cdiv(cdiv(MAX_MODEL_LEN, dcp), BLOCK)
    expected = [2 + num_spec + 1] * mamba_groups + [attention, 1]
    if draft is not None:
        # Window plus in-flight tokens, plus the blocks held for a prefix hit at completion.
        held = cdiv(WINDOW - 1, BLOCK) + 1
        expected.append(cdiv(WINDOW - 1 + 2 * BATCH_TOKENS, BLOCK) + 1 + held)
    assert charge(cfg, config) == expected
    tokens, _ = kv_cache_utils.get_kv_cache_capacity(cfg, config)
    assert tokens == int(config.num_blocks / sum(expected) * MAX_MODEL_LEN)


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("dcp,draft", CASES)
def test_allocation_matches_the_charge(dcp, draft, packed):
    """Every layer's pages sit inside its block's slab, a group's layers never overlap,
    and with the key a Mamba page is exactly its state bytes."""
    cfg, planned, stride = plan(dcp, draft, packed)
    # The same placement the workers make, at 3 blocks so it fits in host memory.
    config = planning.get_kv_cache_config_from_groups(cfg, planned.kv_cache_groups, 3)
    caches = allocate_kv_cache(config, torch.device("cpu"), LAYOUT)
    base = min(t.untyped_storage().data_ptr() for t in caches.values())
    assert {t.untyped_storage().nbytes() for t in caches.values()} == {config.num_blocks * stride}
    for group in config.kv_cache_groups:
        spans = []
        for name in group.layer_names:
            spec = group.kv_cache_specs[name]
            view = caches[name]
            assert view.stride(0) * view.element_size() == stride
            start = view[0].data_ptr() - base
            used = view[0].numel() * view.element_size()
            assert 0 <= start and start + used <= stride
            assert used == spec.real_page_size_bytes
            assert used <= spec.page_size_bytes
            if packed and isinstance(spec, MambaSpec):
                assert used == spec.page_size_bytes
                layer = _Ns(
                    get_state_shape=lambda: spec.shapes,
                    get_state_dtype=lambda: spec.dtypes,
                    state_alignment=spec.state_alignment,
                )
                MambaBase.bind_kv_cache(layer, view)
                offset = 0
                for state, shape, dtype in zip(layer.kv_cache, spec.shapes, spec.dtypes, strict=True):
                    assert state.shape == (config.num_blocks, *shape) and state.dtype == dtype
                    assert state[1].data_ptr() == view[0].data_ptr() + stride + offset
                    offset += round_up(state[1].numel() * state.element_size(), spec.state_alignment)
                assert offset == used
            spans.append((start, start + spec.page_size_bytes))
        spans.sort()
        assert all(end <= nxt for (_, end), (nxt, _) in zip(spans, spans[1:]))
        assert spans[-1][1] - spans[0][0] <= group.page_size_bytes


def _request(request_id, tokens, block_hasher):
    params = SamplingParams(max_tokens=2_000)
    return Request(
        request_id=request_id,
        prompt_token_ids=tokens,
        sampling_params=params,
        pooling_params=None,
        block_hasher=block_hasher,
    )


def _two_turns(dcp, draft, packed):
    """Turn 1 prefills in chunks and decodes; turn 2 extends it. Returns turn 2's hit and each window group's
    peak resident blocks in turn 1 against its admission cap."""
    cfg, config, _ = plan(dcp, draft, packed)
    scheduler_config = kv_cache_utils.generate_scheduler_kv_cache_config([config])
    scheduler_block, hash_block = kv_cache_utils.resolve_kv_cache_block_sizes(scheduler_config, cfg)
    manager = KVCacheManager(
        scheduler_config,
        max_model_len=MAX_MODEL_LEN,
        scheduler_block_size=scheduler_block,
        hash_block_size=hash_block,
        max_in_flight_tokens=cfg.max_in_flight_tokens,
        enable_caching=True,
        num_hash_lookahead_tokens=cfg.num_hash_lookahead_tokens,
        dcp_world_size=dcp,
    )
    windows = [
        mgr for mgr in manager.coordinator.single_type_managers if isinstance(mgr, SlidingWindowManager)
    ]
    peak = [0] * len(windows)
    prompt = [i % 50_000 + 1 for i in range(3 * 5_120 + 900)]
    hasher = kv_cache_utils.get_request_block_hasher(hash_block, sha256, cfg.num_hash_lookahead_tokens)
    first = _request("turn1", prompt, hasher)
    manager.get_computed_blocks(first)

    def allocate(step, lookahead):
        assert manager.allocate_slots(first, step, num_lookahead_tokens=lookahead) is not None
        first.num_computed_tokens += step
        for i, window in enumerate(windows):
            live = {b.block_id for b in window.req_to_blocks[first.request_id] if not b.is_null}
            live.update(b.block_id for b in window._held_boundary_blocks[first.request_id].values())
            peak[i] = max(peak[i], len(live))

    while first.num_computed_tokens < first.num_tokens:
        step = min(5_120, first.num_tokens - first.num_computed_tokens)
        allocate(step, cfg.num_lookahead_tokens if first.num_computed_tokens else 0)
    for t in range(2_000):
        first.append_output_token_ids(50_001 + t)
        allocate(1, cfg.num_lookahead_tokens)
    cap = [window.max_admission_blocks_per_request for window in windows]
    manager.free(first)
    second = _request("turn2", [*first.all_token_ids, *range(60_000, 60_100)], hasher)
    _, hit, *_ = manager.get_computed_blocks(second)
    return hit, peak, cap


@pytest.mark.parametrize("dcp,draft", CASES)
def test_two_turn_prefix_hit_is_unchanged(dcp, draft):
    hit_before, peak_before, cap_before = _two_turns(dcp, draft, packed=False)
    hit_after, peak_after, cap_after = _two_turns(dcp, draft, packed=True)
    assert hit_before == hit_after > 0
    # A window group's resident blocks stay within what admission reserves.
    assert cap_after == cap_before
    assert all(peak <= cap for peak, cap in zip(peak_before + peak_after, cap_before + cap_after))
