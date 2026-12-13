"""GLM5Next KDA speculative decoding with one state block per request equals vLLM's per-draft blocks.

CPU only: vLLM's GLM5Next KDA layer forward on synthetic weights (its Triton kernels under
TRITON_INTERPRET=1), its GDN metadata builder, the V2 runner's MambaHybridModelState with its
align-mode pre/postprocess kernels, and the KV planner's per-request charge. The paired layer
tests use synthetic block tables and compare the bytes of outputs and readable cache states.
"""

import os
import random
import socket
import sys
from dataclasses import dataclass, field
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("vllm")
if not torch.cuda.is_available() and os.environ.get("TRITON_INTERPRET") != "1":
    pytest.skip("vLLM's KDA kernels are Triton: run on a GPU or with TRITON_INTERPRET=1", allow_module_level=True)

from transformers import Glm5NextTextConfig  # noqa: E402
from vllm.config import CompilationConfig, DeviceConfig, KVTransferConfig, VllmConfig, set_current_vllm_config  # noqa: E402
from vllm.config.compilation import CUDAGraphMode  # noqa: E402
from vllm.config.speculative import SpeculativeConfig  # noqa: E402
from vllm.distributed import parallel_state  # noqa: E402
from vllm.forward_context import set_forward_context  # noqa: E402
from vllm.models.glm5next.common import kda  # noqa: E402
from vllm.models.glm5next.common.model import Glm5NextForCausalLM  # noqa: E402
from vllm.platforms import current_platform  # noqa: E402
from vllm.triton_utils import tl, triton  # noqa: E402
from vllm.utils.math_utils import cdiv  # noqa: E402
from vllm.utils.torch_utils import set_default_torch_dtype  # noqa: E402
from vllm.v1.attention.backend import CommonAttentionMetadata  # noqa: E402
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadataBuilder  # noqa: E402
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager  # noqa: E402
from vllm.v1.kv_cache_interface import HiSparseHotPageSpec, KVCacheConfig, KVCacheGroup  # noqa: E402
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers  # noqa: E402
from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState  # noqa: E402

from arctic_platform.inference.vllm import kda_spec_single_state as single  # noqa: E402

NUM_SPEC = 7
BLOCK = 16  # Mamba block tokens: small, so prefix-cache boundaries fall inside verifies.
HEADS, HEAD_DIM, HIDDEN = 2, 32, 64
MAX_REQS = 6
COLUMNS = 40  # block-table width, in Mamba blocks
NUM_BLOCKS = 2 + MAX_REQS * COLUMNS
POISON = NUM_BLOCKS - 1  # stands in for blocks the key's engine never allocates
PAD_ROWS, PAD_TOKENS = 2, 3  # a padded FULL-graph batch
PREFIX = "model.layers.0.linear_attn"


def _interpreter_safe_exp():
    """The FLA ``exp`` alias is not patched by the Triton interpreter; route it through tl.exp."""
    from vllm.models.glm5next.nvidia.ops.third_party.kda import fused_recurrent

    @triton.jit
    def _exp(x):
        return tl.exp(x)

    fused_recurrent.exp = _exp


@pytest.fixture(scope="module", autouse=True)
def distributed():
    if os.environ.get("TRITON_INTERPRET") == "1":
        _interpreter_safe_exp()
    if not torch.cuda.is_available():  # no driver: host buffers cannot be pinned
        import vllm.utils.torch_utils
        from vllm.v1.utils import CpuGpuBuffer

        CpuGpuBuffer.__init__.__kwdefaults__["pin_memory"] = False
        vllm.utils.torch_utils.PIN_MEMORY = False
    single.ensure_kda_spec_single_state_patch()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        parallel_state.init_distributed_environment(
            world_size=1, rank=0, distributed_init_method=f"tcp://127.0.0.1:{port}", local_rank=0, backend="gloo"
        )
        parallel_state.initialize_model_parallel(1, 1)


class _ModelConfig:
    """The ModelConfig fields the KDA layer and the V2 model state read."""

    dtype = torch.bfloat16
    max_model_len = BLOCK * COLUMNS
    uses_mrope = False
    enable_prompt_embeds = False
    enforce_eager = True
    supports_multimodal_inputs = False
    is_mm_prefix_lm = False

    def get_inputs_embeds_size(self):
        return HIDDEN

    @property
    def hf_text_config(self):
        return _text_config()


class _Speculative:
    """The SpeculativeConfig fields read here; derived methods are SpeculativeConfig's own."""

    method = "dflash"
    enable_adaptive_verification = False
    max_num_new_slots_for_drafting = 0
    num_speculative_tokens = NUM_SPEC
    draft_model_config = None
    disable_eagle_block_drop = False
    disable_lookahead_block_hashes = False
    parallel_drafting = False
    num_speculative_tokens_per_batch_size = None
    index_share_for_mtp_iteration = None


# vLLM 0.35.0 derives the speculator's traits through ``speculator_config`` and its shortcuts: borrow every public
# property and method SpeculativeConfig defines, so they read the fields above.
for _name, _attr in vars(SpeculativeConfig).items():
    if not _name.startswith("_") and _name not in vars(_Speculative) and (
        isinstance(_attr, property) or callable(_attr) and not isinstance(_attr, (staticmethod, classmethod, type))
    ):
        setattr(_Speculative, _name, _attr)


class _Model(torch.nn.Module):
    get_mamba_state_copy_funcs = staticmethod(Glm5NextForCausalLM.get_mamba_state_copy_funcs)


@dataclass
class _Gpu:
    gpu: torch.Tensor


@dataclass
class _BlockTables:
    block_tables: list
    input_block_tables: list


@dataclass
class _InputBatch:
    num_reqs: int
    idx_mapping: torch.Tensor
    query_start_loc: torch.Tensor


@dataclass
class _NewRequest:
    num_computed_tokens: int
    prompt_token_ids: list = field(default_factory=list)
    mm_features: list = field(default_factory=list)


def _config(key, mode="align", cudagraph=CUDAGraphMode.NONE, **cache):
    config = VllmConfig(
        device_config=DeviceConfig(device="cpu"), compilation_config=CompilationConfig(cudagraph_mode=cudagraph)
    )
    config.model_config = _ModelConfig()
    config.speculative_config = _Speculative()
    # vLLM 0.35.0 has no mamba_cache_mode: 0.34.0's "align" mode is its Mamba prefix caching, "none" no caching.
    config.cache_config.enable_prefix_caching = mode == "align"
    config.cache_config.mamba_block_size = BLOCK
    for name, value in cache.items():
        setattr(config.cache_config, name, value)
    config.scheduler_config.max_num_seqs = MAX_REQS
    config.additional_config = {} if key is None else {single.KDA_SPEC_SINGLE_STATE_KEY: key}
    # The CPU platform turns CUDA graphs off at init; the builder only reads the mode and capture size.
    config.compilation_config.cudagraph_mode = cudagraph
    config.compilation_config.max_cudagraph_capture_size = MAX_REQS * (NUM_SPEC + 1)
    return config


def _text_config():
    return Glm5NextTextConfig(
        hidden_size=HIDDEN,
        linear_num_heads=HEADS,
        linear_head_dim=HEAD_DIM,
        linear_conv_kernel_dim=4,
        linear_lower_bound=-5.0,
    )


class Engine:
    """One KDA layer driven like the V2 runner: preprocess, build, forward, sample, postprocess."""

    def __init__(self, key, mode="align", cudagraph=CUDAGraphMode.NONE, **cache):
        self.config = _config(key, mode, cudagraph, **cache)
        self.key = bool(key)
        self.mode = mode
        with set_current_vllm_config(self.config), set_default_torch_dtype(torch.bfloat16):
            self.layer = kda.Glm5NextLinearAttention(_text_config(), self.config, prefix=PREFIX)
        generator = torch.Generator().manual_seed(1234)
        with torch.no_grad():
            for _, param in sorted(self.layer.named_parameters()):
                param.copy_(torch.randn(param.shape, generator=generator) * 0.2)
        self.layer_config = self.layer.get_kv_cache_config(self.config)
        self.spec = self.layer_config.spec
        pages = torch.zeros(NUM_BLOCKS, 1, 1, self.spec.page_size_bytes, dtype=torch.int8)
        self.layer.bind_kv_cache(pages)
        conv, ssm = self.layer.kv_cache
        conv.copy_(torch.randn(conv.shape, generator=generator).to(conv.dtype))
        ssm.copy_(torch.randn(ssm.shape, generator=generator).to(ssm.dtype) * 0.1)
        conv[POISON] = float("nan")
        ssm[POISON] = float("nan")
        self.builder = GDNAttentionMetadataBuilder(self.spec, [PREFIX], self.config, torch.device("cpu"))
        self.kv_cache_config = KVCacheConfig(
            num_blocks=NUM_BLOCKS,
            kv_cache_tensors=[],
            kv_cache_groups=[KVCacheGroup.from_layers({PREFIX: self.layer_config})],
        )
        self.state = MambaHybridModelState(self.config, _Model(), None, torch.device("cpu"))
        # Request slot s owns blocks 1 + s * COLUMNS + c for column c.
        self.owned = torch.arange(1, 1 + MAX_REQS * COLUMNS, dtype=torch.int32).view(MAX_REQS, COLUMNS)
        self.slot_table = self.owned.clone()
        self.batch_table = torch.zeros(MAX_REQS + PAD_ROWS, COLUMNS, dtype=torch.int32)
        self.state.initialize_kv_cache(self.kv_cache_config, _BlockTables([_Gpu(self.slot_table)], [self.batch_table]))
        self.num_computed = torch.zeros(MAX_REQS, dtype=torch.int32)

    def add(self, slot, computed, shared_from=None):
        self.state.add_request(slot, _NewRequest(computed))
        self.num_computed[slot] = computed
        if shared_from is not None:  # a prefix-cache hit maps the cached block into the table
            source, column = shared_from
            self.owned[slot, column] = self.owned[source, column]
        self.slot_table[slot] = self.owned[slot]

    def seed(self, slot, generator):
        """Give the request's running block a known state (as a prefill would)."""
        block = int(self.owned[slot, (int(self.num_computed[slot]) - 1) // BLOCK if self.mode == "align" else 0])
        conv, ssm = self.layer.kv_cache
        conv[block] = torch.randn(conv[block].shape, generator=generator).to(conv.dtype)
        ssm[block] = torch.randn(ssm[block].shape, generator=generator).to(ssm.dtype) * 0.1

    def step(self, rows, hidden, accepted, drafts):
        """``rows``: request slots in batch order; ``drafts``/``accepted`` per row.

        With FULL graphs the batch carries ``PAD_ROWS`` empty rows and ``hidden`` ``PAD_TOKENS`` trailing tokens,
        as a padded graph replay does; only the real tokens' outputs are defined.
        """
        num_rows = len(rows)
        pad_rows = PAD_ROWS if self.builder.use_full_cuda_graph else 0
        idx_mapping = torch.tensor(rows, dtype=torch.int32)
        query_lens = torch.tensor([1 + d for d in drafts], dtype=torch.int32)
        query_start = torch.zeros(num_rows + 1, dtype=torch.int32)
        query_start[1:] = torch.cumsum(query_lens, 0)
        batch = _InputBatch(num_rows, idx_mapping, query_start)
        seq_lens = self.num_computed[idx_mapping.long()] + query_lens
        if self.key:
            # The key's engine holds no block past a request's running column.
            for slot, seq_len in zip(rows, seq_lens.tolist(), strict=True):
                running = (seq_len - 1) // BLOCK if self.mode == "align" else 0
                self.slot_table[slot] = self.owned[slot]
                self.slot_table[slot, running + 1 :] = POISON
        self.state.preprocess_state(batch, (self.slot_table,), self.kv_cache_config, self.num_computed)
        self.batch_table[:num_rows] = self.slot_table[idx_mapping.long()]
        self.batch_table[num_rows : num_rows + pad_rows] = 0
        padded_start = torch.cat([query_start, query_start[-1:].repeat(pad_rows)])
        padded_seq_lens = torch.cat([seq_lens, torch.zeros(pad_rows, dtype=seq_lens.dtype)])
        common = CommonAttentionMetadata(
            query_start_loc=padded_start,
            query_start_loc_cpu=padded_start.clone(),
            seq_lens=padded_seq_lens,
            num_reqs=num_rows + pad_rows,
            num_actual_tokens=hidden.shape[0],
            max_query_len=int(query_lens.max()),
            max_seq_len=int(seq_lens.max()),
            block_table_tensor=self.batch_table[: num_rows + pad_rows],
            slot_mapping=torch.zeros(hidden.shape[0], dtype=torch.int64),
            is_prefilling=torch.zeros(num_rows + pad_rows, dtype=torch.bool),
            seq_lens_cpu_upper_bound=padded_seq_lens.clone(),
        )
        accepted_before = torch.ones(num_rows + pad_rows, dtype=torch.int32)
        accepted_before[:num_rows] = self.state.num_accepted_tokens_gpu[idx_mapping.long()]
        metadata = self.builder.build(
            0,
            common,
            num_accepted_tokens=accepted_before,
            num_decode_draft_tokens_cpu=torch.tensor(drafts + [-1] * pad_rows, dtype=torch.int32),
        )
        attn_metadata = {PREFIX: metadata}
        if "prepare_attn" in vars(self.state):  # what the patched prepare_attn records
            self.state._arctic_kda_step = single.record_step(self.state, attn_metadata)
        with set_forward_context(attn_metadata, self.config):
            out = self.layer(hidden, torch.zeros(hidden.shape[0], dtype=torch.int64))
        out = out[: int(query_start[-1])]
        num_sampled = torch.tensor(accepted, dtype=torch.int32)
        self.num_computed[idx_mapping.long()] += num_sampled
        self.state.postprocess_state(idx_mapping, num_sampled, self.num_computed.clone())
        return out

    def running_state(self, slot):
        """The recurrent state and conv history the request's next step reads."""
        column = int(self.state._mamba_state_idx_gpu[slot]) if self.mode == "align" else 0
        offset = int(self.state.num_accepted_tokens_gpu[slot]) - 1
        block = int(self.slot_table[slot, column + offset])
        return self.recurrent(block), self.conv(int(self.slot_table[slot, column]))[:, offset : offset + 3]

    def recurrent(self, block):
        return self.layer.kv_cache[1][block]

    def conv(self, block):
        conv = self.layer.kv_cache[0]
        return (conv if self.layer._conv_state_dim_first else conv.transpose(-1, -2))[block]


def _run(native, keyed, steps, seed, events=None):
    """Drive both engines through the same requests; compare every output and the final states."""
    rng = random.Random(seed)
    alive = {0: 3, 1: BLOCK - 2, 2: 2 * BLOCK - 5, 3: 40}
    for engine in (native, keyed):
        for slot, computed in alive.items():
            engine.add(slot, computed)
    starts = dict(alive)
    for step in range(steps):
        for event in (events or {}).get(step, ()):
            event(native, keyed, alive, starts)
        rows = sorted(alive)
        drafts = [NUM_SPEC if rng.random() < 0.8 else rng.randint(0, NUM_SPEC) for _ in rows]
        accepted = [rng.randint(1, 1 + d) for d in drafts]
        num_tokens = sum(1 + d for d in drafts) + (PAD_TOKENS if native.builder.use_full_cuda_graph else 0)
        hidden = torch.randn(num_tokens, HIDDEN, generator=torch.Generator().manual_seed(seed + step))
        hidden = hidden.to(torch.bfloat16)
        out_native = native.step(rows, hidden, accepted, drafts)
        out_keyed = keyed.step(rows, hidden, accepted, drafts)
        assert torch.isfinite(out_native).all()
        assert _same_bits(out_native, out_keyed), f"step {step}: outputs differ"
    for slot in alive:
        native_state, native_conv = native.running_state(slot)
        keyed_state, keyed_conv = keyed.running_state(slot)
        assert int(keyed.state.num_accepted_tokens_gpu[slot]) == 1
        assert _same_bits(native_state, keyed_state)
        assert _same_bits(native_conv, keyed_conv)
        if native.mode == "align":
            # Every prefix-cache boundary the request passed holds the same checkpoint.
            for column in range(starts[slot] // BLOCK, int(native.num_computed[slot]) // BLOCK):
                block = int(native.slot_table[slot, column])
                assert _same_bits(native.recurrent(block), keyed.recurrent(block)), (slot, column)
                assert _same_bits(native.conv(block)[:, :3], keyed.conv(block)[:, :3]), (slot, column)


def _same_bits(left, right):
    return torch.equal(left.contiguous().view(torch.uint8), right.contiguous().view(torch.uint8))


def _abort(slot):
    def event(native, keyed, alive, starts):
        alive.pop(slot)

    return event


def _resume_from(source, slot):
    """A new request hitting ``source``'s newest prefix-cache checkpoint."""

    def event(native, keyed, alive, starts):
        column = int(native.num_computed[source]) // BLOCK - 1
        computed = (column + 1) * BLOCK
        for engine in (native, keyed):
            engine.add(slot, computed, shared_from=(source, column))
        alive[slot] = computed
        starts[slot] = computed

    return event


def _weight_sync(native, keyed, alive, starts):
    generator = torch.Generator().manual_seed(99)
    updates = {name: torch.randn(p.shape, generator=generator) * 0.2 for name, p in native.layer.named_parameters()}
    for engine in (native, keyed):
        with torch.no_grad():
            for name, param in engine.layer.named_parameters():
                param.copy_(updates[name])
        engine.layer._merged_conv_weight = None


@pytest.mark.parametrize("cudagraph", [CUDAGraphMode.NONE, CUDAGraphMode.FULL_AND_PIECEWISE])
def test_align_mode_decode_is_exact(cudagraph):
    native, keyed = Engine(None, "align", cudagraph), Engine(True, "align", cudagraph)
    assert keyed.builder.use_full_cuda_graph == (cudagraph == CUDAGraphMode.FULL_AND_PIECEWISE)
    assert native.layer_config.manager_config.params.num_speculative_blocks == NUM_SPEC
    assert keyed.layer_config.manager_config.params.num_speculative_blocks == 0
    events = {6: [_abort(1)], 8: [_resume_from(2, 4), _weight_sync], 12: [_resume_from(0, 5)]}
    _run(native, keyed, steps=18, seed=7, events=events)


def test_none_mode_decode_is_exact():
    native, keyed = Engine(None, "none"), Engine(True, "none")
    _run(native, keyed, steps=10, seed=11, events={4: [_abort(3)], 5: [_weight_sync]})


def test_every_accepted_count_and_boundary_offset():
    """One request per accepted count, started so a boundary falls at each verify position."""
    native, keyed = Engine(None, "align"), Engine(True, "align")
    width = NUM_SPEC + 1
    for start in range(0, width**2, MAX_REQS):
        rows = list(range(min(MAX_REQS, width**2 - start)))
        offsets, counts = zip(*(divmod(start + slot, width) for slot in rows), strict=True)
        for slot, offset in zip(rows, offsets, strict=True):
            for engine in (native, keyed):
                engine.add(slot, BLOCK * (2 * slot + 2) - 1 - offset)
                engine.seed(slot, torch.Generator().manual_seed(start + slot))
        accepted = [1 + count for count in counts]
        hidden = torch.randn(len(rows) * width, HIDDEN, generator=torch.Generator().manual_seed(start))
        hidden = hidden.to(torch.bfloat16)
        drafts = [NUM_SPEC] * len(rows)
        assert _same_bits(native.step(rows, hidden, accepted, drafts), keyed.step(rows, hidden, accepted, drafts))
        for slot in rows:
            assert all(
                _same_bits(x, y) for x, y in zip(native.running_state(slot), keyed.running_state(slot), strict=True)
            )
            if accepted[slot] <= offsets[slot]:
                continue
            column = int(native.num_computed[slot]) // BLOCK - 1
            block = int(native.slot_table[slot, column])
            assert _same_bits(native.recurrent(block), keyed.recurrent(block)), (start, slot)
            assert _same_bits(native.conv(block)[:, :3], keyed.conv(block)[:, :3]), (start, slot)


@pytest.mark.parametrize("key", [None, False])
def test_without_the_key_everything_is_native(key):
    engine = Engine(key)
    native_config = type(engine.layer).get_kv_cache_config(engine.layer, engine.config)
    assert engine.layer_config == native_config
    assert engine.layer_config.manager_config.params.num_speculative_blocks == NUM_SPEC
    overrides = {
        "get_kv_cache_config",
        "_forward",
        "build",
        "update_block_table",
        "initialize_kv_cache",
        "prepare_attn",
        "postprocess_state",
    }
    for obj in (engine.layer, engine.builder, engine.state):
        assert not [name for name in vars(obj) if name.startswith("_arctic") or name in overrides]


def test_profile_without_mamba_metadata():
    engine = Engine(True)
    batch = InputBatch.make_dummy(1, 1, InputBuffers(1, 1, torch.device("cpu")))
    # The runner filters Mamba attention groups during FlashInfer autotuning.
    metadata = engine.state.prepare_attn(batch, CUDAGraphMode.NONE, (), (), [[]], engine.kv_cache_config)
    assert metadata == {}


def test_cache_groups_without_layer_views():
    engine = Engine(True, "none")
    hot = FullAttentionManager.layer_config(HiSparseHotPageSpec(block_size=16, page_size=64))
    engine.kv_cache_config.kv_cache_groups.append(KVCacheGroup.from_layers({"mla.hisparse_hot": hot}))
    tables = _BlockTables([_Gpu(engine.slot_table), _Gpu(engine.slot_table)], [engine.batch_table] * 2)
    engine.state.initialize_kv_cache(engine.kv_cache_config, tables)
    assert engine.state._arctic_kda_groups == {0: (engine.layer,)}


def test_speculative_hybrid_without_kda_keeps_accepted_count():
    config = _config(True, "none")
    device = torch.device("cpu")
    state = MambaHybridModelState(config, _Model(), None, device)
    cache = KVCacheConfig(num_blocks=NUM_BLOCKS, kv_cache_tensors=[], kv_cache_groups=[])
    state.initialize_kv_cache(cache, _BlockTables([], []))
    batch = InputBatch.make_dummy(1, 3, InputBuffers(1, 3, device))
    state.prepare_attn(batch, CUDAGraphMode.NONE, (), (), [], cache)
    state.postprocess_state(batch.idx_mapping, torch.tensor([3], dtype=torch.int32))
    assert state.num_accepted_tokens_gpu[0].item() == 3


def test_recoverssm_builder_keeps_its_single_column(monkeypatch, tmp_path):
    monkeypatch.setenv("NUMBA_CACHE_DIR", str(tmp_path))
    from vllm.models.kimi_k3.nvidia.kda_metadata import KimiK3KDAMetadataBuilder

    config = _config(True, "none", use_replayssm=True, use_kda_recoverssm=True)
    spec = Engine(True, "none").spec
    builder = KimiK3KDAMetadataBuilder(spec, ["other.linear_attn"], config, torch.device("cpu"))
    assert builder.spec_state_slots == 1
    assert builder.build.__func__ is KimiK3KDAMetadataBuilder.build


def test_installer_skips_glm5next_import_on_xpu(monkeypatch):
    monkeypatch.setattr(single, "_APPLIED", False)
    monkeypatch.setattr(current_platform, "is_xpu", lambda: True)
    # vLLM's GLM5Next package rejects XPU at import, including for unrelated models.
    monkeypatch.setitem(sys.modules, "vllm.models.glm5next.common", None)
    single.ensure_kda_spec_single_state_patch()


@pytest.mark.parametrize("drafts,conv_dtype", [(0, "auto"), (NUM_SPEC, "auto"), (NUM_SPEC, "float32")])
def test_replay_preserves_kernel_input_layout(monkeypatch, drafts, conv_dtype):
    from vllm.models.glm5next.nvidia.ops.third_party.kda import kernels

    engine = Engine(True, "none", mamba_cache_dtype=conv_dtype)
    engine.add(0, 1)
    layouts = []
    original = kernels.fused_recurrent_kda_fwd

    def record(**kwargs):
        layouts.append(
            tuple((kwargs[name].stride(1), kwargs[name].data_ptr() % 16) for name in ("q", "k", "v", "beta"))
        )
        return original(**kwargs)

    monkeypatch.setattr(kernels, "fused_recurrent_kda_fwd", record)
    hidden = torch.zeros(1 + drafts, HIDDEN, dtype=torch.bfloat16)
    engine.step([0], hidden, [1], [drafts])
    verify, replay = layouts
    assert replay == verify


@pytest.mark.parametrize(
    "change",
    [dict(pipeline=2), dict(use_replayssm=True), dict(kv_transfer=True)],
)
def test_unsupported_engines_are_refused_at_load(change):
    config = _config(True)
    if "pipeline" in change:
        config.parallel_config.pipeline_parallel_size = change["pipeline"]
    if "use_replayssm" in change:
        config.cache_config.use_replayssm = True
    if "kv_transfer" in change:
        config.kv_transfer_config = KVTransferConfig(kv_connector="NixlConnector", kv_role="kv_both")
    with set_current_vllm_config(config), pytest.raises(NotImplementedError, match=single.KDA_SPEC_SINGLE_STATE_KEY):
        kda.Glm5NextLinearAttention(_text_config(), config, prefix=PREFIX + ".refused")


def test_resumable_requests_are_refused():
    from vllm import SamplingParams
    from vllm.exceptions import VLLMValidationError
    from vllm.v1.engine import EngineCoreRequest
    from vllm.v1.engine.async_llm import AsyncLLM
    from vllm.v1.engine.core import EngineCore

    core = SimpleNamespace(
        vllm_config=_config(True), mm_receiver_cache=None, request_block_hasher=None, prefix_hash_config=None
    )
    wire = EngineCoreRequest("r", [1], None, SamplingParams(max_tokens=2), None, 0.0, None, None, None, resumable=True)
    with pytest.raises(VLLMValidationError, match=single.KDA_SPEC_SINGLE_STATE_KEY):
        AsyncLLM._validate_resumable_request(core)
    with pytest.raises(VLLMValidationError, match=single.KDA_SPEC_SINGLE_STATE_KEY):
        EngineCore.preprocess_add_request(core, wire)
    core.vllm_config = _config(False)
    assert EngineCore.preprocess_add_request(core, wire)[0].resumable


def test_planner_charges_one_state_block_per_group():
    native, keyed = Engine(None, "align"), Engine(True, "align")
    for engine, speculative in ((native, NUM_SPEC), (keyed, 0)):
        # vLLM 0.35.0 charges per layer config: the manager's params hold the speculative and checkpoint blocks.
        layer_config = engine.layer_config
        charge = cdiv(layer_config.max_memory_usage_bytes(engine.config), layer_config.spec.page_size_bytes)
        assert charge == 2 + speculative + layer_config.manager_config.params.num_prefill_checkpoint_blocks
