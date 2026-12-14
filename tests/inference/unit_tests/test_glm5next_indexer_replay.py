"""GLM-5.3 sampler capture in vLLM."""

import types

import pytest
import torch
from vllm.distributed.aux_output_connector import worker as aux_worker
from vllm.model_executor.layers.fused_moe import routed_experts_capturer
from vllm.v1.core.sched import scheduler
from vllm.v1.core.sched import utils

from arctic_platform.common import glm5next_indexer_replay as record_layout
from arctic_platform.inference.server.router_replay import RouterReplayCacheTX
from arctic_platform.inference.vllm.router_replay import ensure_router_replay_vllm_patches

# GLM-5.3's capture layout: 45 decoder layers routing 8 of 288 experts; 11 sparse layers select 2,048 / 4 = 512 pools.
GLM53_LAYERS, GLM53_SPARSE, GLM53_POOLS = 45, list(range(3, 45, 4)), 512


def test_captured_indexer_materializes_specialized_decode(monkeypatch):
    from vllm.models.glm5next.nvidia.specialized_decode.kpool import KpoolStage
    from vllm.platforms import current_platform
    from arctic_platform.inference.vllm import glm5next_indexer_replay as replay

    monkeypatch.setattr(current_platform, "is_cuda", lambda: True)
    ensure_router_replay_vllm_patches()
    stage = KpoolStage.__new__(KpoolStage)
    stage.layers = {"layer"}
    stage.max_rows = 1
    stage.pool_buffer = torch.empty(1, 512, dtype=torch.int32)
    assert stage.defers("layer", 1, 2048, 4, 2051)
    monkeypatch.setattr(replay, "_CAPTURED_KPOOL_PREFIXES", {"layer"})
    assert not stage.defers("layer", 1, 2048, 4, 2051)
    monkeypatch.setattr(replay, "_CAPTURED_KPOOL_PREFIXES", set())
    assert stage.defers("layer", 1, 2048, 4, 2051)


def test_sampler_captures_each_sparse_layers_pools_past_the_decoder_layers(monkeypatch):
    from arctic_platform.inference.vllm import glm5next_indexer_replay as replay

    monkeypatch.setattr(replay, "_CAPTURED_KPOOL_PREFIXES", set())
    text = types.SimpleNamespace(
        model_type="glm5_next_text",
        layer_types=["linear_attention", "deepseek_sparse_attention"] * 2,
        index_topk=8,
        index_kpool=2,
        num_experts_per_tok=2,
    )
    layers, rows = len(text.layer_types), 2
    model_config = types.SimpleNamespace(
        hf_text_config=text,
        max_model_len=1024,
        get_total_num_hidden_layers=lambda: layers,
        get_num_experts=lambda: 40,
        get_num_experts_per_tok=lambda: text.num_experts_per_tok,
    )
    vllm_config = types.SimpleNamespace(
        model_config=model_config,
        additional_config={"arctic_router_replay_indexer": True},
        parallel_config=types.SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=1),
    )
    selected = torch.tensor([[0, 1, 2, 3, 4, -1, -1, -1, -1], [2, 3, 8, 9, 6, 7, 0, 1, -1]], dtype=torch.int32)

    class Op(torch.nn.Module):  # a CustomOp calls the forward method it bound at construction
        def __init__(self, layer):
            super().__init__()
            self.k_cache = types.SimpleNamespace(prefix=f"layer.{layer}")
            self._forward_method = lambda hidden_states, *args, **kwargs: selected

        def forward(self, *args, **kwargs):
            return self._forward_method(*args, **kwargs)

    class Indexer(torch.nn.Module):  # the attributes of vLLM's glm5next Indexer the glue reads
        def __init__(self, layer):
            super().__init__()
            self.vllm_config, self.config, self.indexer_op = vllm_config, text, Op(layer)
            self.prefix = f"language_model.model.layers.{layer}.self_attn.indexer"
            self.topk_tokens, self.index_kpool = text.index_topk, text.index_kpool

    for owner, name in (
        (routed_experts_capturer, "_get_routed_experts_shape"),
        (routed_experts_capturer, "bind_routed_experts_capturer"),
        (aux_worker, "bind_routed_experts_capturer"),
        (scheduler, "check_stop"),
        (utils, "check_stop"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    ensure_router_replay_vllm_patches()
    monkeypatch.setattr(scheduler, "check_stop", lambda *args: False)  # full plugin also replaces this callback
    ensure_router_replay_vllm_patches()
    assert routed_experts_capturer._get_routed_experts_shape(vllm_config) == (layers + 2 * rows, 512, 2)
    off = types.SimpleNamespace(model_config=model_config, additional_config={})
    assert routed_experts_capturer._get_routed_experts_shape(off) == (layers, 40, 2)

    model = torch.nn.ModuleList([Indexer(1), Indexer(3), Indexer(layers)])  # the last one is an MTP layer's
    model.layer_id, model.capture_fn = 0, None  # a routed-expert source for the original binder
    monkeypatch.setattr(routed_experts_capturer, "current_platform", types.SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(routed_experts_capturer, "dbo_current_ubatch_token_offset", lambda: 1)
    ctx = types.SimpleNamespace(dp_metadata=None, batch_descriptor=types.SimpleNamespace(num_tokens=2))
    calls = []

    def forward_context():
        calls.append(True)
        return ctx

    monkeypatch.setattr(routed_experts_capturer, "get_forward_context", forward_context)
    capturer = routed_experts_capturer.RoutedExpertsCapturer(4, vllm_config)
    aux_worker.bind_routed_experts_capturer(model, capturer)
    assert replay._CAPTURED_KPOOL_PREFIXES == {"layer.1", "layer.3"}
    for indexer in model:
        torch.testing.assert_close(indexer.indexer_op(torch.zeros(2, 4)), selected)

    writes = capturer.snapshot_routing_data(4).int()
    pools = torch.tensor([[1, 2, 0, 0], [2, 5, 4, 1]], dtype=torch.int32)
    torch.testing.assert_close(writes[1:3, layers:].flatten(1), pools.repeat(1, 2))
    assert writes[[0, 3]].eq(0).all() and writes[:, :layers].eq(0).all()
    assert len(calls) == 2  # restore the local token batch once per main-model indexer

    # Four pools fill two routing rows, but their high bits cannot fill a row.
    model_config.max_model_len = text.index_kpool * 2**16 + 1
    with pytest.raises(ValueError, match="whole routed-expert rows"):
        routed_experts_capturer._get_routed_experts_shape(vllm_config)


def _glm53_capture(monkeypatch, max_model_len, switch, codes, routes):
    """One step of GLM-5.3 routes and pool codes through the real wrappers and vLLM capturer, as vLLM returns it."""
    text = types.SimpleNamespace(
        model_type="glm5_next_text",
        layer_types=["deepseek_sparse_attention" if i in GLM53_SPARSE else "linear_attention" for i in range(45)],
        index_topk=2048,
        index_kpool=4,
        num_experts_per_tok=8,
    )
    model_config = types.SimpleNamespace(
        hf_text_config=text,
        max_model_len=max_model_len,
        get_total_num_hidden_layers=lambda: GLM53_LAYERS,
        get_num_experts=lambda: 288,
        get_num_experts_per_tok=lambda: 8,
    )
    vllm_config = types.SimpleNamespace(
        model_config=model_config,
        additional_config={"arctic_router_replay_indexer": True} if switch else {},
        parallel_config=types.SimpleNamespace(data_parallel_rank=0, tensor_parallel_size=1),
    )
    # The indexer returns token indices; a pool code is (last token of the pool) // 4 + 1, and 0 an unused slot.
    tokens = 4 * (codes - 1)[..., None] + torch.arange(4)
    selected = torch.where(codes[..., None] > 0, tokens, -1).flatten(-2).to(torch.int32)

    class Op(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self._forward_method = lambda hidden_states, *args, **kwargs: selected[:, GLM53_SPARSE.index(layer)]

        def forward(self, *args, **kwargs):
            return self._forward_method(*args, **kwargs)

    class Indexer(torch.nn.Module):
        def __init__(self, layer):
            super().__init__()
            self.vllm_config, self.config, self.indexer_op = vllm_config, text, Op(layer)
            self.prefix = f"language_model.model.layers.{layer}.self_attn.indexer"
            self.topk_tokens, self.index_kpool = text.index_topk, text.index_kpool

    class Router(torch.nn.Module):  # a routed-expert capture source for vLLM's own binder
        def __init__(self, layer):
            super().__init__()
            self.layer_id, self.capture_fn = layer, None

    for owner, name in (
        (routed_experts_capturer, "_get_routed_experts_shape"),
        (routed_experts_capturer, "bind_routed_experts_capturer"),
        (aux_worker, "bind_routed_experts_capturer"),
        (scheduler, "check_stop"),
        (utils, "check_stop"),
    ):
        monkeypatch.setattr(owner, name, getattr(owner, name))
    ensure_router_replay_vllm_patches()
    monkeypatch.setattr(routed_experts_capturer, "current_platform", types.SimpleNamespace(device_type="cpu"))
    monkeypatch.setattr(routed_experts_capturer, "dbo_current_ubatch_token_offset", lambda: 0)
    ctx = types.SimpleNamespace(dp_metadata=None, batch_descriptor=types.SimpleNamespace(num_tokens=len(codes)))
    monkeypatch.setattr(routed_experts_capturer, "get_forward_context", lambda: ctx)
    model = torch.nn.ModuleList([Indexer(i) for i in GLM53_SPARSE] + [Router(i) for i in range(GLM53_LAYERS)])
    capturer = routed_experts_capturer.RoutedExpertsCapturer(len(codes), vllm_config)
    aux_worker.bind_routed_experts_capturer(model, capturer)
    for module in model:
        if isinstance(module, Indexer):
            module.indexer_op(torch.zeros(len(codes), 4))
        else:
            module.capture_fn(routes[:, module.layer_id])
    return capturer.snapshot_routing_data(len(codes))


@pytest.mark.parametrize(
    ("max_model_len", "planes"), [(262144, 0), (262145, 1), (524288, 1), (524289, 2), (720896, 2), (4194304, 4)]
)
def test_pool_codes_past_16_bits_reach_the_trainer_decoder(monkeypatch, max_model_len, planes):
    max_code = (max_model_len - 1) // 4  # the last token has no capture
    torch.manual_seed(0)
    codes = torch.randint(1, max_code + 1, (3, len(GLM53_SPARSE), GLM53_POOLS))
    codes[0, :, :4] = torch.tensor([max_code, min(max_code, 65536), 65535, 1])
    codes[1, :, -5:] = 0  # unused slots
    routes = torch.randint(0, 288, (3, GLM53_LAYERS, 8))
    record = _glm53_capture(monkeypatch, max_model_len, True, codes, routes)

    # Per sparse layer: 64 rows of each code's low 16 bits, then per plane p 4 rows holding bit 16 + p of pool j in
    # entry j // 16 at bit j % 16 (windows to 262,144 have no plane, to 524,288 one).
    rows = 64 + 4 * planes
    high = torch.zeros(3, len(GLM53_SPARSE), planes, GLM53_POOLS // 16, dtype=torch.long)
    for p in range(planes):
        for bit in range(16):
            high[:, :, p] |= ((codes[:, :, bit::16] >> (16 + p)) & 1) << bit
    layout = torch.cat([codes % 2**16, high.flatten(2)], dim=-1).view(3, -1, 8)
    assert record.dtype == torch.uint16 and record.shape == (3, GLM53_LAYERS + len(GLM53_SPARSE) * rows, 8)
    assert torch.equal(record[:, GLM53_LAYERS:].long(), layout)

    # The trainer receives the record widened to int64 and decodes each sparse layer's rows by the record's width.
    cache = RouterReplayCacheTX(device="cpu", max_bytes=1 << 20)
    cache.put("sample", record.numpy())
    cached = cache.get("sample").tensor()
    assert cached.dtype == torch.uint16
    received = cached.long()
    decoded = [
        record_layout.pool_codes(received[:, GLM53_LAYERS + i * rows : GLM53_LAYERS + (i + 1) * rows].flatten(1), 512)
        for i in range(len(GLM53_SPARSE))
    ]
    # A 16-bit record would wrap these (65,536 to 0; 131,071 to 65,535).
    assert decoded[0][0, :2].tolist() == [max_code, min(max_code, 65536)]
    torch.testing.assert_close(torch.stack(decoded, dim=1), codes)
    torch.testing.assert_close(received[:, :GLM53_LAYERS], routes)


def test_switch_off_captures_only_the_routing_rows(monkeypatch):
    routes = torch.randint(0, 288, (3, GLM53_LAYERS, 8))
    codes = torch.randint(1, 2**17, (3, len(GLM53_SPARSE), GLM53_POOLS))
    record = _glm53_capture(monkeypatch, 524288, False, codes, routes)
    assert record.dtype == torch.uint16 and record.shape == (3, GLM53_LAYERS, 8)
    torch.testing.assert_close(record.long(), routes)
