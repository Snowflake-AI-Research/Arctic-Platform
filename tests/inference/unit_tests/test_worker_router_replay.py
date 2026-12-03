import asyncio
import threading
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import arctic_platform.inference.server.worker as worker_module
from arctic_platform.inference.server import router_replay
from arctic_platform.inference.server.router_replay import RouterReplayCacheTX
from arctic_platform.inference.server.worker import (
    InferenceWorker,
    WorkerLifecycleState,
    _has_string_stop,
    _normalize_stop_token_sequences,
    _pop_router_replay_engine_kwargs,
    _result_from_output,
)
from arctic_platform.inference.vllm.router_replay import ensure_router_replay_vllm_patches
from vllm.distributed.aux_output_connector.connector import AuxOutputSchedulerConnector, AuxRequestOutput
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.request import Request

FORCED_ROUTES_KEY = "dss_router_replay_forced_routes"


class _Cache:
    def __init__(self):
        self.puts = []
        self.put_news = []

    def put(self, sample_id, tensor):
        self.puts.append((sample_id, tensor.clone()))

    def put_new(self, sample_id, tensor):
        self.put_news.append((sample_id, tensor.clone()))


def test_result_from_output_caches_routed_experts():
    routed = torch.tensor(
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
        dtype=torch.int64,
    )
    output = SimpleNamespace(
        prompt_token_ids=[10, 11],
        num_cached_tokens=1,
        prompt_logprobs=None,
        routed_experts=routed,
        outputs=[
            SimpleNamespace(
                text="ok",
                token_ids=[12],
                finish_reason="stop",
                logprobs=None,
            )
        ],
    )
    cache = _Cache()

    result = _result_from_output(
        output,
        return_sampled_logprobs_only=False,
        cache_tx=cache,
        sample_id="sample-1",
        replay_id="rr1:attempt-1",
        request_id="request-1",
        replica_label="replica-a",
        return_back_router_info=True,
    )

    assert cache.puts == []
    assert cache.put_news[0][0] == "rr1:attempt-1"
    assert torch.equal(cache.put_news[0][1], routed)
    assert result["router_replay"]["sample_id"] == "rr1:attempt-1"
    assert result["router_replay"]["replay_id"] == "rr1:attempt-1"
    assert result["router_replay"]["trajectory_id"] == "sample-1"
    assert result["router_replay"]["request_id"] == "request-1"
    assert result["router_replay"]["replica"] == "replica-a"
    assert result["router_replay"]["prompt_len"] == 2
    assert result["router_replay"]["generation_len"] == 1
    assert result["router_replay"]["capture_len"] == 2
    assert result["router_replay"]["routed_experts"] == routed.tolist()


def test_result_from_late_exact_output_honors_discard_tombstone():
    routed = torch.tensor(
        [[[1, 2], [3, 4]], [[5, 6], [7, 8]]],
        dtype=torch.int64,
    )
    output = SimpleNamespace(
        prompt_token_ids=[10, 11],
        num_cached_tokens=1,
        prompt_logprobs=None,
        routed_experts=routed,
        outputs=[
            SimpleNamespace(
                text="late",
                token_ids=[12],
                finish_reason="stop",
                logprobs=None,
            )
        ],
    )
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    cache.discard(["rr1:late-attempt"])

    result = _result_from_output(
        output,
        return_sampled_logprobs_only=False,
        cache_tx=cache,
        sample_id="sample-1",
        replay_id="rr1:late-attempt",
        request_id="request-1",
        replica_label="replica-a",
    )

    assert "rr1:late-attempt" not in cache
    assert result["router_replay"]["replay_id"] == "rr1:late-attempt"


def test_result_from_output_rejects_capture_length_mismatch_before_cache_write():
    routed = torch.zeros((3, 2, 2), dtype=torch.int64)
    output = SimpleNamespace(
        prompt_token_ids=[10, 11],
        num_cached_tokens=0,
        prompt_logprobs=None,
        routed_experts=routed,
        outputs=[
            SimpleNamespace(
                text="ok",
                token_ids=[12],
                finish_reason="stop",
                logprobs=None,
            )
        ],
    )
    cache = _Cache()

    with pytest.raises(
        ValueError,
        match=r"prompt_len=2 generation_len=1 capture_len=3 expected_capture_len=2",
    ):
        _result_from_output(
            output,
            return_sampled_logprobs_only=False,
            cache_tx=cache,
            sample_id="sample-1",
            replay_id="rr1:attempt-1",
            request_id="request-1",
            replica_label="replica-a",
        )

    assert cache.puts == []
    assert cache.put_news == []


def test_a_request_naming_its_previous_capture_keeps_those_routes_on_the_positions_it_covers():
    # Turn 1: prompt 3 ids, decodes 2 (capture rows 0-3, decode routes 12, 13 at 2-3). Turn 2 re-prefills rows 2-3,
    # whose block turn 1 never completed, so its engine capture holds its own prefill routes 22, 23 there.
    cache = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    worker = InferenceWorker.__ray_metadata__.modified_class()
    worker.state, worker._router_replay_tx, worker._replica_label = WorkerLifecycleState.READY, cache, "replica-a"
    worker._force_routes_enabled, worker._route_layers = True, 1
    engine_params = []

    def generate(prompt, tokens, routes, replay_id, *, during=None, **extra_args):
        async def fake_generate_once(_prompt, params, _request_id, **_kwargs):
            engine_params.append(params)
            if during:
                during()
            # vLLM returns one numpy row per captured position.
            routed = np.repeat(np.asarray(routes, dtype=np.uint8).reshape(-1, 1, 1), 2, axis=2)
            choice = SimpleNamespace(text="ok", token_ids=tokens, finish_reason="stop", logprobs=None)
            return SimpleNamespace(
                outputs=[choice],
                prompt_token_ids=prompt,
                num_cached_tokens=0,
                prompt_logprobs=None,
                routed_experts=routed[params.routed_experts_prompt_start:],
            )

        worker._generate_once = fake_generate_once
        params = dict(max_tokens=4, dss_sample_id="trajectory", dss_router_replay_id=replay_id, extra_args=extra_args)
        return asyncio.run(worker.generate(prompt, params))["router_replay"]

    def cached(replay_id):
        return cache.get(replay_id)[:, 0, 0].tolist()

    turn1 = generate([1, 2, 3], [4, 5], [10, 11, 12, 13], "rr1:turn-1")
    turn2 = generate(
        [1, 2, 3, 4, 5, 6, 7], [8], [10, 11, 22, 23, 24, 25, 26], "rr1:turn-2", dss_router_replay_prefix_id="rr1:turn-1"
    )
    assert cached("rr1:turn-2") == [10, 11, 12, 13, 24, 25, 26]
    assert (turn1["prefix_len"], turn2["prefix_len"], turn2["capture_len"]) == (0, 4, 7)
    assert cached("rr1:turn-1") == [10, 11, 12, 13]
    assert engine_params[-1].extra_args == {
        FORCED_ROUTES_KEY: {"dtype": "|u1", "rows": bytes([10, 10, 11, 11, 12, 12, 13, 13]), "layers": 1}
    }

    # Another replica served the previous request: the capture stays as the engine computed it.
    elsewhere = generate(
        [1, 2, 3, 4, 5], [6], [10, 11, 32, 33, 34], "rr1:turn-3", dss_router_replay_prefix_id="rr1:other"
    )
    assert elsewhere["prefix_len"] == 0 and cached("rr1:turn-3") == [10, 11, 32, 33, 34]
    assert engine_params[-1].extra_args == {FORCED_ROUTES_KEY: {"layers": 1}}

    for change in ("replace", "discard", "insert"):
        if change != "insert":
            cache.put("legacy", torch.ones(2, 1, 2, dtype=torch.uint8))
            original = weakref.ref(cache.get("legacy"))

        def change_parent():
            if change == "discard":
                cache.discard(["legacy"])
            else:
                cache.put("legacy", torch.full((2, 1, 2), 9, dtype=torch.uint8))
            if change != "insert":
                assert original() is None

        marker = generate([1, 2, 3], [4], [1, 2, 3], f"rr1:{change}", during=change_parent,
                          dss_router_replay_prefix_id="legacy")
        assert marker["prefix_len"] == (0 if change == "insert" else 2)
        assert cached(f"rr1:{change}") == ([1, 2, 3] if change == "insert" else [1, 1, 3])
        cache.discard(["legacy"])

    # A prefix capture must end before the prompt does; the request is refused before anything is cached.
    with pytest.raises(ValueError, match="must end inside the prompt"):
        generate([1, 2, 3, 4, 5, 6], [7], [0] * 6, "rr1:turn-4", dss_router_replay_prefix_id="rr1:turn-2")
    assert "rr1:turn-4" not in cache and "rr1:turn-2" in cache
    # Only the server sets the stored rows a request runs under.
    with pytest.raises(ValueError, match="is set by the server"):
        generate([1, 2], [3], [0, 0], "rr1:turn-5", **{FORCED_ROUTES_KEY: {}})
    with pytest.raises(ValueError, match="routed_experts_prompt_start=0"):
        asyncio.run(worker.generate([1, 2], dict(max_tokens=1, dss_sample_id="partial", routed_experts_prompt_start=1)))
    prefix_only = dict(max_tokens=1, extra_args=dict(dss_router_replay_prefix_id="rr1:turn-2"))
    with pytest.raises(ValueError, match="dss_router_replay_prefix_id requires dss_router_replay_id"):
        asyncio.run(worker.generate([1], prefix_only))


@pytest.mark.parametrize("width", [1, 2], ids=["routes", "routes+further"])  # rows per position; one routes
@pytest.mark.parametrize("has_parent", [False, True], ids=["first-turn", "continuation"])
def test_resumed_decode_replays_only_the_accepted_rows_past_its_actual_hit(has_parent, width):
    ensure_router_replay_vllm_patches()
    worker = InferenceWorker.__ray_metadata__.modified_class()
    worker.state, worker._force_routes_enabled, worker._route_layers = WorkerLifecycleState.READY, True, 1
    cache = worker._router_replay_tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    parent = np.arange(2 * width * 2, dtype=np.uint16).reshape(2, width, 2) + 260
    if has_parent:
        cache.put("parent", parent)

    async def generate(prompt_input, params, request_id, **kwargs):
        prompt = prompt_input["prompt_token_ids"]
        req = Request(request_id, prompt, params, None)
        connector = object.__new__(AuxOutputSchedulerConnector)
        req.num_computed_tokens = 2
        first = NewRequestData.from_request(req, (), prompt)
        assert not (first.sampling_params.extra_args or {}).get(FORCED_ROUTES_KEY)
        # The auxiliary connector trims the rejected speculative row before the scheduler records it.
        rows = np.arange(6 * width * 2, dtype=np.uint16).reshape(6, width, 2)
        req.append_output_token_ids([4, 5])
        start = params.routed_experts_prompt_start
        assert start == (len(parent) if has_parent else 0)
        accepted = connector.take_output(req, {request_id: AuxRequestOutput(start, rows[start:5])})
        np.testing.assert_array_equal(accepted, rows[start:4])
        req.append_output_token_ids(6)
        connector.take_output(req, {request_id: AuxRequestOutput(4, rows[4:])})
        expected = rows[:5].copy()
        if has_parent:
            expected[:2] = parent
        for hit in (4, 0, 5):
            req.num_computed_tokens = hit
            resumed = NewRequestData.from_request(req, (), list(req.all_token_ids))
            forced = (resumed.sampling_params.extra_args or {}).get(FORCED_ROUTES_KEY)
            if hit == 5:
                assert not forced
            else:
                assert forced and forced["start"] == hit
                assert forced["rows"] == expected[hit:, :1].tobytes()  # the routing rows only
                from arctic_platform.inference.vllm.forced_routes import ForcedRoutes, bind_router
                from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter

                state = ForcedRoutes(1, torch.zeros(6, 1, 2, dtype=torch.int32))
                state.add(0, resumed)
                count = req.num_tokens - hit
                batch = dict(idx_mapping_np=np.array([0]), num_computed_tokens_np=np.array([hit]))
                state.fill(SimpleNamespace(has_prefill=True, query_start_loc_np=np.array([0, count]), **batch))
                router = GroupedTopKRouter(2, 512, 1, 1, True, "sigmoid", 1.0, None)
                bind_router(router, 0, state)
                logits = torch.zeros(count, 512)
                _, ids = router.select_experts(logits, logits)
                np.testing.assert_array_equal(ids[:-1].numpy(), expected[hit:, 0])
                assert not state.mask[count - 1]
        return SimpleNamespace(outputs=[SimpleNamespace(text="", token_ids=[4, 5, 6], finish_reason="length",
                               logprobs=None)], prompt_token_ids=prompt, prompt_logprobs=None,
                               routed_experts=expected[start:], num_cached_tokens=2)

    worker._generate_once = generate
    extra_args = {"dss_router_replay_prefix_id": "parent"} if has_parent else {}
    asyncio.run(worker.generate([1, 2, 3], dict(max_tokens=3, dss_sample_id="child", dss_router_replay_id="child",
                                                 extra_args=extra_args)))


def test_router_replay_cache_device_is_popped_and_validated_before_engine_start():
    kwargs = {"model": "m", "router_replay_max_cache_bytes": 1234, "router_replay_cache_device": "cpu"}

    assert _pop_router_replay_engine_kwargs(kwargs) == {
        "router_replay_max_cache_bytes": 1234,
        "router_replay_cache_device": "cpu",
    }
    assert kwargs == {"model": "m"}
    with pytest.raises(ValueError, match="router_replay_cache_device must be one of"):
        _pop_router_replay_engine_kwargs({"router_replay_cache_device": "gpu"})
    key = "router_replay_send_while_generating"
    for invalid in ("false", 1, None):
        with pytest.raises(ValueError, match="must be a bool"):
            _pop_router_replay_engine_kwargs({key: invalid, "router_replay_cache_device": "cpu"})
    for gpu_cache in ({}, {"router_replay_cache_device": "cuda"}):
        with pytest.raises(ValueError, match="true only with router_replay_cache_device='cpu'"):
            _pop_router_replay_engine_kwargs({key: True, **gpu_cache})
    kwargs = {key: False, "router_replay_cache_device": "cuda", "model": "m"}
    assert _pop_router_replay_engine_kwargs(kwargs)[key] is False
    assert kwargs == {"model": "m"}


@pytest.mark.parametrize("staging_bytes", [0, -1, True, "8MiB", 1.5])
def test_router_replay_staging_bytes_must_be_a_positive_integer(staging_bytes):
    assert _pop_router_replay_engine_kwargs({"router_replay_staging_bytes": 1 << 23}) == {
        "router_replay_staging_bytes": 1 << 23,
    }
    whole_float = _pop_router_replay_engine_kwargs({"router_replay_staging_bytes": float(1 << 23)})
    assert whole_float == {"router_replay_staging_bytes": 1 << 23}
    assert type(whole_float["router_replay_staging_bytes"]) is int
    with pytest.raises(ValueError, match="router_replay_staging_bytes must be a positive integer"):
        _pop_router_replay_engine_kwargs({"router_replay_staging_bytes": staging_bytes})


@pytest.mark.parametrize("cache_device,expected", [(None, "cuda:0"), ("cuda", "cuda:0"), ("cpu", "cpu")])
def test_tx_cache_is_placed_on_the_configured_device(monkeypatch, cache_device, expected):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    worker = InferenceWorker.__ray_metadata__.modified_class()
    router_kwargs = {"router_replay_max_cache_bytes": 1 << 20}
    if cache_device is not None:
        router_kwargs["router_replay_cache_device"] = cache_device
        router_kwargs["router_replay_staging_bytes"] = 1 << 23

    worker._maybe_init_router_replay_tx({"enable_return_routed_experts": True}, router_kwargs)

    assert worker._router_replay_tx.device == torch.device(expected)
    assert worker._router_replay_tx.max_bytes == 1 << 20
    assert worker._router_replay_tx_on_host is (cache_device == "cpu")
    assert worker._router_replay_staging_bytes == (None if cache_device is None else 1 << 23)


@pytest.mark.parametrize("send_while_generating", [True, False])
def test_a_send_while_generating_leaves_the_event_loop_free(send_while_generating):
    loop_ran = threading.Event()

    class _Group:
        device = torch.device("cpu")  # the default send reads it to pick its stream

        def send(self, tx):
            return {"tensors_sent": 0, "loop_ran_during_send": loop_ran.wait(timeout=0.5)}

    async def run():
        worker = InferenceWorker.__ray_metadata__.modified_class()
        engine_kwargs = {"router_replay_cache_device": "cpu"}
        engine_kwargs["router_replay_send_while_generating"] = send_while_generating
        router_kwargs = _pop_router_replay_engine_kwargs(engine_kwargs)
        worker._maybe_init_router_replay_tx({"enable_return_routed_experts": True}, router_kwargs)
        worker._router_replay_group = _Group()
        other_work = asyncio.create_task(asyncio.sleep(0))
        other_work.add_done_callback(lambda _: loop_ran.set())
        result = await worker.send_router_replay()
        await other_work
        return result["loop_ran_during_send"]

    assert asyncio.run(run()) is True  # every send runs off the event loop


@pytest.mark.asyncio
async def test_close_waits_for_a_send_even_if_its_caller_is_cancelled():
    worker = InferenceWorker.__ray_metadata__.modified_class()
    worker._maybe_init_router_replay_tx(
        {"enable_return_routed_experts": True},
        {"router_replay_cache_device": "cpu", "router_replay_send_while_generating": True},
    )
    started, release = asyncio.Event(), threading.Event()
    loop = asyncio.get_running_loop()
    closed = []

    def send(tx):
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        assert not closed
        return {"tensors_sent": 0}

    worker._router_replay_group = SimpleNamespace(send=send, close=lambda: closed.append(True))
    replay = asyncio.create_task(worker.send_router_replay())
    try:
        await asyncio.wait_for(started.wait(), 2)
        replay.cancel()
        close = asyncio.create_task(worker.close_router_replay())
        await asyncio.sleep(0)
        assert not close.done()
    finally:
        release.set()
        await asyncio.gather(replay, return_exceptions=True)
    assert (await asyncio.wait_for(close, 2))["status"] == "ok"
    assert closed == [True]


def test_nccl_init_keeps_a_host_tx_cache_and_its_entries(monkeypatch):
    groups = []
    monkeypatch.setattr(worker_module, "_clear_ray_blanked_cuda_visible_devices", lambda: False)
    monkeypatch.setattr(torch._C, "_cuda_getDeviceCount", lambda: 1, raising=False)
    monkeypatch.setattr(router_replay, "init_router_replay_group", lambda **kw: groups.append(kw) or "group")
    tx = RouterReplayCacheTX(device=torch.device("cpu"), max_bytes=1 << 20)
    tx.put("rr1:a", torch.ones(4, 2, 2, dtype=torch.uint8))
    worker = InferenceWorker.__ray_metadata__.modified_class()
    worker._router_replay_tx = tx
    worker._router_replay_tx_on_host = True
    worker._router_replay_staging_bytes = 1 << 23
    worker._router_replay_group = None

    result = asyncio.run(worker.init_router_replay("127.0.0.1", 1, rank=2, world_size=3))

    assert result["status"] == "ok"
    assert worker._router_replay_tx is tx and "rr1:a" in tx
    assert groups[0]["device"] == torch.device("cuda:0")
    assert groups[0]["staging_bytes"] == 1 << 23
    assert worker._router_replay_group == "group"


def test_router_replay_stop_token_sequence_normalization():
    assert _has_string_stop({"stop": ["</answer>"]}) is True
    assert _has_string_stop({"stop": [1, 2]}) is False

    assert _normalize_stop_token_sequences([[1, 2], {"token_ids": [3], "include_in_output": True}]) == [
        {"token_ids": [1, 2], "include_in_output": False},
        {"token_ids": [3], "include_in_output": True},
    ]
