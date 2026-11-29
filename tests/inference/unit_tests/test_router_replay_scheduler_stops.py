import importlib.util
import itertools
from types import SimpleNamespace

import pytest
from vllm.sampling_params import RepetitionDetectionParams
from vllm.v1.core.sched import utils as sched_utils
from vllm.v1.request import RequestStatus

from arctic_platform.inference.vllm import patches


class _SamplingParams:
    def __init__(
        self,
        *,
        min_tokens=0,
        eos_token_id=99,
        stop_token_ids=None,
        extra_args=None,
        repetition_detection=None,
    ):
        self.min_tokens = min_tokens
        self.eos_token_id = eos_token_id
        self.stop_token_ids = stop_token_ids
        self.extra_args = extra_args or {}
        self.repetition_detection = repetition_detection


class _Request:
    pooling_params = None

    def __init__(self, output_token_ids, sampling_params, num_tokens=None, max_tokens=128):
        self.output_token_ids = list(output_token_ids)
        self.num_output_tokens = len(output_token_ids)
        self.num_tokens = num_tokens if num_tokens is not None else self.num_output_tokens
        self.max_tokens = max_tokens
        self.sampling_params = sampling_params
        self.status = None
        self.stop_reason = None


def _check_stop(request, max_model_len=1024):
    patches._patch_scheduler_check_stop()
    return sched_utils.check_stop(request, max_model_len)


def test_scheduler_visible_stop_token_sequence_matches_token_ids():
    request = _Request(
        [10, 510, 1773, 29],
        _SamplingParams(
            extra_args={
                "dss_stop_token_sequences": [
                    {"token_ids": [510, 1773, 29], "include_in_output": False}
                ]
            }
        ),
    )

    assert _check_stop(request) is True
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.stop_reason == "dss_stop_token_sequence"


def test_scheduler_visible_stop_token_sequence_accepts_legacy_ids():
    request = _Request(
        [10, 510, 8944, 29],
        _SamplingParams(
            extra_args={
                "dss_stop_token_sequences": [
                    {"text": "</answer>", "ids": [510, 8944, 29]}
                ]
            }
        ),
    )

    assert _check_stop(request) is True
    assert request.status == RequestStatus.FINISHED_STOPPED
    assert request.stop_reason == "</answer>"


def test_scheduler_visible_stop_token_sequence_waits_for_full_suffix():
    request = _Request(
        [10, 510, 1773],
        _SamplingParams(
            extra_args={
                "dss_stop_token_sequences": [
                    {"token_ids": [510, 1773, 29], "include_in_output": False}
                ]
            }
        ),
    )

    assert _check_stop(request) is False
    assert request.status is None


def test_scheduler_visible_stop_token_sequence_respects_min_tokens():
    request = _Request(
        [510, 1773, 29],
        _SamplingParams(
            min_tokens=4,
            extra_args={
                "dss_stop_token_sequences": [
                    {"token_ids": [510, 1773, 29], "include_in_output": False}
                ]
            },
        ),
    )

    assert _check_stop(request) is False
    assert request.status is None


def test_scheduler_visible_stop_preserves_eos_and_stop_token_ids():
    eos_request = _Request([1, 99], _SamplingParams(eos_token_id=99))
    token_request = _Request([1, 77], _SamplingParams(stop_token_ids=[77]))

    assert _check_stop(eos_request) is True
    assert eos_request.status == RequestStatus.FINISHED_STOPPED
    assert _check_stop(token_request) is True
    assert token_request.status == RequestStatus.FINISHED_STOPPED
    assert token_request.stop_reason == 77


def _load_vllm_check_stop():
    # A fresh copy of vLLM's module: the imported one is patched by the tests above.
    spec = importlib.util.spec_from_file_location("_vllm_sched_utils", sched_utils.__file__)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.check_stop


_VLLM_CHECK_STOP = _load_vllm_check_stop()
_MAX_MODEL_LEN = 1024
_LAST_TOKENS = {"ordinary": 5, "eos": 99, "stop_token_id": 77}
_MIN_TOKENS = {"min_tokens=0": (0, 4), "below_min_tokens": (8, 4), "at_min_tokens": (8, 8)}  # (min_tokens, outputs)
_LENGTHS = ("below_caps", "at_max_model_len", "at_max_tokens")
_DSS_STOP = [510, 1773, 29]


def _stop_request(last_token, min_state, length, repetition):
    min_tokens, num_outputs = _MIN_TOKENS[min_state]
    tail = _DSS_STOP if last_token == "dss_sequence" else [_LAST_TOKENS[last_token]]
    params = _SamplingParams(
        min_tokens=min_tokens,
        stop_token_ids=[77],
        extra_args={"dss_stop_token_sequences": [{"token_ids": _DSS_STOP, "text": "</answer>"}]},
        repetition_detection=RepetitionDetectionParams(max_pattern_size=1, min_count=2) if repetition else None,
    )
    return _Request(
        [5] * (num_outputs - len(tail)) + tail,
        params,
        num_tokens=_MAX_MODEL_LEN if length == "at_max_model_len" else 100 + num_outputs,
        max_tokens=num_outputs if length == "at_max_tokens" else 128,
    )


def _decision(check_stop, request):
    return check_stop(request, _MAX_MODEL_LEN), request.status, request.stop_reason


_STATES = list(itertools.product(_MIN_TOKENS, _LENGTHS))


@pytest.mark.parametrize("repetition", [False, True])
@pytest.mark.parametrize("min_state,length", _STATES)
@pytest.mark.parametrize("last_token", _LAST_TOKENS)
def test_check_stop_decides_like_vllm(last_token, min_state, length, repetition):
    expected = _decision(_VLLM_CHECK_STOP, _stop_request(last_token, min_state, length, repetition))

    assert _decision(_check_stop, _stop_request(last_token, min_state, length, repetition)) == expected


@pytest.mark.parametrize("min_state,length", _STATES)
def test_dss_stop_sequence_after_min_tokens_precedes_length_cap(min_state, length):
    # vLLM's own check_stop does not know DSS sequences; once min_tokens is reached they stop the request first.
    expected = _decision(_VLLM_CHECK_STOP, _stop_request("dss_sequence", min_state, length, False))
    if min_state != "below_min_tokens":
        expected = (True, RequestStatus.FINISHED_STOPPED, "</answer>")

    assert _decision(_check_stop, _stop_request("dss_sequence", min_state, length, False)) == expected
