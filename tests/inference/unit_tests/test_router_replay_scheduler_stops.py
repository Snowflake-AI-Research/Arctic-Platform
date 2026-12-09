import runpy
from copy import deepcopy
from types import SimpleNamespace

import pytest
from vllm.sampling_params import RepetitionDetectionParams
from vllm.v1.core.sched import scheduler, utils as sched_utils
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
        self.stop_token_ids_set = frozenset(stop_token_ids or ())  # read by vLLM 0.35's check_stop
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
    assert scheduler.check_stop is sched_utils.check_stop
    return scheduler.check_stop(request, max_model_len)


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


# Load the on-disk function even if a previous import installed the patch.
_VLLM_CHECK_STOP = runpy.run_path(sched_utils.__file__)["check_stop"]


@pytest.mark.parametrize("min_tokens", [0, 2, 3], ids=["no_min", "at_min", "below_min"])
@pytest.mark.parametrize(
    "max_model_len,max_tokens", [(32, 8), (12, 8), (32, 2)], ids=["below_caps", "at_model_cap", "at_output_cap"]
)
@pytest.mark.parametrize("detect_repetition", [False, True])
@pytest.mark.parametrize(
    "output_ids", [[5, 5], [5, 6], [5, 99], [5, 77], [29, 29]],
    ids=["repeat", "ordinary", "eos", "stop_id", "dss_sequence"],
)
def test_scheduler_stop_precedence(output_ids, detect_repetition, max_model_len, max_tokens, min_tokens):
    params = _SamplingParams(
        min_tokens=min_tokens,
        stop_token_ids=[77],
        repetition_detection=RepetitionDetectionParams(max_pattern_size=1, min_count=2) if detect_repetition else None,
        extra_args={"dss_stop_token_sequences": [[5, 99], [5, 77], [29, 29]]},
    )
    request = _Request(output_ids, params, num_tokens=12, max_tokens=max_tokens)
    if output_ids == [29, 29] and len(output_ids) >= min_tokens:
        expected = (True, RequestStatus.FINISHED_STOPPED, "dss_stop_token_sequence")
    else:
        reference = deepcopy(request)
        expected = (_VLLM_CHECK_STOP(reference, max_model_len), reference.status, reference.stop_reason)

    assert (_check_stop(request, max_model_len), request.status, request.stop_reason) == expected
