# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""The eval harness rebuilds a worker only after a failure that leaves it unusable, and only for real out-of-memory."""

import pytest

from arctic_platform.sft.eval import __main__ as harness


class OutOfMemoryError(RuntimeError):
    pass


class RayTaskErrorLike(Exception):
    def __init__(self, cause):
        super().__init__(str(cause))
        self.cause = cause


def test_is_oom_for_the_error_itself():
    assert harness._is_oom(OutOfMemoryError("CUDA out of memory"))


def test_is_oom_through_a_ray_wrapper():
    assert harness._is_oom(RayTaskErrorLike(OutOfMemoryError("x")))


def test_is_oom_through_an_exception_chain():
    try:
        try:
            raise OutOfMemoryError("x")
        except OutOfMemoryError as inner:
            raise RuntimeError("wrapped") from inner
    except RuntimeError as outer:
        assert harness._is_oom(outer)


def test_is_oom_ignores_a_message_that_only_mentions_it():
    assert not harness._is_oom(RuntimeError("OutOfMemoryError: not a class"))


def test_is_oom_rejects_other_errors():
    assert not harness._is_oom(ValueError("bad shape"))


def test_step_loss_returns_the_average():
    assert harness._step_loss({"avg_loss": 1.5}) == 1.5


@pytest.mark.parametrize("out", [None, {}, {"avg_loss": None}, 3.0])
def test_step_loss_rejects_a_missing_loss(out):
    with pytest.raises(RuntimeError, match="no avg_loss"):
        harness._step_loss(out)


@pytest.mark.parametrize(
    "failure,rebuild",
    [(None, False), ("over_cap", False), ("non_finite_loss", False), ("gpu_oom", True), ("cuda_fault", True)],
)
def test_needs_worker_rebuild(failure, rebuild):
    assert harness._needs_worker_rebuild(failure) is rebuild
