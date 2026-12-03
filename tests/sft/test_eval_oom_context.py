# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
"""An out-of-memory error that was only being handled when an unrelated error was raised is not that error's cause."""

from arctic_platform.sft.eval import __main__ as harness


class OutOfMemoryError(RuntimeError):
    pass


def test_is_oom_ignores_an_oom_that_was_only_being_handled():
    try:
        raise OutOfMemoryError("x")
    except OutOfMemoryError:
        try:
            raise ValueError("unrelated")
        except ValueError as unrelated:
            assert not harness._is_oom(unrelated)
