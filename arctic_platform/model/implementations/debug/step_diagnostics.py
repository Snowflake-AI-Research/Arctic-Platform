# Copyright 2025 Snowflake Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Capture ZeRO gradient evidence after its skip decision and before it clears buffers."""

import logging
from dataclasses import asdict
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class StepSkip:
    skip_reason: str = "deepspeed_step_not_applied"
    non_finite_gradient_rank: int | None = None
    non_finite_gradient_parameter: str | None = None

    def metrics(self) -> dict[str, str | int | None]:
        return asdict(self)


class StepSkipDiagnostics:
    def __init__(self, engine, rank: int):
        self.skipped = StepSkip()
        if engine.zero_optimization_stage() not in (1, 2):
            return
        optimizer = engine.optimizer
        # Diagnostics must never stop training: a DeepSpeed without these 0.19.9 internals reports the layout unsupported.
        internals = (
            "cpu_offload",
            "_update_scale",
            "_has_inf_or_nan",
            "params_in_partition",
            "averaged_gradients",
            "param_names",
        )
        if not all(hasattr(optimizer, name) for name in internals) or optimizer.cpu_offload:
            return
        update_scale = optimizer._update_scale

        def capture_before_clear(overflow: bool):
            if overflow:
                try:
                    self.skipped = StepSkip(skip_reason="no_local_non_finite_gradient")
                    for group, partition in enumerate(optimizer.params_in_partition):
                        parameters = iter(partition)
                        for gradient in optimizer.averaged_gradients[group]:
                            # Compact ZeRO partitions can insert padding between parameter fragments.
                            parameter = None if getattr(gradient, "_zero_padding", False) else next(parameters, None)
                            if gradient is not None and optimizer._has_inf_or_nan(gradient):
                                self.skipped = StepSkip(
                                    skip_reason="non_finite_gradient",
                                    non_finite_gradient_rank=rank,
                                    non_finite_gradient_parameter=(
                                        optimizer.param_names[parameter] if parameter is not None else None
                                    ),
                                )
                                break
                        else:
                            continue
                        break
                except Exception:
                    self.skipped = StepSkip()
                    logger.warning("Could not inspect DeepSpeed overflow gradients", exc_info=True)
            return update_scale(overflow)

        # DeepSpeed 0.19.9 calls this after both overflow checks, before freeing averaged_gradients.
        optimizer._update_scale = capture_before_clear

    def take(self) -> dict[str, str | int | None]:
        skipped = self.skipped
        self.skipped = StepSkip()
        return skipped.metrics()


def step_skip_metrics(results: list[dict]) -> dict[str, str | int | None]:
    """Select the first observing rank, not the unknowable pre-reduction source rank."""
    if results[0]["update_successful"]:
        return {}
    for result in results:
        if result["skip_reason"] == "non_finite_gradient":
            return {key: result[key] for key in StepSkip.__dataclass_fields__}
    if any(result["skip_reason"] == "deepspeed_step_not_applied" for result in results):
        return StepSkip().metrics()
    return StepSkip(skip_reason="non_finite_norm").metrics()
