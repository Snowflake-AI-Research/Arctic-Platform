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

"""Configure routers for best-effort replay."""

from __future__ import annotations


def enable_fresh_replay_routing(model) -> None:
    """Switch every MoE router to best-effort replay, or reject a model whose routers cannot route a fresh row.

    Best-effort replay marks rows with no capture as ``ROUTER_REPLAY_FRESH`` inside ``routed_experts``; a
    router that ignores ``routed_experts`` (``NemotronHRouter``) or gathers it unconditionally would silently
    drop or crash on those rows, so the job fails at init instead. Strict jobs never call this, so their
    routers keep the gather-only replay path.

    Fresh tokens pick experts by ``topk``, so a whole-block checkpoint recompute could pick different ones
    (``CheckpointError``) unless the self-replay wrapper (``ac_config.router_replay_recompute``) hands it the
    forward's choice; a checkpointed router without the wrapper is rejected too. Selective checkpointing
    never reruns the router, so it needs nothing.
    """
    from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import CheckpointWrapper

    routers = [router for module in model.modules() if (router := getattr(module, "router", None)) is not None]
    unsupported = sorted(
        {
            type(router).__name__
            for router in routers
            if not callable(getattr(router, "enable_fresh_replay_routing", None))
        }
    )
    if not routers:
        raise ValueError(
            "training_config.router_replay.mode='best_effort' requires a model with MoE routers that consume "
            "replayed routing; this model has none. Use router_replay.mode='strict'."
        )
    if unsupported:
        raise ValueError(
            "training_config.router_replay.mode='best_effort' requires MoE routers that route tokens "
            f"without replayed routing by their own gate; unsupported router(s): {unsupported}, or the installed "
            "Arctic Platform predates best-effort replay. Deploy a newer Arctic Platform or use "
            "router_replay.mode='strict'."
        )
    unreplayed = sorted(
        {
            type(router).__name__
            for wrapper in model.modules()
            if isinstance(wrapper, CheckpointWrapper)
            for module in wrapper.modules()
            # Only install_self_router_replay sets the marker, so an unwrapped router has no such attribute.
            if (router := getattr(module, "router", None)) is not None
            and not getattr(router, "_self_replay_wrapped", False)
        }
    )
    if unreplayed:
        raise ValueError(
            "training_config.router_replay.mode='best_effort' with whole-block activation checkpointing requires "
            "ac_config.router_replay_recompute=True, so fresh tokens keep their experts across the recompute; "
            f"checkpointed router(s) without it: {unreplayed}. Enable router_replay_recompute or use "
            "router_replay.mode='strict'."
        )
    for router in routers:
        router.enable_fresh_replay_routing()
