"""Router replay caches and NCCL collectives for DSS-internal router replay.

Public API
----------
- :class:`RouterReplayCacheTX`     — sampling-side, overwrite-on-put
- :class:`RouterReplayCacheRX`     — training-side, pop-on-read
- :class:`RouterReplayMissingError` — raised identically on every rank when
  the training side needs a sample_id no sampling rank holds, unless every
  receiver needing it opted into ``allow_missing``
- :class:`RouterReplayExchangeError` — reports a failed exchange or a
  staging round that exceeds the sender's reported device capacity

Layout mirrors :mod:`arctic_platform.inference.server.weight_sync`. Tensors live on
GPU and never leave the worker over HTTP; the cross-zone transport is the
two-collective NCCL protocol in :mod:`.all2all` (added in a later commit).
"""

from arctic_platform.inference.server.router_replay.all2all import (
    RouterReplayExchangeError,
    RouterReplayGroup,
    init_router_replay_group,
)
from arctic_platform.inference.server.router_replay.cache import (
    RouterReplayCacheRX,
    RouterReplayCacheTX,
    RouterReplayDuplicateError,
    RouterReplayMissingError,
)

__all__ = [
    "RouterReplayCacheRX",
    "RouterReplayCacheTX",
    "RouterReplayDuplicateError",
    "RouterReplayExchangeError",
    "RouterReplayGroup",
    "RouterReplayMissingError",
    "init_router_replay_group",
]
