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

"""What the Cortex worker and the teacher proxies share: the Arctic client config of a
Cortex job, and the request tracking that keeps an idle job from being reaped."""

import asyncio
import os
import time
from collections.abc import AsyncIterator
from collections.abc import Awaitable
from collections.abc import Callable
from contextlib import asynccontextmanager

from arctic_platform.client import ArcticClientConfig
from arctic_platform.client import CortexConfig as ArcticCortexConfig

from .config import CortexConfig
from .jobs import sub_job_id

KEEPALIVE_MAX_FAILURES = 3
KEEPALIVE_RETRY_S = 60.0


def arctic_client_config(
    cortex: CortexConfig,
    *,
    job_id: str,
    model_name: str,
    max_seq_len: int,
    training_gpus: int = 0,
    sampling_gpus: int,
    sampling_index: int = 0,
) -> ArcticClientConfig:
    """Attach to the sub-jobs of ``job_id`` that get GPUs here (a job type with 0 GPUs is left out):
    its training sub-job and its sampling sub-job ``sampling_index``."""
    connection = cortex.connection
    return ArcticClientConfig(
        model_name=model_name,
        max_seq_len=max_seq_len,
        training_gpus=training_gpus,
        sampling_gpus=sampling_gpus,
        backend=ArcticCortexConfig(
            host=connection.host,
            database=connection.database,
            schema_=connection.schema_name,
            endpoint=connection.endpoint,
            pat=os.environ[connection.pat_env_var],
            max_retries=connection.max_retries,
            # The per-request / poll / job-ready timeouts live on the backend config.
            request_timeout=cortex.request_timeout,
            poll_timeout=cortex.poll_timeout,
            job_ready_timeout=cortex.job_ready_timeout,
        ),
        training_job_id=sub_job_id(job_id, "training") if training_gpus > 0 else None,
        sampling_job_id=sub_job_id(job_id, "sampling", sampling_index) if sampling_gpus > 0 else None,
    )


class CortexActivity:
    """Requests in flight on a Cortex job, and the time since the last one ended."""

    def __init__(self) -> None:
        self.requests_in_flight = 0
        self.last_request = time.monotonic()

    @asynccontextmanager
    async def request(self) -> AsyncIterator[None]:
        self.requests_in_flight += 1
        try:
            yield
        finally:
            self.requests_in_flight -= 1
            self.last_request = time.monotonic()

    def idle_seconds(self) -> float:
        return 0.0 if self.requests_in_flight else time.monotonic() - self.last_request

    async def keepalive(self, interval: float, ping: Callable[[], Awaitable[object]], logger) -> None:
        """Cortex reaps a job that sees no request on any of its sub-jobs (polling an in-flight one
        counts) for its idle timeout. Real traffic keeps the job busy; when it pauses, ``ping``
        (a one-token generation) does. Repeated failures end the run instead of letting it stall."""
        failures = 0
        while True:
            await asyncio.sleep(max(1.0, interval - self.idle_seconds()))
            idle = self.idle_seconds()
            if idle < interval:
                continue
            try:
                await ping()
            except Exception as error:
                failures += 1
                logger.warning(f"Cortex keepalive failed ({failures}/{KEEPALIVE_MAX_FAILURES}): {error!r}")
                if failures >= KEEPALIVE_MAX_FAILURES:
                    raise
                await asyncio.sleep(KEEPALIVE_RETRY_S)
                continue
            failures = 0
            logger.info(f"Cortex keepalive after {idle:.0f}s without a request")
