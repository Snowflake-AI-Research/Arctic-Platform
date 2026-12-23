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
"""Cancel the Cortex job of a Harbor Hub run that could not cancel it itself.

    python -m recipes.rl.harbor_hub.cancel <job id> [--yes] [cortex_config=<connection JSON>]

A run cancels its job when it exits, on Ctrl-C or ``kill`` too; this is for a run
killed with ``kill -9`` or lost with its machine, whose job keeps its GPUs. The job
id is the one the run logged as ``created cortex job <id>``. Without ``--yes`` it
only shows the job's status and comment: Cortex schemas are shared, so check that
the comment is your run's before cancelling.
"""

from __future__ import annotations

import sys

import aiohttp

from arctic_platform.client.requests import cancel_job_request
from arctic_platform.client.requests import get_job_request
from arctic_platform.client.transports.cortex import CortexTransport
from recipes.rl.harbor_hub.train import cortex_connection

_FINISHED = ("failed", "done", "cancelled", "canceled", "terminated")


def main(args: list[str]) -> None:
    connection = next((a.split("=", 1)[1] for a in args if a.startswith("cortex_config=")), None)
    job_ids = [a for a in args if not a.startswith(("-", "cortex_config="))]
    if len(job_ids) != 1:
        raise SystemExit(__doc__)
    (job_id,) = job_ids
    transport = CortexTransport(cortex_connection(connection))
    try:
        try:
            job = transport.call(get_job_request(job_id))
        except aiohttp.ClientResponseError as exc:
            if exc.status == 404:
                raise SystemExit(f"No Cortex job {job_id} in this connection's schema.") from None
            raise
        print(f"Cortex job {job_id}: {job['status']}, comment {job.get('comment')!r}")
        if job["status"].lower() in _FINISHED:
            print("It has already ended; nothing to cancel.")
        elif "--yes" not in args:
            print(
                "Nothing cancelled. A run cancels its own job when it exits; cancel this one only if its run is gone "
                "and the comment is yours, with --yes."
            )
        else:
            transport.call(cancel_job_request(job_id))
            print("Cancelled.")
    finally:
        transport.shutdown()


if __name__ == "__main__":
    main(sys.argv[1:])
