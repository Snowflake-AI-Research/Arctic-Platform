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
"""Harbor RL training entrypoint on Cortex Training.

Select with ``trainer.override_entrypoint=harbor_rl.entrypoint``.
Uses :class:`arctic_platform.integrations.harbor.adapter.HarborTrialAdapter`
to run every rollout through Harbor's :class:`harbor.trial.trial.Trial`
against :class:`arctic_platform.integrations.harness.proxy.ChatCompletionsProxy`.
With ``HARBOR_ENV=hub``, :class:`arctic_platform.integrations.harbor.hub.HarborHubGenerator`
runs them on Harbor Hub instead.
"""

from __future__ import annotations

import asyncio
import functools
import json
import os
import sys
from pathlib import Path
from typing import Any

from harbor_rl.check import check_first_task
from harbor_rl.check import task_check_skipped
from harbor_rl.swe_smith_tasks import materialize_harbor_task_from_row
from openhands_localization import reward as localization_reward_module
from openhands_localization.config import validate_openhands_cfg
from openhands_localization.events import last_step_is_one_tool_call
from openhands_localization.trainer import openhands_trainer_cls

from arctic_platform.integrations.harbor.adapter import DEFAULT_HARBOR_ENV
from arctic_platform.integrations.harbor.adapter import HarborTrialAdapter
from arctic_platform.integrations.harbor.adapter import grade_harbor
from arctic_platform.integrations.harbor.adapter import require_driver_resident_agent
from arctic_platform.integrations.harbor.adapter import resolve_env
from arctic_platform.integrations.harbor.hub import DEFAULT_HUB_AGENT
from arctic_platform.integrations.harbor.hub import HUB_ENV
from arctic_platform.integrations.harbor.hub import HarborHubGenerator
from arctic_platform.integrations.harbor.hub import HubError
from arctic_platform.integrations.harbor.hub import HubSettings
from arctic_platform.integrations.harbor.hub import hub_api_key
from arctic_platform.integrations.harbor.hub import preflight
from arctic_platform.integrations.harness.generator import Grade
from arctic_platform.integrations.harness.generator import HarnessGenerator
from arctic_platform.integrations.harness.proxy import ChatCompletionsProxy

DEFAULT_HARBOR_AGENT = "harbor_rl.agent:OpenHandsHarborAgent"
_ERROR_DETAIL = dict(file_reward=0.0, module_reward=0.0, entity_reward=0.0, reward=0.0)


def harbor_env_kwargs() -> dict[str, Any]:
    """``HARBOR_ENV_KWARGS`` (a JSON object), passed to the Harbor environment like ``harbor run --ek``."""
    raw = os.environ.get("HARBOR_ENV_KWARGS", "").strip()
    if not raw:
        return {}
    kwargs = json.loads(raw)
    if not isinstance(kwargs, dict):
        raise ValueError(f"HARBOR_ENV_KWARGS must be a JSON object, got {raw!r}")
    return kwargs


def harbor_verifier_env() -> dict[str, str]:
    """``HARBOR_VERIFIER_ENV`` (a JSON object of strings), added to every task's verifier env like ``harbor run --ve``."""
    raw = os.environ.get("HARBOR_VERIFIER_ENV", "").strip()
    if not raw:
        return {}
    env = json.loads(raw)
    if not isinstance(env, dict) or not all(isinstance(k, str) and isinstance(v, str) for k, v in env.items()):
        raise ValueError("HARBOR_VERIFIER_ENV must be a JSON object of strings")
    return env


def chat_template_kwargs() -> dict[str, Any]:
    """``HARBOR_CHAT_TEMPLATE_KWARGS`` (a JSON object), the chat template arguments for agents that don't send any."""
    raw = os.environ.get("HARBOR_CHAT_TEMPLATE_KWARGS", "").strip()
    if not raw:
        return {}
    kwargs = json.loads(raw)
    if not isinstance(kwargs, dict):
        raise ValueError(f"HARBOR_CHAT_TEMPLATE_KWARGS must be a JSON object, got {raw!r}")
    return kwargs


def hub_mode() -> bool:
    return (os.environ.get("HARBOR_ENV") or DEFAULT_HARBOR_ENV).strip().lower() == HUB_ENV


def hub_settings(cfg: Any) -> HubSettings:
    return HubSettings(
        model_name=cfg.trainer.policy.model.path,
        organization=os.environ.get("HARBOR_HUB_ORG") or None,
        agent=os.environ.get("HARBOR_AGENT") or DEFAULT_HUB_AGENT,
        max_turns=int(cfg.generator.max_turns),
        agent_timeout_multiplier=_positive_env("HARBOR_AGENT_TIMEOUT_MULTIPLIER", float),
        max_concurrent_rollouts=_positive_env("HARBOR_MAX_CONCURRENT_ROLLOUTS", int),
    )


def _positive_env(name: str, kind: type) -> Any:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return None
    value = kind(raw)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def _prepare_task_fn() -> Any:
    return functools.partial(materialize_harbor_task_from_row, reward_file=Path(localization_reward_module.__file__))


def _max_model_len(cfg: Any) -> int:
    arctic = cfg.trainer.arctic_rl
    if arctic.vllm_max_model_len is not None:
        return int(arctic.vllm_max_model_len)
    return int(cfg.trainer.max_prompt_length + cfg.generator.sampling_params.max_generate_length)


def _experiment_cls():
    from integrations.arctic_rl.entrypoint import ArcticRLExp

    from arctic_platform.integrations._cortex_dispatch import create_cortex_client

    trainer_cls = openhands_trainer_cls()

    class _Experiment(ArcticRLExp):
        def make_generate_fn(self):
            reconnect = self.arctic_client.reconnect_config()

            async def generate(prompt_ids, sampling_params, routing_key):
                client = getattr(generate, "_client", None)
                if client is None:
                    client = await asyncio.to_thread(create_cortex_client, reconnect)
                    generate._client = client
                results = await client.generate(
                    prompts=[list(prompt_ids)],
                    sampling_params=sampling_params,
                    routing_key=routing_key,
                )
                return results[0]

            return generate

        def get_generator(self, cfg, tokenizer, inference_engine_client):
            max_model_len = _max_model_len(cfg)
            self.sampling_proxy = ChatCompletionsProxy(
                generate_fn=self.make_generate_fn(),
                tokenizer=tokenizer,
                model_name=cfg.trainer.policy.model.path,
                max_model_len=max_model_len,
                default_max_tokens=cfg.generator.sampling_params.max_generate_length,
                template_kwargs=chat_template_kwargs(),
            )
            self.sampling_proxy.start()
            if hub_mode():
                self.hub_generator = HarborHubGenerator(
                    tokenizer,
                    self.sampling_proxy,
                    str(Path(cfg.trainer.ckpt_path) / "trajectories"),
                    hub_settings(cfg),
                    step_wise=bool(cfg.generator.step_wise_trajectories),
                )
                self.hub_generator.start()
                return self.hub_generator
            model_name = cfg.trainer.policy.model.path
            max_turns = int(cfg.generator.max_turns)
            workspace = os.environ.get("OPENHANDS_WORKSPACE", "/tmp/testbed")
            harbor_agent = os.environ.get("HARBOR_AGENT", DEFAULT_HARBOR_AGENT)
            harbor_env = resolve_env(os.environ.get("HARBOR_ENV") or DEFAULT_HARBOR_ENV)
            skill_env = os.environ.get("HARBOR_SKILL", "")
            skills = [s.strip() for s in skill_env.split(":") if s.strip()] if skill_env else []

            adapter = HarborTrialAdapter(
                "openai/" + model_name,
                agent=harbor_agent,
                env=harbor_env,
                trials_root=workspace,
                max_turns=max_turns,
                skills=skills,
                env_kwargs=harbor_env_kwargs(),
                verifier_env=harbor_verifier_env(),
                prepare_task_fn=_prepare_task_fn(),
            )
            self.harbor_adapter = adapter

            def grader(episodes, artifacts, request):
                grade = grade_harbor(episodes, artifacts, request, error_detail=_ERROR_DETAIL)
                is_loc = "file_reward" in grade.reward_detail
                if is_loc and grade.reward > 0 and len(episodes) > 0:
                    last_ids = list(episodes[-1].response_token_ids)
                    last_text = tokenizer.decode(last_ids, skip_special_tokens=False)
                    if not last_step_is_one_tool_call(last_text):
                        return Grade(reward=0.0, reward_detail=dict(_ERROR_DETAIL), exhausted=False)
                if is_loc and grade.reward == 0.0 and len(episodes) >= max_turns and artifacts.get("exhausted"):
                    return Grade(reward=0.0, reward_detail=dict(_ERROR_DETAIL), exhausted=True)
                return grade

            return HarnessGenerator(
                tokenizer=tokenizer,
                proxy=self.sampling_proxy,
                traj_dir=str(Path(cfg.trainer.ckpt_path) / "trajectories"),
                adapter=adapter,
                grader=grader,
                error_detail=_ERROR_DETAIL,
                step_wise=bool(cfg.generator.step_wise_trajectories),
            )

        def get_trainer(
            self, cfg, tracker, tokenizer, train_dataset, eval_dataset, inference_engine_client, generator, colocate_pg
        ):
            return trainer_cls(
                cfg=cfg,
                tracker=tracker,
                tokenizer=tokenizer,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                inference_engine_client=inference_engine_client,
                generator=generator,
                colocate_pg=colocate_pg,
                arctic_client=self.arctic_client,
            )

    return _Experiment


def _run_remote(remote_cfg: Any, reconnect_config: Any) -> None:
    from arctic_platform.integrations.skyrl.entrypoint import patch_upstream

    patch_upstream()
    experiment = _experiment_cls()(remote_cfg, reconnect_config=reconnect_config)
    try:
        experiment.run()
    finally:
        # Ray raises SystemExit on SIGTERM, so this also runs when the job is stopped.
        # The adapter closes first: its rollouts are the proxy's only clients.
        adapter = getattr(experiment, "harbor_adapter", None) or getattr(experiment, "hub_generator", None)
        proxy = getattr(experiment, "sampling_proxy", None)
        try:
            if adapter is not None:
                adapter.close()
        finally:
            if proxy is not None:
                proxy.stop()


def _require_source_checkout() -> None:
    from arctic_platform.integrations.skyrl.entrypoint import launch_driver

    root = os.environ.get("AP_ROOT")
    if not root:
        return
    loaded = Path(launch_driver.__code__.co_filename).resolve()
    expected = Path(root).resolve()
    if not loaded.is_relative_to(expected):
        raise SystemExit(
            f"ERROR: launch_driver loaded from {loaded}, not from {expected}. A cached wheel is hiding the checkout."
        )


def check_harbor_env() -> None:
    """Fail on the driver, before any GPUs are provisioned, if ``HARBOR_ENV`` can't run tasks."""
    if hub_mode():
        check_hub_env()
        return
    from harbor.environments.factory import EnvironmentFactory
    from harbor.models.environment_type import EnvironmentType

    from arctic_platform.integrations.harbor.adapter import HOST_HARBOR_ENV
    from arctic_platform.integrations.harbor.adapter import SNOWFLAKE_HARBOR_ENV
    from arctic_platform.integrations.harbor.env import ALLOW_HOST_EXEC_VAR
    from arctic_platform.integrations.harbor.env import host_exec_allowed

    env = resolve_env(os.environ.get("HARBOR_ENV") or DEFAULT_HARBOR_ENV)
    kwargs = harbor_env_kwargs()
    if env == SNOWFLAKE_HARBOR_ENV and not any(kwargs.get(k) for k in ("image_repo", "prebuilt_image", "base_image")):
        raise SystemExit(
            "ERROR: HARBOR_ENV=snowflake needs to know which image tasks run on. To replay each task's Dockerfile\n"
            "       on the sandbox catalog image, set\n        "
            ' HARBOR_ENV_KWARGS=\'{"base_image": "sandbox-base", "connection": "MY_CONN", "role": "MY_ROLE"}\''
        )
    if env == HOST_HARBOR_ENV and not host_exec_allowed(kwargs.get("allow_host_exec")):
        raise SystemExit(
            "ERROR: HARBOR_ENV=host runs task and agent commands on this machine without isolation.\n"
            f"       Use a sandbox, or set {ALLOW_HOST_EXEC_VAR}=1 if every task is trusted."
        )
    try:
        require_driver_resident_agent(os.environ.get("HARBOR_AGENT", DEFAULT_HARBOR_AGENT))
    except ValueError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
    # Rollouts build Trials directly, which skips the preflight `harbor run` does.
    if env == SNOWFLAKE_HARBOR_ENV:
        from arctic_platform.integrations.harbor.snowflake_sandbox.environment import SnowflakeSandboxEnvironment

        SnowflakeSandboxEnvironment.preflight(**kwargs)
    elif ":" in env:
        EnvironmentFactory.run_preflight(None, import_path=env)
    else:
        EnvironmentFactory.run_preflight(EnvironmentType(env))


_LOCAL_ONLY_SETTINGS = dict(
    HARBOR_ENV_KWARGS="Harbor Hub picks the sandbox for each rollout",
    HARBOR_SKILL="skills are installed into the driver-side agent, which Harbor Hub does not run",
    HARBOR_VERIFIER_ENV="Harbor Hub verifiers read task secrets; add them with `harbor hub secrets add`",
)


def check_hub_env() -> None:
    set_here = [name for name in _LOCAL_ONLY_SETTINGS if os.environ.get(name, "").strip()]
    if set_here:
        reasons = "\n".join(f"       {name}: {_LOCAL_ONLY_SETTINGS[name]}" for name in set_here)
        raise SystemExit(f"ERROR: HARBOR_ENV=hub doesn't use {', '.join(set_here)}. Unset them:\n{reasons}")
    try:
        hub_api_key()
        HubSettings(model_name="check", agent=os.environ.get("HARBOR_AGENT") or DEFAULT_HUB_AGENT)
    except HubError as exc:
        raise SystemExit(f"ERROR: {exc}") from exc


def _hub_tasks(files: list[str]) -> list[tuple[str, str | None]]:
    import pyarrow.parquet as pq

    tasks: dict[tuple[str, str | None], None] = {}
    for path in files:
        table = pq.read_table(path)
        if "harbor_hub_task" not in table.column_names:
            raise SystemExit(
                f"ERROR: {path} names no Harbor Hub tasks. Rebuild it with prepare_data.py from tasks downloaded\n"
                "       from the Harbor registry (their task.toml has a [task] name), or with --hub-dataset."
            )
        refs = table.column("harbor_hub_ref").to_pylist() if "harbor_hub_ref" in table.column_names else None
        for index, task in enumerate(table.column("harbor_hub_task").to_pylist()):
            if not task:
                raise SystemExit(f"ERROR: row {index} of {path} is not a published Harbor task, so Hub can't run it.")
            tasks[(task, refs[index] if refs else None)] = None
    return list(tasks)


def _require_local_tasks(train_file: str) -> None:
    import pyarrow.parquet as pq

    rows = pq.read_table(train_file).slice(0, 1).to_pylist()
    if rows and not rows[0].get("harbor_task_dir") and rows[0].get("harbor_hub_task"):
        raise SystemExit(
            f"ERROR: {train_file} came from --hub-dataset and has no local task directories, so only HARBOR_ENV=hub\n"
            f"       can run it. To use {os.environ.get('HARBOR_ENV') or DEFAULT_HARBOR_ENV}, download the tasks with "
            "`harbor download <dataset>` and set TRAIN_HARBOR_TASKS."
        )


def main() -> None:
    from integrations.arctic_rl.config import ArcticRLTrainerConfig
    from integrations.arctic_rl.config import ArcticSkyRLConfig
    from skyrl.train.utils import validate_cfg

    from arctic_platform.integrations.skyrl.entrypoint import launch_driver

    _require_source_checkout()
    check_harbor_env()

    argv = [arg for arg in sys.argv[1:] if not arg.startswith("trainer.override_entrypoint=")]
    cfg = ArcticSkyRLConfig.from_cli_overrides(argv)
    if cfg.trainer.arctic_rl is None:
        cfg.trainer.arctic_rl = ArcticRLTrainerConfig()
    validate_openhands_cfg(cfg)
    validate_cfg(cfg)
    if hub_mode():
        tasks = _hub_tasks([*cfg.data.train_data, *cfg.data.val_data])
        if not task_check_skipped():
            print(f"Checking that Harbor Hub accepts this run's {len(tasks)} tasks before provisioning GPUs ...")
            try:
                print(asyncio.run(preflight(hub_settings(cfg), tasks, int(cfg.generator.n_samples_per_prompt))))
            except HubError as exc:
                raise SystemExit(f"ERROR: {exc}\n       Fix that, or set HARBOR_SKIP_TASK_CHECK=1 to skip this check.")
    else:
        _require_local_tasks(cfg.data.train_data[0])
        if not task_check_skipped():
            check_first_task(
                cfg.data.train_data[0],
                env=resolve_env(os.environ.get("HARBOR_ENV") or DEFAULT_HARBOR_ENV),
                env_kwargs=harbor_env_kwargs(),
                verifier_env=harbor_verifier_env(),
                rollouts=int(cfg.trainer.train_batch_size) * int(cfg.generator.n_samples_per_prompt),
                prepare_task_fn=_prepare_task_fn(),
            )
    launch_driver(
        cfg,
        _run_remote,
        num_cpus=0,
        env_prefixes=("ARCTIC_", "WANDB_", "GIT_", "OPENHANDS_", "HARBOR_"),
    )


if __name__ == "__main__":
    main()
