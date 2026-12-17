#!/bin/bash
# Harbor RL post-training on Cortex Training. CPU driver, 4 train + 4 sample GPUs.
#
# Only two task inputs are needed:
#   1. TRAIN_HARBOR_TASKS=/path/to/train_harbor_tasks
#   2. EVAL_HARBOR_TASKS=/path/to/eval_harbor_tasks  (defaults to TRAIN_HARBOR_TASKS)
# plus where the tasks run:
#   - HARBOR_ENV=snowflake (default; Snowflake Cortex Sandboxes), or host, which runs tasks on
#     this machine and also needs HARBOR_ALLOW_HOST_EXEC=1
#   - HARBOR_ENV_KWARGS='{"base_image": "sandbox-base", "connection": "MY_CONN", "role": "MY_ROLE"}'
#     (a JSON object passed to the environment, like `harbor run --ek`; see README.md)
#   - or HARBOR_ENV=hub: Harbor Hub runs the sandboxes and the agent. Needs HARBOR_API_KEY; takes
#     published tasks from TRAIN_HARBOR_TASKS, or HARBOR_HUB_DATASET=org/name instead of task
#     directories, and HARBOR_HUB_ORG=<organization> (default: your personal workspace)
# and optionally:
#   - HARBOR_SKILL=/path/to/skill_or_skills_dir
#   - HARBOR_VERIFIER_ENV='{"KEY": "value or ${VAR}"}' (added to every task's verifier env, like `harbor run --ve`)
#   - HARBOR_AGENT=harbor_rl.agent:OpenHandsHarborAgent (or your own driver-side Harbor BaseAgent; installed agents are refused)
#     With HARBOR_ENV=hub: a Harbor Hub agent name, default pi

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AP_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
LOCALIZATION_DIR="${AP_ROOT}/recipes/rl/openhands/code_localization"
# Sampling runs on Cortex, so the driver needs [sft] rather than [rl], whose
# in-tree sampler (vLLM, kvcached) only builds where torch is preinstalled.
ARCTIC_PLATFORM_SPEC="${ARCTIC_PLATFORM_SPEC:-${AP_ROOT}[sft,cortex,harbor]}"
OPENHANDS_REV="${OPENHANDS_REV:-85ecfd9333d2d2cc4404dd460fd38868d9b978e2}"
OPENHANDS_SPEC="openhands-sdk @ git+https://github.com/OpenHands/software-agent-sdk.git@${OPENHANDS_REV}#subdirectory=openhands-sdk"
OPENHANDS_TOOLS_SPEC="openhands-tools @ git+https://github.com/OpenHands/software-agent-sdk.git@${OPENHANDS_REV}#subdirectory=openhands-tools"
OPENHANDS_WORKSPACE_SPEC="openhands-workspace @ git+https://github.com/OpenHands/software-agent-sdk.git@${OPENHANDS_REV}#subdirectory=openhands-workspace"

if ! command -v uv >/dev/null 2>&1; then
    echo "ERROR: uv not found. Install it with:" >&2
    echo "         curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    exit 1
fi

if [[ -z "${SKYRL_HOME:-}" || ! -d "${SKYRL_HOME}/integrations/arctic_rl" ]]; then
    echo "ERROR: SKYRL_HOME is unset or does not contain integrations/arctic_rl/." >&2
    echo "       Clone https://github.com/NovaSky-AI/SkyRL at skyrl-v0.3.0 and export SKYRL_HOME." >&2
    exit 1
fi

HARBOR_ENV="${HARBOR_ENV:-snowflake}"
if [[ "${HARBOR_ENV}" == "hub" ]]; then
    HARBOR_AGENT="${HARBOR_AGENT:-pi}"
    if [[ -z "${HARBOR_API_KEY:-}" ]]; then
        echo "ERROR: HARBOR_ENV=hub needs HARBOR_API_KEY, a Harbor Hub API key (sk-harbor-...)." >&2
        echo "       Create one at https://hub.harborframework.com." >&2
        exit 1
    fi
elif [[ -n "${HARBOR_HUB_DATASET:-}" ]]; then
    echo "ERROR: HARBOR_HUB_DATASET needs HARBOR_ENV=hub. To run its tasks on ${HARBOR_ENV}, download them" >&2
    echo "       with \`harbor download ${HARBOR_HUB_DATASET}\` and set TRAIN_HARBOR_TASKS." >&2
    exit 1
fi
HARBOR_AGENT="${HARBOR_AGENT:-harbor_rl.agent:OpenHandsHarborAgent}"

TRAIN_HARBOR_TASKS="${TRAIN_HARBOR_TASKS:-${HARBOR_TASKS_DIR:-}}"
EVAL_HARBOR_TASKS="${EVAL_HARBOR_TASKS:-${TRAIN_HARBOR_TASKS:-}}"
DATA_DIR="${DATA_DIR:-${HOME}/data/harbor-rl}"

if [[ -n "${HARBOR_HUB_DATASET:-}" ]]; then
    uv run "${SCRIPT_DIR}/prepare_data.py" \
        --hub-dataset "${HARBOR_HUB_DATASET}" \
        ${HARBOR_HUB_EVAL_DATASET:+--hub-eval-dataset "${HARBOR_HUB_EVAL_DATASET}"} \
        ${HARBOR_NUM_EVAL_TASKS:+--hub-num-eval-tasks "${HARBOR_NUM_EVAL_TASKS}"} \
        ${HARBOR_NUM_TRAIN_TASKS:+--hub-num-train-tasks "${HARBOR_NUM_TRAIN_TASKS}"} \
        ${HARBOR_TASKS:+--tasks "${HARBOR_TASKS}"} \
        ${HARBOR_REPEAT:+--repeat "${HARBOR_REPEAT}"} \
        --out "${DATA_DIR}"
elif [[ -n "${TRAIN_HARBOR_TASKS}" ]]; then
    PYTHONPATH="${AP_ROOT}:${SCRIPT_DIR}:${LOCALIZATION_DIR}${PYTHONPATH:+:${PYTHONPATH}}" \
    uv run "${SCRIPT_DIR}/prepare_data.py" \
        --train-tasks-dir "${TRAIN_HARBOR_TASKS}" \
        --eval-tasks-dir "${EVAL_HARBOR_TASKS}" \
        ${HARBOR_TASKS:+--tasks "${HARBOR_TASKS}"} \
        ${HARBOR_REPEAT:+--repeat "${HARBOR_REPEAT}"} \
        --out "${DATA_DIR}"
fi

TRAIN_FILES="${DATA_DIR}/train.parquet"
VAL_FILES="${DATA_DIR}/validation.parquet"
if [[ ! -f "${TRAIN_FILES}" || ! -f "${VAL_FILES}" ]]; then
    echo "ERROR: Harbor parquets not found under ${DATA_DIR}." >&2
    echo "       Set TRAIN_HARBOR_TASKS=/path/to/train_tasks and EVAL_HARBOR_TASKS=/path/to/eval_tasks" >&2
    echo "       (or, with HARBOR_ENV=hub, HARBOR_HUB_DATASET=terminal-bench/terminal-bench-2)" >&2
    echo "       or run: uv run recipes/rl/harbor/prepare_data.py --train-tasks-dir <DIR> --eval-tasks-dir <DIR> --out ${DATA_DIR}" >&2
    exit 1
fi

MODEL="${MODEL:-Qwen/Qwen3.5-4B}"
NUM_TRAIN_GPUS="${NUM_TRAIN_GPUS:-4}"
NUM_SAMPLING_ENGINES="${NUM_SAMPLING_ENGINES:-4}"
SAMPLING_TP="${SAMPLING_TP:-1}"
# 0 trains the full weights; a rank trains a LoRA adapter, which Cortex also serves for sampling.
# LORA_TARGET_MODULES is all-linear, a pattern, or comma-separated names; some Cortex models take only names
# (Qwen/Qwen3.6-35B-A3B: q_proj,k_proj,v_proj,o_proj).
LORA_RANK="${LORA_RANK:-0}"
LORA_ALPHA="${LORA_ALPHA:-32}"
LORA_TARGET_MODULES="${LORA_TARGET_MODULES:-all-linear}"
BATCH_SIZE="${BATCH_SIZE:-8}"
N_ROLLOUTS="${N_ROLLOUTS:-8}"
MAX_TURNS="${MAX_TURNS:-10}"
MAX_GENERATE_LENGTH="${MAX_GENERATE_LENGTH:-8192}"
MAX_CONTEXT_LENGTH="${MAX_CONTEXT_LENGTH:-32768}"
LR="${LR:-1.0e-6}"
# A run ends after EPOCHS passes over the training tasks even if max_training_steps is higher.
EPOCHS="${EPOCHS:-1}"
LOGGER="${LOGGER:-console}"
RUN_NAME="${RUN_NAME:-qwen35-4b-harbor-rl}"
CKPT_DIR="${CKPT_DIR:-${HOME}/checkpoints/${RUN_NAME}}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-3600}"
# The Cortex training image ships FlashAttention 3 (Hopper, e.g. H200), not
# SkyRL's default FA2. Set flash_attention_2 or sdpa for other GPUs.
ATTN_IMPLEMENTATION="${ATTN_IMPLEMENTATION:-flash_attention_3}"
WEIGHT_SYNC_BACKEND="${WEIGHT_SYNC_BACKEND:-nccl}"
mkdir -p "${CKPT_DIR}"

# Cortex returns a logprob and an entropy per token, about 18 bytes, and caps
# a response at 128 MiB. It reports an overrun only after provisioning the GPUs
# and running a full step, so check here. 8 x 8 sequences at 32768 tokens is
# about 38 MiB.
_CAP_BYTES=134217728
_SEQS=$(( BATCH_SIZE * N_ROLLOUTS ))
_EST=$(( _SEQS * MAX_CONTEXT_LENGTH * 18 ))
if (( _EST > _CAP_BYTES )); then
    echo "ERROR: ${_SEQS} sequences x ${MAX_CONTEXT_LENGTH} tokens can exceed Cortex's 128 MiB response cap." >&2
    exit 1
fi

if ! _CORTEX_TARGET="$(uv run --isolated --no-project --with "${AP_ROOT}[cortex]" -- python - <<'PY'
import sys

from pydantic import ValidationError

from arctic_platform.client import CortexConfig

try:
    cfg = CortexConfig()
except ValidationError:
    sys.exit(
        "ERROR: no Cortex connection. Export ARCTIC_CORTEX_HOST, _DATABASE, _SCHEMA, and _PAT\n"
        "       (the host, database, schema, and pat from your cortex-training config JSON)."
    )
print(cfg.base_url or f"{cfg.host} {cfg.database}.{cfg.schema_}")
PY
)"; then
    exit 1
fi
echo "Cortex target: ${_CORTEX_TARGET}"

export AP_ROOT
export PYTHONPATH="${AP_ROOT}:${SCRIPT_DIR}:${LOCALIZATION_DIR}:${SKYRL_HOME}${PYTHONPATH:+:${PYTHONPATH}}"
export PYTHONUNBUFFERED=1
export HYDRA_FULL_ERROR=1
export RAY_DEDUP_LOGS=0
export RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
export HF_HOME="${HF_HOME:-${HOME}/.cache/huggingface}"
export OPENHANDS_WORKSPACE="${OPENHANDS_WORKSPACE:-/tmp/testbed}"
export HARBOR_AGENT
export HARBOR_ENV
export HARBOR_ENV_KWARGS="${HARBOR_ENV_KWARGS:-}"
export HARBOR_VERIFIER_ENV="${HARBOR_VERIFIER_ENV:-}"
export HARBOR_SKILL="${HARBOR_SKILL:-}"
export ARCTIC_CORTEX_JOB_COMMENT="${ARCTIC_CORTEX_JOB_COMMENT:-harbor rl ${HARBOR_ENV} ${MODEL} ${NUM_TRAIN_GPUS}+${NUM_SAMPLING_ENGINES}}"

# run_engines_locally=false requires one external_server_url per engine. These
# are placeholders: generation goes through the Cortex client, which never
# dials them.
ENGINE_URLS="$(printf 'http://cortex-managed,%.0s' $(seq "${NUM_SAMPLING_ENGINES}"))"
ENGINE_URLS="[${ENGINE_URLS%,}]"

stop_driver() {
    if [[ -n "${DRIVER_PID:-}" ]]; then
        kill -TERM "${DRIVER_PID}" 2>/dev/null || true
        wait "${DRIVER_PID}" 2>/dev/null || true
    fi
    exit 130
}

trap stop_driver INT TERM

# data.dataloader.num_workers=0: SkyRL's default of 8 loader processes holds about
# 1 GB of driver memory each, to read a few parquet rows per step.
cd "${SKYRL_HOME}"
uv run --isolated --extra skyrl-train \
    --with "${ARCTIC_PLATFORM_SPEC}" \
    --with "${OPENHANDS_SPEC}" \
    --with "${OPENHANDS_TOOLS_SPEC}" \
    --with "${OPENHANDS_WORKSPACE_SPEC}" \
    --with jinja2 \
    -- python -m skyrl.train.entrypoints.main_base \
    trainer.override_entrypoint=harbor_rl.entrypoint \
    trainer.arctic_rl.colocate=false \
    trainer.arctic_rl.use_zorro=false \
    trainer.arctic_rl.use_liger=false \
    trainer.arctic_rl.zero_stage=2 \
    trainer.arctic_rl.attn_implementation="${ATTN_IMPLEMENTATION}" \
    trainer.arctic_rl.vllm_max_model_len="${MAX_CONTEXT_LENGTH}" \
    trainer.arctic_rl.startup_timeout="${STARTUP_TIMEOUT}" \
    trainer.algorithm.advantage_estimator=grpo \
    trainer.algorithm.grpo_norm_by_std=false \
    trainer.algorithm.policy_loss_type=gspo \
    trainer.algorithm.loss_reduction=sequence_mean \
    trainer.algorithm.eps_clip_low=0.0003 \
    trainer.algorithm.eps_clip_high=0.0004 \
    trainer.algorithm.use_kl_loss=false \
    trainer.algorithm.use_kl_in_reward=false \
    trainer.algorithm.use_entropy_loss=false \
    trainer.policy.model.path="${MODEL}" \
    trainer.policy.model.lora.rank="${LORA_RANK}" \
    trainer.policy.model.lora.alpha="${LORA_ALPHA}" \
    "trainer.policy.model.lora.target_modules='${LORA_TARGET_MODULES}'" \
    data.train_data="['${TRAIN_FILES}']" \
    data.val_data="['${VAL_FILES}']" \
    data.dataloader.num_workers=0 \
    trainer.placement.colocate_all=false \
    trainer.placement.policy_num_nodes=1 \
    trainer.placement.policy_num_gpus_per_node="${NUM_TRAIN_GPUS}" \
    generator.inference_engine.backend=vllm \
    generator.inference_engine.num_engines="${NUM_SAMPLING_ENGINES}" \
    generator.inference_engine.tensor_parallel_size="${SAMPLING_TP}" \
    generator.inference_engine.run_engines_locally=false \
    "generator.inference_engine.external_server_urls=${ENGINE_URLS}" \
    generator.sampling_params.logprobs=null \
    generator.inference_engine.weight_sync_backend="${WEIGHT_SYNC_BACKEND}" \
    generator.inference_engine.enable_ray_prometheus_stats=false \
    generator.batched=false \
    generator.n_samples_per_prompt="${N_ROLLOUTS}" \
    generator.max_turns="${MAX_TURNS}" \
    generator.max_input_length="${MAX_CONTEXT_LENGTH}" \
    generator.sampling_params.max_generate_length="${MAX_GENERATE_LENGTH}" \
    generator.sampling_params.temperature=1.0 \
    trainer.epochs="${EPOCHS}" \
    trainer.update_epochs_per_batch=1 \
    trainer.train_batch_size="${BATCH_SIZE}" \
    trainer.policy_mini_batch_size="${BATCH_SIZE}" \
    trainer.micro_forward_batch_size_per_gpu=1 \
    trainer.micro_train_batch_size_per_gpu=1 \
    trainer.max_prompt_length="${MAX_CONTEXT_LENGTH}" \
    trainer.eval_before_train=false \
    trainer.eval_interval=-1 \
    trainer.ckpt_interval=10 \
    trainer.hf_save_interval=50 \
    trainer.resume_mode=none \
    trainer.policy.optimizer_config.lr="${LR}" \
    trainer.logger="${LOGGER}" \
    trainer.project_name=harbor_rl \
    trainer.run_name="${RUN_NAME}" \
    trainer.ckpt_path="${CKPT_DIR}" \
    trainer.export_path="${CKPT_DIR}/exported_model" \
    "$@" > >(tee "${CKPT_DIR}/${RUN_NAME}.log") 2>&1 &

DRIVER_PID=$!
set +e
wait "${DRIVER_PID}"
status=$?
set -e
exit "${status}"
