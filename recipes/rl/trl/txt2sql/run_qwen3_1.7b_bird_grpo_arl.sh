#!/usr/bin/env bash
# Arctic TRL BIRD recipe, no ZoRRo (C2). 4 train + 4 sample H200s.
#
# Env overrides: MODEL, BIRD_TRAIN_PARQUET, BIRD_VAL_PARQUET, MAX_STEPS, NUM_PROMPTS,
# NUM_GEN, PER_DEVICE_BSZ, GRAD_ACCUM, MAX_COMPLETION_LEN, MAX_SEQ_LEN,
# MAX_TOKEN_LEN_PER_GPU, VAL_EVERY, VAL_MAX_SAMPLES, TRAINING_GPUS, SAMPLING_GPUS,
# ARCTIC_LOGITS_OPT, USE_LIGER, ROLLOUT_GROUP_BATCH, REPORT_TO, WANDB_*.
# ARCTIC_PREFIX_SHARING=1 has the server share each prompt group's prefix (ds_worker_config.prefix_sharing);
# it needs ARCTIC_LOGITS_OPT none or compute, since memory is the ZoRRo patcher's.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${HERE}"

export REPORT_TO="${REPORT_TO:-wandb}"
export WANDB_PROJECT="${WANDB_PROJECT:-arctic-trl-bird}"
unset WANDB_MODE
unset WANDB_SILENT

export TOKEN_BUDGET="${TOKEN_BUDGET:-0}"
export NUM_GEN="${NUM_GEN:-16}"
export PER_DEVICE_BSZ="${PER_DEVICE_BSZ:-256}"
export GRAD_ACCUM="${GRAD_ACCUM:-32}"
export MAX_COMPLETION_LEN="${MAX_COMPLETION_LEN:-4096}"
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-36864}"
export MAX_TOKEN_LEN_PER_GPU="${MAX_TOKEN_LEN_PER_GPU:-40960}"
export TRAINING_GPUS="${TRAINING_GPUS:-4}"
export SAMPLING_GPUS="${SAMPLING_GPUS:-4}"
export ARCTIC_COLOCATE="${ARCTIC_COLOCATE:-0}"
export ARCTIC_ZORRO="${ARCTIC_ZORRO:-0}"
export ARCTIC_ZORRO_LOAD_BALANCER="${ARCTIC_ZORRO_LOAD_BALANCER:-0}"
export ARCTIC_LOGITS_OPT="${ARCTIC_LOGITS_OPT:-memory}"
export USE_LIGER="${USE_LIGER:-1}"
export VLLM_PREFIX_CACHING="${VLLM_PREFIX_CACHING:-1}"
export ROLLOUT_GROUP_BATCH="${ROLLOUT_GROUP_BATCH:-16}"
export VAL_EVERY="${VAL_EVERY:-0}"

echo "== BIRD Arctic C2 (no ZoRRo): train=${TRAINING_GPUS} sample=${SAMPLING_GPUS} n=${NUM_GEN} bsz=${PER_DEVICE_BSZ} gas=${GRAD_ACCUM} =="
hostname; date -Iseconds

exec python -u run_qwen3_1.7b_bird_grpo_arl.py "$@"
