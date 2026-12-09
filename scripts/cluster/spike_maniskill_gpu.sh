#!/usr/bin/env bash
# Estimated GPU-hours for the capped sequence: 0.230 on one L40S.
# Planning estimate from cx-20261209-ppo-maniskill-002 and cx-20261209-random-maniskill-002.
# (3,224,320 / 3,977.97 + 18.82) / 3,600 = 0.230 GPU-hours.
# Expected outputs: $FUNNEL_RESULTS_ROOT/<run_id>/ and $FUNNEL_CHECKPOINT_ROOT/<run_id>/.
# Config: configs/policies/ppo_t1.yaml and the full-episode random benchmark arguments below.
# TODO(Rishabh): ICON Lab scheduler, partition, account, and Python environment details.
# Set CUDA_VISIBLE_DEVICES to one free device after checking nvtop. Use a CUDA-enabled PyTorch env.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
: "${FUNNEL_ENV:?Set FUNNEL_ENV to a CUDA-enabled ManiSkill environment directory}"
: "${FUNNEL_RESULTS_ROOT:?Set FUNNEL_RESULTS_ROOT to the project results directory}"
: "${FUNNEL_CHECKPOINT_ROOT:?Set FUNNEL_CHECKPOINT_ROOT to the assigned NAS directory}"
: "${CUDA_VISIBLE_DEVICES:?Select a free GPU before launching}"
if [[ $CUDA_VISIBLE_DEVICES == *,* ]]; then
    printf 'This spike uses one GPU.\n' >&2
    exit 2
fi
seed=${1:-505}
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
timeout --kill-after=5s 895s "$FUNNEL_ENV/bin/python" -m scripts.train.benchmark_random \
    --sim maniskill --backend gpu --seed "$seed" --num-envs 256 --episodes 256 \
    --out "$FUNNEL_RESULTS_ROOT" --launched-by R
timeout --kill-after=5s 835s "$FUNNEL_ENV/bin/python" -m scripts.train.train_ppo \
    --sim maniskill --backend gpu --device cuda --seed "$seed" --num-envs 256 \
    --config configs/policies/ppo_t1.yaml --max-seconds 810 --stop-success 0.30 \
    --out "$FUNNEL_RESULTS_ROOT" --checkpoint-root "$FUNNEL_CHECKPOINT_ROOT" --launched-by R
