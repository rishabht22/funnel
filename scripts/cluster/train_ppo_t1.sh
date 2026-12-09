#!/usr/bin/env bash
# Estimated GPU-hours per seed: 0 in CPU mode, 0.559 for one L40S with 256 ManiSkill environments.
# Planning estimate from cx-20261209-ppo-maniskill-002: 8,000,000 / 3,977.97 / 3,600 = 0.559.
# Expected outputs: $FUNNEL_RESULTS_ROOT/<run_id>/ and $FUNNEL_CHECKPOINT_ROOT/<run_id>/.
# Config: configs/policies/ppo_t1.yaml.
# TODO(Rishabh): ICON Lab scheduler, partition, account, and Python environment details.
# Use assigned NAS directories for large outputs. Check nvtop before choosing a GPU.
# Notify the lab server channel in advance when expecting to use multiple GPUs.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
: "${FUNNEL_ENV:?Set FUNNEL_ENV to the selected simulator environment directory}"
: "${FUNNEL_SIM:?Set FUNNEL_SIM to maniskill or robosuite}"
: "${FUNNEL_RESULTS_ROOT:?Set FUNNEL_RESULTS_ROOT to the project results directory}"
: "${FUNNEL_CHECKPOINT_ROOT:?Set FUNNEL_CHECKPOINT_ROOT to the assigned NAS directory}"

if (( $# == 0 )); then
    printf 'Provide one or more seeds as positional arguments.\n' >&2
    exit 2
fi

backend=${FUNNEL_BACKEND:-cpu}
device=cpu
extra=()
if [[ $backend == gpu ]]; then
    : "${CUDA_VISIBLE_DEVICES:?Select an available GPU before launching}"
    device=cuda
    extra+=(--num-envs "${FUNNEL_NUM_ENVS:-256}")
else
    export CUDA_VISIBLE_DEVICES=''
fi

if [[ $FUNNEL_SIM == robosuite ]]; then
    : "${FUNNEL_TASK_FACTORY:?Set FUNNEL_TASK_FACTORY to the selected single-arm task factory}"
    extra+=(--task-factory "$FUNNEL_TASK_FACTORY")
fi

export OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1}
export LP_NUM_THREADS=${LP_NUM_THREADS:-1}
for seed in "$@"; do
    "$FUNNEL_ENV/bin/python" -m scripts.train.train_ppo --sim "$FUNNEL_SIM" \
        --config configs/policies/ppo_t1.yaml --seed "$seed" --backend "$backend" \
        --device "$device" --out "$FUNNEL_RESULTS_ROOT" --checkpoint-root "$FUNNEL_CHECKPOINT_ROOT" \
        --launched-by R "${extra[@]}"
done
