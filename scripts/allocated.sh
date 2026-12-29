#!/usr/bin/env bash
# Run in a private local checkout inside an already assigned step.
set -euo pipefail
: "${SLURM_JOB_ID:?existing job required}" "${SLURM_STEP_ID:?existing step required}"
: "${SLURM_JOB_END_TIME:?end time required}" "${LOCAL_PYTHON:?stage an interpreter first}"
grep -q "/job_${SLURM_JOB_ID}/" /proc/self/cgroup
[[ $# -ge 1 && -f $1 && $1 == scripts/*.py ]]
[[ "$(stat -f -c %T .)" =~ ^(tmpfs|xfs|ext2/ext3|btrfs)$ ]]
[[ "$(stat -f -c %T "$LOCAL_PYTHON")" =~ ^(tmpfs|xfs|ext2/ext3|btrfs)$ ]]
left=$((SLURM_JOB_END_TIME - $(date +%s) - 1200))
(( left > 60 ))
umask 077
mkdir -p runs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/runs/hf" TMPDIR="$PWD/runs" WANDB_MODE=offline WANDB_DIR="$PWD/runs"
export TRITON_CACHE_DIR="$PWD/runs/triton" CUDA_CACHE_PATH="$PWD/runs/cuda" XDG_CACHE_HOME="$PWD/runs/cache"
export PYTHONDONTWRITEBYTECODE=1
log=$(mktemp "runs/${SLURM_JOB_ID}.${SLURM_STEP_ID}.XXXXXXXX")
pid=
finish() {
    status=$?
    trap - EXIT INT TERM
    if [[ -n $pid ]]; then
        kill -TERM -- "-$pid" 2>/dev/null || true
        for _ in {1..10}
        do
            kill -0 -- "-$pid" 2>/dev/null || break
            sleep 1
        done
        kill -KILL -- "-$pid" 2>/dev/null || true
        wait "$pid" || true
    fi
    printf '{"finished":%s,"status":%d,"log":"%s"}\n' "$(date +%s)" "$status" "$log" >>runs/jobs.jsonl
    exit "$status"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '{"job":"%s.%s","node":"%s","start":%s,"limit":%d,"log":"%s","workers":1,"threads":2,"checkpoint":"runs"}\n' \
    "$SLURM_JOB_ID" "$SLURM_STEP_ID" "$HOSTNAME" "$(date +%s)" "$left" "$log" >>runs/jobs.jsonl
timeout --kill-after=10 "$left" "$LOCAL_PYTHON" -u "$@" >"$log" 2>&1 &
pid=$!
wait "$pid"
pid=
