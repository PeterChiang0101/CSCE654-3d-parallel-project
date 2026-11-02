#!/bin/bash
# NCCL microbenchmarks.  Args: <gpus_per_node> <ntasks_per_node>.
#   sbatch -A m1234_g -N 1 --gpus-per-node=4 slurm/commbench.sbatch 4 4      # NVLink
#   sbatch -A m1234_g -N 4 --gpus-per-node=1 slurm/commbench.sbatch 1 1      # Slingshot only
#   sbatch -A m1234_g -N 4 --gpus-per-node=4 slurm/commbench.sbatch 4 4      # 16 GPUs mixed
# The command-line --gpus-per-node overrides the #SBATCH default below.
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 00:30:00
#SBATCH --exclusive
#SBATCH --gpus-per-node=4
#SBATCH -o slurm-comm-%j.out
set -e
# Slurm runs the batch script from its spool dir, so $0 is not the submitted file.
# Resolve the repo from the submission directory (submit from the repo root), or
# pass it with: sbatch --export=ALL,REPO_ROOT=/path/to/3dpar ...
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO_ROOT/env/perlmutter_env.sh" ]; then
  echo "ERROR: $REPO_ROOT/env/perlmutter_env.sh not found." >&2
  echo "       Submit from the repo root:  cd <path>/3dpar && sbatch slurm/commbench.sbatch ..." >&2
  echo "       or pass:  sbatch --export=ALL,REPO_ROOT=<path>/3dpar ..." >&2
  exit 1
fi
source "$REPO_ROOT/env/perlmutter_env.sh"
cd "$REPO_ROOT"
if [ $# -lt 2 ]; then
  echo "Usage: sbatch ... slurm/commbench.sbatch <gpus_per_node> <ntasks_per_node>" >&2
  exit 1
fi
srun --gpus-per-node="$1" --ntasks-per-node="$2" --gpu-bind=none --kill-on-bad-exit=1 bash -c '
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -n1)
  export MASTER_PORT=29511
  export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
  python microbench/comm_bench.py --out results/comm/N${SLURM_NNODES}_g${SLURM_NTASKS_PER_NODE}.json'
