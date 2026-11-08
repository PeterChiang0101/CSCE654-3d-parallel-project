#!/bin/bash
#SBATCH -C gpu
#SBATCH -q debug
#SBATCH -t 00:30:00
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -J 3dpar-test
#SBATCH -o slurm-%x-%j.out
# Usage (from the repo root):
#   sbatch -A m5421_g slurm/test_collectives.sbatch
#   sbatch -A m5421_g slurm/test_collectives.sbatch results/collective_tests --variants gdr0
#   sbatch -A m5421_g -N 4 slurm/test_collectives.sbatch results/collective_tests --include-long
# -N 4 is required for p3_ddp_4x1; p3_tp_2x2 and p4s_tp_2x4 only use 2 nodes.
set -e
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO_ROOT/env/perlmutter_env.sh" ]; then
  echo "ERROR: $REPO_ROOT/env/perlmutter_env.sh not found." >&2
  echo "       Submit from the repo root:  cd <path>/3dpar && sbatch slurm/test_collectives.sbatch ..." >&2
  exit 1
fi
source "$REPO_ROOT/env/perlmutter_env.sh"
cd "$REPO_ROOT"
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
OUT="results/collective_tests"
if [ $# -ge 1 ]; then OUT="$1"; shift; fi
python driver/test_collectives.py --out "$OUT" "$@"
