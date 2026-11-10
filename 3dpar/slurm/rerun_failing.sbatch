#!/bin/bash
#SBATCH -C gpu&hbm40g
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH -N 4
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -J 3dpar-refresh
#SBATCH -o slurm-%x-%j.out
# Refresh the cross-node TP cells fixed by the GDR read workaround.
#
# Phase 1 probes the TP workarounds (GDR read off, GDR level LOC) on the short
# failing configs and records them under results/collective_tests.  Phase 2
# re-runs the affected TP cells (3 repeats) with the first workaround that
# passed.  This script defaults to the 40 GB p3 cells (results/p3_2x2_40gb,
# results/p3_4x1_40gb).  Run the all-80 GB p4s_tp_2x4 cell in a separate allocation
# so the p4s series stays all-80 GB.  FSDP/HSDP are out of scope.
#
# Usage (from the repo root):
#   sbatch -A m5421_g slurm/rerun_failing.sbatch                  # probe + p3 refresh
#   sbatch -A m5421_g slurm/rerun_failing.sbatch --dry-run        # print the plan
#   sbatch -A m5421_g slurm/rerun_failing.sbatch --probe-only
#   sbatch -A m5421_g slurm/rerun_failing.sbatch --skip-probe --refresh-only
#   sbatch -A m5421_g -C "gpu&hbm80g" slurm/rerun_failing.sbatch \
#       --cells p4s_tp_2x4 --refresh-only                         # 80 GB p4s cell
# -N 4 is required for the 4x1 cells; 2x2/2x4 use only part of the allocation.
# Resubmitting resumes: cached OK probes are reused and refreshed cells skipped.
set -e
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO_ROOT/env/perlmutter_env.sh" ]; then
  echo "ERROR: $REPO_ROOT/env/perlmutter_env.sh not found." >&2
  echo "       Submit from the repo root:  cd <path>/3dpar && sbatch slurm/rerun_failing.sbatch ..." >&2
  exit 1
fi
source "$REPO_ROOT/env/perlmutter_env.sh"
cd "$REPO_ROOT"
export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
python driver/rerun_failing.py "$@"
