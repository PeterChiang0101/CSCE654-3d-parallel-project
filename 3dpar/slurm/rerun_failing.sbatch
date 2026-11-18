#!/bin/bash
#SBATCH -C "gpu&hbm40g"
#SBATCH -q debug
#SBATCH -t 00:30:00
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
# passed.  This script defaults to 40 GB nodes (-C "gpu&hbm40g") and -q debug
# (30 min, sufficient for --probe-only / single-cell runs).  For multi-repeat
# refreshes up to 2h use `salloc -N 4 -C "gpu&hbm40g" -q interactive -t 02:00:00 -A m5421_g ...`;
# pass `-q regular` only if `debug` and `interactive` cannot fit.
#
# Usage (from the repo root):
#   sbatch -A m5421_g slurm/rerun_failing.sbatch --dry-run        # print the plan
#   sbatch -A m5421_g slurm/rerun_failing.sbatch --probe-only
#   sbatch -A m5421_g slurm/rerun_failing.sbatch --skip-probe --refresh-only --cells p3_tp_4x1_s2048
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
