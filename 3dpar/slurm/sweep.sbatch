#!/bin/bash
# Usage: sbatch -A <proj>_g -N <nodes> slurm/sweep.sbatch <sweep> <outdir> [extra run_sweep.py args]
# Example: sbatch -A m1234_g -N 1 slurm/sweep.sbatch phase2_intra results/p2_ddp_40gb --repeats 3
# 40GB nodes (default). For the 80GB nodes add:  -C "gpu&hbm80g"
# Queue/time: use `-q debug` (short) while developing, `-q regular` for sweeps.
# Long sweeps: the driver skips completed names, so requeue restarts where it stopped.
# Prefer splitting by strategy:
#   for s in ddp fsdp tp pp; do
#     sbatch -A <proj>_g -N 1 slurm/sweep.sbatch phase2_intra results/p2_ddp_40gb --only "p2_${s}_" --repeats 3
#   done
#SBATCH -C gpu
#SBATCH -q regular
#SBATCH -t 06:00:00
#SBATCH --gpus-per-node=4
#SBATCH --exclusive
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH -J 3dpar
#SBATCH -o slurm-%x-%j.out
set -e
# Slurm runs the batch script from /var/spool/slurmd/.../slurm_script, so $0 is
# NOT the submitted file and readlink -f "$0" cannot find env/.  Resolve the repo
# from the submission directory (submit from the repo root), or pass it explicitly
# with:  sbatch --export=ALL,REPO_ROOT=/path/to/3dpar ...
REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$PWD}}"
if [ ! -f "$REPO_ROOT/env/perlmutter_env.sh" ]; then
  echo "ERROR: $REPO_ROOT/env/perlmutter_env.sh not found." >&2
  echo "       Submit from the repo root:  cd <path>/3dpar && sbatch slurm/sweep.sbatch ..." >&2
  echo "       or pass:  sbatch --export=ALL,REPO_ROOT=<path>/3dpar ..." >&2
  exit 1
fi
source "$REPO_ROOT/env/perlmutter_env.sh"
cd "$REPO_ROOT"
if [ $# -lt 2 ]; then
  echo "Usage: sbatch ... slurm/sweep.sbatch <sweep> <outdir> [run_sweep.py args]" >&2
  echo "Sweeps: $(python -c 'import sys; sys.path.insert(0, "driver"); from sweeps import SWEEPS; print(", ".join(SWEEPS))')" >&2
  exit 1
fi
SWEEP=$1; OUT=$2; shift 2

# Record everything needed to reproduce this result set (P2-10).
mkdir -p "$OUT/env"
{
  date; hostname
  echo "slurm_job_id=$SLURM_JOB_ID nodelist=$SLURM_JOB_NODELIST"
  echo "sweep=$SWEEP out=$OUT args=$*"
  python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
  pip freeze
} > "$OUT/env/pip_freeze.txt" 2>&1 || true
nvidia-smi > "$OUT/env/nvidia_smi.txt" 2>&1 || true
( cd "$TORCHTITAN_ROOT" && git rev-parse HEAD ) > "$OUT/env/torchtitan_commit.txt" 2>&1 || true
cp "$REPO_ROOT/slurm/sweep.sbatch" "$OUT/env/" 2>/dev/null || true

export NCCL_DEBUG=INFO
export NCCL_DEBUG_SUBSYS=INIT,NET,ENV
python driver/run_sweep.py --sweep "$SWEEP" --out "$OUT" "$@"
