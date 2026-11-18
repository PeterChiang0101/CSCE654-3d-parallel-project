#!/bin/bash
# Usage: sbatch -A <proj>_g -N <nodes> slurm/sweep.sbatch <sweep> <outdir> [extra run_sweep.py args]
# Example: sbatch -A m5421_g -N 1 slurm/sweep.sbatch phase2_intra results/p2_ddp_40gb --repeats 3
# 40GB nodes (default via -C "gpu&hbm40g"). For 80GB nodes pass:  -C "gpu&hbm80g"
# Queue/time: defaults to `-q debug -t 00:30:00`. For longer runs (<=2h) use
#   `salloc -q interactive -t 02:00:00 -C "gpu&hbm40g" -A <proj>_g ...`; use
#   `-q regular` only when `debug` and `interactive` cannot run the job.
# Long sweeps: the driver skips completed names, so requeue restarts where it stopped.
# Prefer splitting by strategy:
#   for s in ddp fsdp tp pp; do
#     sbatch -A <proj>_g -N 1 slurm/sweep.sbatch phase2_intra results/p2_ddp_40gb --only "p2_${s}_" --repeats 3
#   done
#SBATCH -C "gpu&hbm40g"
#SBATCH -q debug
#SBATCH -t 00:30:00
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

# Hardware guard: abort before launching if allocated GPU memory mismatches $OUT (_40gb/_80gb)
# or if the allocation contains a mix of 40GB and 80GB nodes.
OUT_NORM="${OUT%/}"
if [ -n "${SLURM_JOB_ID:-}" ]; then
  GPU_MEMS=$(srun -N "${SLURM_JOB_NUM_NODES:-1}" --ntasks-per-node=1 \
    nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -u || true)
else
  GPU_MEMS=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | sort -u || true)
fi
if [ -n "$GPU_MEMS" ]; then
  if [ "$(echo "$GPU_MEMS" | wc -l)" -gt 1 ]; then
    echo "ERROR: mixed GPU memory classes detected in allocation ($GPU_MEMS MiB); pin -C \"gpu&hbm40g\" or -C \"gpu&hbm80g\"" >&2
    exit 1
  fi
  case "$OUT_NORM" in
    *_40gb)
      if [ "$GPU_MEMS" -gt 45000 ]; then
        echo "ERROR: $OUT expects 40GB GPUs, but allocation has ${GPU_MEMS} MiB (pass -C \"gpu&hbm40g\")" >&2
        exit 1
      fi ;;
    *_80gb)
      if [ "$GPU_MEMS" -lt 70000 ]; then
        echo "ERROR: $OUT expects 80GB GPUs, but allocation has ${GPU_MEMS} MiB (pass -C \"gpu&hbm80g\")" >&2
        exit 1
      fi ;;
  esac
fi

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
