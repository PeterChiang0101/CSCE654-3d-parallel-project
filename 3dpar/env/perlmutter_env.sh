#!/bin/bash
# Source this on a Perlmutter login/compute node:  source env/perlmutter_env.sh
# One-time setup:                                  bash env/setup_perlmutter.sh
export REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TORCHTITAN_ROOT="${TORCHTITAN_ROOT:-$SCRATCH/torchtitan}"
export VENV="${VENV:-$SCRATCH/venv-3dpar}"

module load python            # NERSC python module (any >=3.11; check `module avail python`)
# module load cudatoolkit     # only if you need nvcc; wheels bundle CUDA runtime
source "$VENV/bin/activate"

export PYTHONPATH="$REPO_ROOT:$TORCHTITAN_ROOT:${PYTHONPATH:-}"
export PYTORCH_ALLOC_CONF=expandable_segments:True   # same as torchtitan's run_train.sh
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}                # set INFO once and confirm the OFI/libfabric net is used

# --- Slingshot-11 / NCCL transport -------------------------------------------
# NERSC's current guidance is to use their NCCL module / `nccl-plugin` instead of
# copying an FI_CXI_* block by hand: the recommended values change between
# software releases.  If you pip-install torch, the aws-ofi-nccl plugin must be on
# LD_LIBRARY_PATH; the `module load pytorch` build already wires that up.
#
# Verify the transport once instead of assuming it (log must NOT say "NET/Socket"):
#   NCCL_DEBUG=INFO python driver/run_sweep.py --sweep smoke --out results/smoke
#   check_nccl_transport results/smoke/smoke_pp/rank0.log
check_nccl_transport() {
  if grep -q "NET/Socket" "$1"; then
    echo "[FAIL] $1 used NET/Socket (TCP), not Slingshot/OFI" >&2; return 1
  fi
  if grep -qiE "NET/OFI|libfabric|aws-ofi" "$1"; then
    echo "[ OK ] $1 used the OFI/libfabric transport"; return 0
  fi
  echo "[WARN] $1: no transport line found; rerun with NCCL_DEBUG=INFO" >&2; return 2
}
export -f check_nccl_transport
