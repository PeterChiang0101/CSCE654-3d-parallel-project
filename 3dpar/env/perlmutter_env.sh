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
export PYTORCH_ALLOC_CONF="${PYTORCH_ALLOC_CONF:-expandable_segments:True}"   # same as torchtitan's run_train.sh
export NCCL_DEBUG=${NCCL_DEBUG:-WARN}                # set INFO once and confirm the OFI/libfabric net is used

# --- Slingshot-11 / NCCL transport -------------------------------------------
# NERSC installs the AWS-OFI (libfabric) NCCL NET plugin under <nccl>/plugin/lib;
# there is no `nccl-plugin` module.  Add the newest plugin dir to
# LD_LIBRARY_PATH so pip-installed torch's NCCL can dlopen libnccl-net.so.
# Do NOT add <nccl>/lib itself: that would shadow the libnccl that torch was
# built against (e.g. the 2.29 module lib vs torch's bundled 2.32).
for _base in /global/common/software/nersc*/nccl /opt/cray/pe/aws-ofi-nccl \
             /opt/cray/pe/nccl-plugin; do
  [ -d "$_base" ] || continue
  _d=$(find "$_base" -maxdepth 6 -name libnccl-net.so -printf '%h\n' 2>/dev/null \
       | sort -V | tail -n1)
  if [ -n "$_d" ]; then
    export LD_LIBRARY_PATH="$_d:${LD_LIBRARY_PATH:-}"
  fi
done
unset _base _d

# Enforce the OFI/libfabric plugin when running across nodes (can be overridden
# via NCCL_NET="" for local debugging). If the plugin is missing on a multi-node
# job, NCCL will fail loudly instead of silently using NET/Socket (TCP), and
# driver/run_sweep.py also classifies any "NET/Socket" log line as BAD_NET.
export NCCL_NET="${NCCL_NET:-AWS Libfabric}"
export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-hsn}"
export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-PHB}"
export NCCL_CROSS_NIC="${NCCL_CROSS_NIC:-1}"

# Slingshot-11 / CXI libfabric tuning (safe defaults if nccl-plugin didn't set them):
export FI_CXI_DISABLE_HOST_REGISTER="${FI_CXI_DISABLE_HOST_REGISTER:-1}"
export FI_MR_CACHE_MONITOR="${FI_MR_CACHE_MONITOR:-userfaultfd}"
export FI_CXI_DEFAULT_CQ_SIZE="${FI_CXI_DEFAULT_CQ_SIZE:-131072}"
export FI_CXI_DEFAULT_TX_SIZE="${FI_CXI_DEFAULT_TX_SIZE:-32768}"
export FI_CXI_RX_MATCH_MODE="${FI_CXI_RX_MATCH_MODE:-hybrid}"
export FI_CXI_RDZV_PROTO="${FI_CXI_RDZV_PROTO:-alt_read}"

# Verify the transport on a *2-node* smoke run (intra-node 1x4 runs use NVLink/SHM
# and never initialize NET, so a 1-node log cannot verify Slingshot):
#   salloc -N 2 -C "gpu&hbm40g" -q interactive -t 00:30:00 --gpus-per-node=4 -A <acct>_g
#   NCCL_DEBUG=INFO python driver/run_sweep.py --sweep smoke --only smoke2n --out results/smoke_40gb
#   check_nccl_transport results/smoke_40gb/smoke2n_ddp/rank0.log
check_nccl_transport() {
  if grep -q "NET/Socket" "$1"; then
    echo "[FAIL] $1 used NET/Socket (TCP), not Slingshot/OFI" >&2; return 1
  fi
  if grep -qiE "NET/OFI|NET/AWS Libfabric|libfabric|aws-ofi" "$1"; then
    echo "[ OK ] $1 used the OFI/libfabric Slingshot transport"; return 0
  fi
  echo "[WARN] $1: no inter-node NET transport line found (use a >=2-node log with NCCL_DEBUG=INFO)" >&2; return 2
}
export -f check_nccl_transport
