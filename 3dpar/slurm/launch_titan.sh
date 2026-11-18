#!/bin/bash
# Executed once per task by `srun`. Maps SLURM vars -> torch.distributed env, runs one TorchTitan rank.
# Required env (set by driver/run_sweep.py): BENCH_SPEC RUN_DIR GPN ; optional NSYS=1
export RANK=$SLURM_PROCID
export WORLD_SIZE=$SLURM_NTASKS
export LOCAL_RANK=$SLURM_LOCALID
export LOCAL_WORLD_SIZE=$GPN
# Always derive MASTER_ADDR from the step's nodelist when running under SLURM,
# so a stale MASTER_ADDR inherited from the batch environment never points a
# step at the wrong node.
if [ -n "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" ]; then
  export MASTER_ADDR=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -n1)
else
  export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
fi
export MASTER_PORT=${MASTER_PORT:-29500}
# Skip slow Python stack-trace symbolization during NCCL watchdog dumps (avoids
# 15s hang in FlightRecorderHook) and use the non-deprecated FR timeout flag.
export TORCH_INCLUDE_STACK_TRACE="${TORCH_INCLUDE_STACK_TRACE:-0}"
export TORCH_FR_DUMP_ON_TIMEOUT="${TORCH_FR_DUMP_ON_TIMEOUT:-1}"
cd "$TORCHTITAN_ROOT" || exit 2          # tokenizer assets are resolved relative to the repo root
mkdir -p "$RUN_DIR"

# Perlmutter A100 nodes have 4 NUMA domains (0..3) mapped in reverse order to
# GPUs 0..3 (GPU k sits on NUMA domain 3-k). Bind to the matching NUMA domain
# when numactl is available and allowed by the current cpuset.
NUMA_PREFIX=""
if command -v numactl >/dev/null 2>&1 && [ -n "${LOCAL_RANK:-}" ]; then
  NUMA_NODE=$(( 3 - (LOCAL_RANK % 4) ))
  if [ "$NUMA_NODE" -ge 0 ] && numactl --cpunodebind="$NUMA_NODE" --membind="$NUMA_NODE" true >/dev/null 2>&1; then
    NUMA_PREFIX="numactl --cpunodebind=$NUMA_NODE --membind=$NUMA_NODE"
  fi
fi

# Record the *step's* placement/env (the job nodelist may be a superset, and dragonfly
# group placement is exactly what the topology study measures).
if [ "${RANK:-0}" = "0" ]; then
  $NUMA_PREFIX python - "$RUN_DIR" "$NUMA_PREFIX" <<'PY'
import json, os, socket, sys
env = os.environ
try:
    affinity = sorted(os.sched_getaffinity(0))
except Exception:
    affinity = None
out = {
    "host": socket.gethostname(),
    "slurm_job_id": env.get("SLURM_JOB_ID"),
    "slurm_step_id": env.get("SLURM_STEP_ID"),
    "job_nodelist": env.get("SLURM_JOB_NODELIST"),
    "step_nodelist": env.get("SLURM_STEP_NODELIST"),
    "nodeid": env.get("SLURM_NODEID"),
    "localid": env.get("SLURM_LOCALID"),
    "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
    "numa_prefix": sys.argv[2],
    "cpu_affinity": affinity,
    "nccl_env": {k: v for k, v in env.items() if k.startswith(("NCCL_", "FI_CXI_", "FI_MR_"))},
}
with open(os.path.join(sys.argv[1], "step_env_rank0.json"), "w") as f:
    json.dump(out, f, indent=2)
PY
fi

CMD="$NUMA_PREFIX python -m torchtitan.train --module titan_recipes.bench --config bench_llama3_1b"
if [ "${NSYS:-0}" = "1" ] && [ "$RANK" -lt "${NSYS_MAX_RANKS:-4}" ]; then
  # delay skips startup+warmup; tune so the window lands in steady state (check step times in log).
  # --cuda-graph-trace=node traces individual NCCL and compute kernels inside CUDA graphs
  # instead of collapsing the whole graph into one opaque node; --export=sqlite writes
  # nsys_rank${RANK}.sqlite for analysis/trace_overlap.py.
  CMD="nsys profile -o $RUN_DIR/nsys_rank${RANK} --force-overwrite true -t cuda,nvtx,osrt \
       --cuda-graph-trace=node --export=sqlite \
       --delay ${NSYS_DELAY:-90} --duration ${NSYS_DURATION:-20} $CMD"
fi
exec $CMD > "$RUN_DIR/rank${RANK}.log" 2>&1
