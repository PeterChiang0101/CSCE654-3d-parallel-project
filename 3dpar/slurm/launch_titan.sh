#!/bin/bash
# Executed once per task by `srun`. Maps SLURM vars -> torch.distributed env, runs one TorchTitan rank.
# Required env (set by driver/run_sweep.py): BENCH_SPEC RUN_DIR GPN ; optional NSYS=1
export RANK=$SLURM_PROCID
export WORLD_SIZE=$SLURM_NTASKS
export LOCAL_RANK=$SLURM_LOCALID
export LOCAL_WORLD_SIZE=$GPN
if [ -z "$MASTER_ADDR" ]; then
  export MASTER_ADDR=$(scontrol show hostnames "${SLURM_STEP_NODELIST:-$SLURM_JOB_NODELIST}" | head -n1)
fi
export MASTER_PORT=${MASTER_PORT:-29500}
cd "$TORCHTITAN_ROOT" || exit 2          # tokenizer assets are resolved relative to the repo root
mkdir -p "$RUN_DIR"

# Record the *step's* placement/env (the job nodelist may be a superset, and dragonfly
# group placement is exactly what the topology study measures).
if [ "${RANK:-0}" = "0" ]; then
  python - "$RUN_DIR" <<'PY'
import json, os, socket, sys
env = os.environ
out = {
    "host": socket.gethostname(),
    "slurm_job_id": env.get("SLURM_JOB_ID"),
    "slurm_step_id": env.get("SLURM_STEP_ID"),
    "job_nodelist": env.get("SLURM_JOB_NODELIST"),
    "step_nodelist": env.get("SLURM_STEP_NODELIST"),
    "nodeid": env.get("SLURM_NODEID"),
    "localid": env.get("SLURM_LOCALID"),
    "cuda_visible_devices": env.get("CUDA_VISIBLE_DEVICES"),
    "nccl_env": {k: v for k, v in env.items() if k.startswith(("NCCL_", "FI_CXI_"))},
}
with open(os.path.join(sys.argv[1], "step_env_rank0.json"), "w") as f:
    json.dump(out, f, indent=2)
PY
fi

CMD="python -m torchtitan.train --module titan_recipes.bench --config bench_llama3_1b"
if [ "${NSYS:-0}" = "1" ] && [ "$RANK" -lt "${NSYS_MAX_RANKS:-4}" ]; then
  # delay skips startup+warmup; tune so the window lands in steady state (check step times in log)
  CMD="nsys profile -o $RUN_DIR/nsys_rank${RANK} --force-overwrite true -t cuda,nvtx,osrt \
       --delay ${NSYS_DELAY:-90} --duration ${NSYS_DURATION:-20} $CMD"
fi
exec $CMD > "$RUN_DIR/rank${RANK}.log" 2>&1
