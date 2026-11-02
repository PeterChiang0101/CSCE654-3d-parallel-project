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
source "$(dirname "$(readlink -f "$0")")/../env/perlmutter_env.sh"
cd "$REPO_ROOT"
srun --gpus-per-node="$1" --ntasks-per-node="$2" --gpu-bind=none --kill-on-bad-exit=1 bash -c '
  export MASTER_ADDR=$(scontrol show hostnames "$SLURM_STEP_NODELIST" | head -n1)
  export MASTER_PORT=29511
  export RANK=$SLURM_PROCID WORLD_SIZE=$SLURM_NTASKS LOCAL_RANK=$SLURM_LOCALID
  python microbench/comm_bench.py --out results/comm/N${SLURM_NNODES}_g${SLURM_NTASKS_PER_NODE}.json'
