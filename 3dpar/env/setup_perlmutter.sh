#!/bin/bash
# One-time setup. Run on a login node. Edit CUDA_TAG to match the driver (check `nvidia-smi` on a
# compute node: driver must support the CUDA runtime of the wheel).
set -ex
CUDA_TAG=${CUDA_TAG:-cu132}
TORCHTITAN_COMMIT=${TORCHTITAN_COMMIT:-c1522ec}
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TORCHTITAN_ROOT="${TORCHTITAN_ROOT:-$SCRATCH/torchtitan}"
export VENV="${VENV:-$SCRATCH/venv-3dpar}"
module load python
python -m venv "$VENV" && source "$VENV/bin/activate"
pip install --upgrade pip

# Pin both sides: the recipes are written against one TorchTitan commit, and a
# later `main` may change imports/fields.  The checkout is forced even if the
# clone already exists.
if [ ! -d "$TORCHTITAN_ROOT/.git" ]; then
  git clone https://github.com/pytorch/torchtitan.git "$TORCHTITAN_ROOT"
fi
cd "$TORCHTITAN_ROOT"
git fetch --all --tags
git checkout --detach "$TORCHTITAN_COMMIT"

# TorchTitan main targets a recent PyTorch NIGHTLY.  Pin the exact nightly that
# the selected TorchTitan commit documents (RELEASE.md) and that Perlmutter's
# driver supports; record it below.
pip install --pre torch --index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}"
pip install --extra-index-url "https://download.pytorch.org/whl/nightly/${CUDA_TAG}" -r requirements.txt
pip install --no-build-isolation --no-deps -e .
pip install pandas matplotlib pyyaml

# Ensure no duplicate cu12 NVIDIA/NCCL wheels were pulled in alongside a cu13* torch build
# (having both nvidia-nccl-cu12 and nvidia-nccl-cu13 in the same venv causes mixed-stack
# uncertainty depending on import/LD_LIBRARY_PATH order).
if [[ "$CUDA_TAG" == cu13* ]]; then
  STRAY_CU12=$(pip list --format=freeze | awk -F== '/^nvidia-.*-cu12==|^cuda-.*-cu12==/ {print $1}')
  if [ -n "$STRAY_CU12" ]; then
    echo "Removing stray cu12 wheels from $CUDA_TAG environment: $STRAY_CU12"
    pip uninstall -y $STRAY_CU12
  fi
fi
NCCL_PKGS=$(pip list --format=freeze | grep -E '^nvidia-nccl-' || true)
echo "Installed NCCL wheel(s): $NCCL_PKGS"
if [ "$(echo "$NCCL_PKGS" | sed '/^$/d' | wc -l)" -gt 1 ]; then
  echo "ERROR: multiple nvidia-nccl-* wheels installed: $NCCL_PKGS" >&2
  exit 1
fi

# Reproducibility record: exact code, Python packages, GPU/driver.
git rev-parse HEAD > "$REPO_ROOT/env/torchtitan_commit.txt"
pip freeze > "$REPO_ROOT/env/requirements.lock.txt"
nvidia-smi > "$REPO_ROOT/env/nvidia_smi.txt" 2>&1 || true
python -c "import torch, torchtitan; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
# Informational: TorchTitan's PP/MoE paths import this API; llama3 does not need it.
python -c "from torch.distributed.pipelining import analyze_pipeline_activation_liveness; print('pipeline liveness API: OK')" \
  || echo "WARN: analyze_pipeline_activation_liveness missing; check the torch nightly/torchtitan pin"
