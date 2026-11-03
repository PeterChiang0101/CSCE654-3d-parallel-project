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
pip install -r requirements.txt
pip install -e .
pip install pandas matplotlib pyyaml

# Reproducibility record: exact code, Python packages, GPU/driver.
git rev-parse HEAD > "$REPO_ROOT/env/torchtitan_commit.txt"
pip freeze > "$REPO_ROOT/env/requirements.lock.txt"
nvidia-smi > "$REPO_ROOT/env/nvidia_smi.txt" 2>&1 || true
python -c "import torch, torchtitan; print('torch', torch.__version__, 'cuda', torch.version.cuda)"
# Informational: TorchTitan's PP/MoE paths import this API; llama3 does not need it.
python -c "from torch.distributed.pipelining import analyze_pipeline_activation_liveness; print('pipeline liveness API: OK')" \
  || echo "WARN: analyze_pipeline_activation_liveness missing; check the torch nightly/torchtitan pin"
