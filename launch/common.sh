# Shared paths for training and evaluation on a single node.
export REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO_DIR"
export OUT_DIR="${OUT_DIR:-$REPO_DIR/outputs}"
export DATA_DIR="${DATA_DIR:-$REPO_DIR/data}"
export EVAL_DIR="${EVAL_DIR:-$OUT_DIR}"
export HF_HOME="${HF_HOME:-$REPO_DIR/.hf-cache}"
export VENV="${VENV:-$REPO_DIR/.venv-$PLATFORM}"
export PYTHONPATH="$REPO_DIR${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
case "$PLATFORM" in
  h100) WORLD_SIZE_LOCAL=2; WHEEL=2.6.0+cu124; CUDA_VERSION=12.4 ;;
  rtx5090) WORLD_SIZE_LOCAL=4; WHEEL=2.7.1+cu128; CUDA_VERSION=12.8
    export AIRCRAFT_DIST_BACKEND=gloo ;;
esac
