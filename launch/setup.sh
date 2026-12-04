#!/usr/bin/env bash
set -euo pipefail
PLATFORM=${1:?expected h100 or rtx5090}
source "$(dirname "$0")/common.sh"
PYTHON="${PYTHON:-python3.10}"
index="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/${WHEEL#*+}}"
check() {
  "$VENV/bin/python" - "$WHEEL" "$CUDA_VERSION" "$WORLD_SIZE_LOCAL" <<'PY'
import sys
import torch, accelerate, peft, transformers
wheel, cuda, cards = sys.argv[1:]
assert (torch.__version__, torch.version.cuda) == (wheel, cuda)
assert (transformers.__version__, peft.__version__, accelerate.__version__) == ("4.57.1", "0.17.1", "1.10.1")
assert torch.cuda.device_count() == int(cards)
if cuda == "12.8":
    assert "sm_120" in torch.cuda.get_arch_list()
x = torch.ones((32, 32), dtype=torch.bfloat16, device="cuda")
assert (x @ x)[0, 0].item() == 32
print("torch", torch.__version__, "CUDA", cuda, "GPUs", cards)
PY
}
# Venv console scripts contain absolute paths. Cache per path and base interpreter.
if [[ "$PLATFORM" == rtx5090 ]]; then
  tag=$("$PYTHON" -c 'import hashlib,sys,os,platform;print(hashlib.sha256(repr((os.path.abspath(sys.argv[1]),sys.executable,sys.version,platform.machine())).encode()).hexdigest()[:16])' "$VENV")
  cache="${VENV_TAR:-$OUT_DIR/envcache/cu128-$tag.tar}"
  if [[ ! -e "$VENV" && -f "$cache" ]]; then
    mkdir -p "$VENV"
    tar -xf "$cache" -C "$VENV"
  fi
fi
if [[ ! -x "$VENV/bin/python" ]] || ! check; then
  if [[ ! -x "$VENV/bin/python" ]]; then
    uv venv --python "$PYTHON" "$VENV"
  fi
  uv pip install --python "$VENV/bin/python" --index-url "$index" "torch==$WHEEL"
  uv pip install --python "$VENV/bin/python" -r "$REPO_DIR/requirements.txt"
  check
fi
if [[ "$PLATFORM" == rtx5090 && ! -f "$cache" ]]; then
  mkdir -p "$(dirname "$cache")"
  tmp=$(mktemp "${cache}.XXXXXX")
  trap 'rm -f "$tmp"' EXIT
  tar -cf "$tmp" -C "$VENV" .
  mv "$tmp" "$cache"
fi
