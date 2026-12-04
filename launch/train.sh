#!/usr/bin/env bash
set -euo pipefail
PLATFORM=${1:?}; shift
source "$(dirname "$0")/common.sh"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
unset ACCELERATE_USE_CPU
if [[ "$PLATFORM" == h100 ]]; then
  case "${1:-verllr}" in
    verllr) cfg="$REPO_DIR/configs/h100/train-2gpu-verl-lr5e5.json"; run=grpo-2gpu-verl-lr5e5 ;;
    smoke) cfg="$REPO_DIR/configs/archive/gpu-smoke-2gpu.json"; run=gpu-smoke-2gpu ;;
    *) echo "expected verllr or smoke" >&2; exit 2 ;;
  esac
else
  case "${1:?expected experiment name}" in base|turn|dapo|constraint|drgrpo) ;; *) echo "expected base, turn, dapo, constraint or drgrpo" >&2; exit 2 ;; esac
  run="v3x6-$1"
  cfg="$REPO_DIR/configs/rtx5090/train-$run.json"
fi
run_dir="$OUT_DIR/$run"
if [[ -e "$run_dir" ]]; then echo "Run directory already exists: $run_dir" >&2; exit 1; fi
log="$OUT_DIR/logs/$run"
mkdir -p "$log"
py="$VENV/bin/python"
if command -v nvidia-smi >/dev/null; then nvidia-smi > "$log/nvidia-smi.txt"; fi
uv pip freeze --python "$py" > "$log/packages.txt"
"$py" - "$cfg" "$DATA_DIR/train.jsonl" "$run_dir" "$log/config.json" <<'PY'
import json, sys
from pathlib import Path
source, data, output, dest = map(Path, sys.argv[1:])
config = json.loads(source.read_text())
config.update(data=str(data.resolve()), output=str(output.resolve()))
dest.write_text(json.dumps(config, indent=2))
PY
preflight="$REPO_DIR/scripts/preflight.py"
if [[ "$WORLD_SIZE_LOCAL" == 2 ]]; then
  # Historical H100 wrapper adapts only the four-card preflight's hardware count.
  sed -e 's/device_count()!=4/device_count()!=2/' -e 's/range(4)/range(2)/' \
      -e 's/exactly four GPUs/exactly two GPUs/' -e 's/four-GPU/two-GPU/' \
      "$preflight" > "$log/preflight_2gpu.py"
  preflight="$log/preflight_2gpu.py"
fi
"$py" "$preflight" --config "$log/config.json" 2>&1 | tee "$log/preflight.log"
started=$SECONDS
"$VENV/bin/accelerate" launch --config_file "$REPO_DIR/configs/$PLATFORM/accelerate_${WORLD_SIZE_LOCAL}gpu.yaml" \
  --module aircraft_rl.train --config "$log/config.json" 2>&1 | tee "$log/train.log"
printf 'train_seconds=%s\n' "$((SECONDS - started))" | tee -a "$log/train.log"
if ! "$py" -m scripts.check_training_run --run "$run_dir" --world-size "$WORLD_SIZE_LOCAL" --require-signal > "$log/audit.log" 2>&1; then
  cat "$log/audit.log" >&2
  if [[ "$PLATFORM" == h100 ]]; then exit 1; fi
  echo "Training audit failed; retaining the historical 5090 validation sweep. See $log/audit.log" >&2
fi
if [[ "$run" != gpu-smoke-2gpu ]]; then
  bash "$REPO_DIR/launch/$PLATFORM/evaluate.sh" val "${1:-verllr}"
fi
