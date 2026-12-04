#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
integration_root="${1:-outputs/cpu-integration}"
export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false
export ACCELERATE_USE_CPU=true
export CUDA_VISIBLE_DEVICES=""
python -m scripts.make_integration_fixture --root "$integration_root"
torchrun --standalone --nproc_per_node=4 -m aircraft_rl.train --config "$integration_root/continuous.json"
torchrun --standalone --nproc_per_node=4 -m aircraft_rl.train --config "$integration_root/split.json"
torchrun --standalone --nproc_per_node=4 -m aircraft_rl.train --config "$integration_root/resume.json" --resume "$integration_root/resumed/checkpoint-1"
python -m scripts.compare_resume_states "$integration_root/continuous/checkpoint-2" "$integration_root/resumed/checkpoint-2"
python -m scripts.check_training_run --run "$integration_root/continuous" --require-signal
python -m scripts.check_training_run --run "$integration_root/resumed" --require-signal
torchrun --standalone --nproc_per_node=4 -m aircraft_rl.train --config "$integration_root/bf16.json"
python -m scripts.check_training_run --run "$integration_root/bf16" --require-signal
python -m aircraft_rl.evaluate --method model --model "$integration_root/model" --device cpu --limit 8 --max-new-tokens 1 --output "$integration_root/eval-base"
python -m aircraft_rl.evaluate --method model --model "$integration_root/model" --adapter "$integration_root/resumed/checkpoint-2/adapter" --device cpu --limit 8 --max-new-tokens 1 --output "$integration_root/eval-trained"
python -m aircraft_rl.compare "$integration_root/eval-base" "$integration_root/eval-trained"
