#!/usr/bin/env bash
# Full per-model stack for one ladder rung: behavior + trust + axis4 + layer probes (+ LoRA).
#   usage: bash cloud/run_rung.sh <model-alias> [--skip-lora]
#   e.g.:  bash cloud/run_rung.sh qwen3-vl-8b
#          MAR_DEVICE_MAP=auto bash cloud/run_rung.sh qwen3-vl-235b-fp8 --skip-lora
# Everything is disk-cached per (image,prompt,model): re-running after an interruption is free.
set -euo pipefail
MODEL="${1:?usage: run_rung.sh <model-alias> [--skip-lora]}"
SKIP_LORA="${2:-}"
SAFE="${MODEL//[:\/]/_}"
LOG="cloud/log_${SAFE}.txt"
mkdir -p cloud
run() { echo "+ $*" | tee -a "$LOG"; "$@" 2>&1 | tee -a "$LOG"; }

echo "=== rung: $MODEL  ($(date)) ===" | tee -a "$LOG"
# 1) smoke: 3 samples must yield parseable numbers before we spend hours
run python "source code/run_vlm_eval.py" --task angle --model "$MODEL" --conditions raw,text --perturbations zero --split synthetic --limit 3
# 2) behavioral core: 6-primitive battery (zero-pert)
run python "source code/run_vlm_eval.py" --task all --model "$MODEL" --conditions raw,pixels_struct,text,both --perturbations zero --split synthetic
# 3) trust dose-response + cue-conflict (angle)
run python "source code/run_vlm_eval.py" --task angle --model "$MODEL" --conditions text,pixels,pixels_struct,both --perturbations nonzero --split synthetic
run python "source code/trust_under_error.py"
# 4) answer formats (coarse + compare)
run python "source code/axis4_format.py" --model "$MODEL"
# 5) mechanism: layer x position probes (all 6 primitives)
run python "source code/axis6_layers.py" --model "$MODEL"
# 6) reroute test: LoRA on angle-struct, then cross-primitive transfer eval
if [ "$SKIP_LORA" != "--skip-lora" ]; then
  run python "source code/qlora_train.py" --samples 1000 --epochs 2 --lr 5e-5 --base "$MODEL"
  ADAPTER="models/qlora_angle_${MODEL}/adapter"
  run python "source code/run_vlm_eval.py" --task all --model "lora:${ADAPTER}" --conditions raw,pixels_struct --perturbations zero --split synthetic
fi
echo "=== rung complete: $MODEL  ($(date)) ===" | tee -a "$LOG"
