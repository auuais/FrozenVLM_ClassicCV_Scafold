#!/usr/bin/env bash
# Measure-and-Render cloud bootstrap. Run once per pod, from the repo root.
# If this file was edited on Windows: sed -i 's/\r$//' cloud/*.sh
set -euo pipefail

# Cap math-library thread pools: pods see the host's core count but cgroups cap usable cores,
# and oversubscribed thread pools make OpenCV/numpy ops ~100x slow (learned on the 30B rung).
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
grep -q OMP_NUM_THREADS ~/.bashrc || echo 'export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4' >> ~/.bashrc
# per-sample matplotlib figures are local diagnostics; rendering ~200 of them is the slowest part
# of setup on CPU-throttled pods and the eval never reads them
export MAR_SKIP_FIGURES=1
grep -q MAR_SKIP_FIGURES ~/.bashrc || echo 'export MAR_SKIP_FIGURES=1' >> ~/.bashrc

# Route the HF model cache to the large disk: the default (/root/.cache) lives on the small
# container layer and big downloads die with "Disk quota exceeded" (learned on the 30B rung).
if [ -d /workspace ]; then
  mkdir -p /workspace/hf_cache
  export HF_HOME=/workspace/hf_cache
  grep -q HF_HOME ~/.bashrc || echo 'export HF_HOME=/workspace/hf_cache' >> ~/.bashrc
fi

apt-get update -qq && apt-get install -y -qq libgl1 libglib2.0-0 zip > /dev/null || true  # opencv runtime deps
pip install -q --upgrade pip
pip install -q --upgrade "transformers>=4.57" accelerate qwen-vl-utils pillow matplotlib numpy requests peft bitsandbytes opencv-python-headless

# Data ships INSIDE the deployment zip (portable relative-path manifests) — generation on pods is
# 10-50x slower than locally because pod CPUs are throttled. Only regenerate if data is missing.
if [ -f "output/angle/vlm_manifest.jsonl" ] && [ -f "output/intersections/vlm_manifest.jsonl" ] \
   && [ "$(ls data/synthetic_angle/*.png 2>/dev/null | wc -l)" -ge 96 ]; then
  echo "shipped data + manifests detected -> skipping generation"
else
  echo "no shipped data found -> generating locally on the pod (slow on throttled CPUs)"
  python "source code/run_research_suite.py"
  python "source code/geo_battery.py"
fi

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/1024**3:.0f} GB")
print("transformers", transformers.__version__)
PY
echo "setup complete"
