#!/usr/bin/env bash
# Measure-and-Render cloud bootstrap. Run once per pod, from the repo root.
# If this file was edited on Windows: sed -i 's/\r$//' cloud/*.sh
set -euo pipefail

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

# regenerate ALL data + variant images + manifests (deterministic seeds -> identical to the local set)
python "source code/run_research_suite.py"
python "source code/geo_battery.py"

python - <<'PY'
import torch, transformers
print("torch", torch.__version__, "| cuda", torch.cuda.is_available(), "| gpus", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  gpu{i}: {p.name} {p.total_memory/1024**3:.0f} GB")
print("transformers", transformers.__version__)
PY
echo "setup complete"
