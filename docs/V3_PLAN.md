# V3 PLAN — The Geometry Bottleneck: battery × layers × LoRA

Author: Claude. Date: 2026-06-11. Models: qwen2.5-vl-3b, smolvlm2-2.2b (local, verified).

## Positioning (from lit search, see chat/worklog)
- BlindTest (arXiv 2407.06581, ACCV'24) shows VLMs fail simple primitives but only HYPOTHESIZES the
  "failing to translate visual features into words" mechanism. We TEST it (probe) and REROUTE it (LoRA).
- Layer-wise VLM interpretability exists for object semantics (2410.07149), reasoning stages
  (2602.15580), counting circuits (2603.18523) — NOT for continuous geometric quantities. Open gap.
- Continuous measurement studied behaviorally only (CompareBench 2509.22737; RS-GSD 2603.04277).

## Phase A — Geometry battery (behavioral, this commit)
Six primitives, same channel design (`raw / pixels_struct / text / both`), classical-CV measured,
n=48/task for the 4 new ones (96 for angle/counting which exist):
| task | GT | struct render (no numbers!) | tol |
|---|---|---|---|
| angle (have) | degrees | rays+arc | 5.0 |
| counting (have) | integer | plain dots | 0 |
| length | units (ref square = 1 unit, 50px) | green overlay + endpoint dots | 1.0 |
| orientation | 0-180 deg from horizontal | green overlay + dashed horizontal baseline | 5.0 |
| area | square units (w×h rect, ints) | green outline + ref square circled | 4.0 |
| intersections | crossing count of blue/red curves | magenta dot at each detected crossing | 0 |
New module: `source code/geo_battery.py` (generators + classical measurement + variants + manifest,
all four primitives in one file). `run_vlm_eval.py` gains task choices `length, orientation, area,
intersections, battery, all`. Measurement quality printed at build time (precondition check).
Run: `python "source code/run_vlm_eval.py" --task battery --model <m> --conditions raw,pixels_struct,text,both --perturbations zero --split synthetic`

## Phase B — Mechanistic depth (#4): layer × position probe over the battery
Extend `axis6_probe.py` → `axis6_layers.py`:
- probe EVERY decoder layer (hidden_states tuple), ridge 5-fold, per primitive per model;
- TWO positions: mean over VISION tokens vs the FINAL (answer) token position;
- figure: MAE-vs-layer curves, primitives overlaid; prediction = info high at vision tokens mid-stack,
  absent at answer position late (the expression bottleneck made visible).

## Phase C — QLoRA (#6): cross-primitive generalization matrix
- `pip install peft` (bitsandbytes 0.48.2 / accelerate present; 7.9GB free VRAM → 4-bit base, r=16
  LoRA, 768px, batch 1 + grad-accum fits).
- Train on ANGLE-struct only (~800 fresh synthetic, geometry-randomized), LLM-only adapters first.
- Eval: all six primitives' struct conditions (transfer matrix) + cue-conflict retest (does fixing
  expression reduce blind symbol-trust?). vision+LLM adapters as ablation.

## Phase D — write-up: "where continuous visual quantities live, die, and can be rerouted".
