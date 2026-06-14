# WORKLOG — 2026-06-10 — De-confound the pixel channel (RQ2 + trust)

Author: Claude (assistant). Audience: Codex / future maintainers.
Status: code changes COMPLETE; re-run + results section UPDATED at bottom.

## Why this change
The prior study could not actually answer its two novel claims because the
`pixels` condition was confounded in two ways:

1. **RQ2 leak.** `draw_angle_overlay()` printed the measured angle as a text label
   baked into the image (`"43.2 deg"`), and `angle_prompt("pixels")` told the model to
   "use ... any numeric cues in the image". So `pixels` and `text` BOTH handed the model
   the number → they were statistically tied (2.77° vs 3.02°). The pure *visual structure*
   channel (rays/arc with NO number) was never tested, so "does rendering beat text?"
   was unanswerable.

2. **Invalid trust perturbation.** `pixels_delta_*` kept the drawn geometry at the TRUE
   angle and only changed the printed label (`angle_task.py` build loop:
   `draw_angle_overlay(..., result.scaffold_angle_deg, label_value=injected_value)`).
   That is a geometry-vs-label conflict, not a wrong measurement carried by pixels — and it
   produced the bimodal RMSE blow-up (pixels_delta RMSE ~54 vs ~15 for text/both).

## What changed (files / functions)
- `common.py`: `BASE_CONDITIONS` now includes `"pixels_struct"` (so its variant dir is
  created and it is picked up by the evaluator and the condition bar chart).
- `baselines.py` → `angle_prompt()`: added a `"pixels_struct"` branch. Prompt makes NO
  mention of numeric cues: *"Two rays meet at the marked vertex and are highlighted ...
  Estimate the angle in degrees between those two highlighted rays."*
- `angle_task.py`:
  - `draw_angle_overlay(...)`: new param `show_label: bool = True`. When `False`, the numeric
    label is NOT drawn (structure-only). Default `True` keeps legacy `pixels`/`both` identical,
    so their cached VLM responses stay valid.
  - New helper `rotated_ray_b(ray_a, ray_b, target_separation_deg)`: rotates ray_b about the
    shared vertex so the DRAWN separation equals `target_separation_deg` (clamped to [1,179]),
    preserving the original side. This encodes a (possibly perturbed) angle in geometry with
    no number.
  - `build_prompt_variants(...)`:
    - Zero-perturbation: new `pixels_struct` variant = `draw_angle_overlay(..., show_label=False)`
      (rays/arc, no number). `measurement_value = measured_value`.
    - Perturbed: new `pixels_struct_delta_{±5,±10}` variants = geometry REDRAWN via
      `rotated_ray_b(...)` to `measured+δ`, `show_label=False`. `measurement_value = measured+δ`,
      so `follow_injected` correctly tests whether the model reads/adopts the wrong *geometry*.
  - Legacy `pixels` / `pixels_delta_*` are KEPT unchanged (cached, zero extra cost) and now serve
    as the "pixels-with-number" contrast against the de-confounded `pixels_struct`.
- `trust_under_error.py`: included `"pixels_struct"` in the channel filter set and the plot
  channel list, so the trust summary/plots cover the corrected channel.

## Clean experimental contrasts this enables
- **RQ2 (rendering vs text), de-confounded:** compare zero-perturbation
  `pixels_struct` (structure only, NO number) vs `text` (number only, no overlay) vs
  `both`. If `pixels_struct ≈ text` → both channels independently sufficient; if
  `pixels_struct ≈ raw` → the earlier "pixels" gain came entirely from the leaked number.
- **Trust-under-error, valid:** `pixels_struct_delta_*` (wrong geometry, no number) vs
  `text_delta_*` (wrong number, true scene). Lower follow-rate on `pixels_struct` would mean
  rendering lets the model cross-check the wrong measurement against the visible scene.

## How to reproduce
From `measure_and_render/` (RTX 3080 / CUDA, Qwen2.5-VL-3B weights cached):
```
# 1) refresh manifest with the new conditions (CPU)
PYTHONPATH="source code" python -c "from angle_task import run_angle_benchmark; run_angle_benchmark()"
# 2) run ONLY the new conditions through the frozen VLM (others are cached)
python "source code/run_vlm_eval.py" --task angle --model qwen2.5-vl-3b --conditions pixels_struct --split synthetic --refresh-manifests
# 3) rebuild trust summary + plots
python "source code/trust_under_error.py"
```
Determinism: HF greedy (`do_sample=False`); responses cached under `output/vlm/cache/`.

## RESULTS (Qwen2.5-VL-3B, angle, synthetic, n=96; new run 2026-06-10)

### RQ1 / RQ2 — zero-perturbation accuracy by condition (within-5° / MAE°)
| condition | within-5° | MAE° | MAE 95% CI |
|---|---:|---:|---|
| raw | 7.3% | 49.94 | [43.2, 56.9] |
| cot | 3.1% | 71.33 | [62.5, 80.2] |
| grid | 7.3% | 52.73 | [45.8, 59.7] |
| som | 10.4% | 38.84 | [33.3, 44.9] |
| **pixels** (number printed) | **95.8%** | **2.77** | [1.0, 5.9] |
| **pixels_struct** (structure ONLY, no number) | **11.5%** | **36.65** | [30.6, 42.6] |
| **text** (number only) | **90.6%** | **3.02** | [1.5, 5.6] |
| both | 92.7% | 2.99 | [1.2, 6.1] |

Mechanism (predicted-value distribution): `pixels_struct` → 42% answered **exactly 90°**, only
7 unique answers (degenerate default); `text` → 81 unique; `pixels`(printed number) → 95 unique;
`raw` → 4 unique. **The model reads numbers, not drawn geometry.**

### Trust-under-error (valid version; follow-rate = adopts the WRONG injected value)
| channel | \|δ\|=5 acc / follow | \|δ\|=10 acc / follow |
|---|---|---|
| text (wrong number, true scene) | 55% / **77%** | 4% / **81%** |
| pixels (wrong label on correct geometry — legacy/confounded) | 49% / 95% | 2% / 95% |
| **pixels_struct (wrong GEOMETRY, no number)** | 13% / **1.6%** | 12% / **0.5%** |
| both | 52% / 93% | 3% / 93% |

## INTERPRETATION — both claims resolved (for this model)
- **RQ2 (does rendering beat text?) → NO / REFUTED.** The de-confounded visual channel
  `pixels_struct` scores **11.5%**, essentially raw-level (7.3%) and below `som` (10.4%), versus
  `text` 90.6% and printed-number `pixels` 95.8%. The entire scaffold gain was the **number**,
  delivered equally by text or by printing it on the image. Qwen2.5-VL-3B **cannot read a precise
  angle off drawn rays/arc** — it collapses to ~90°.
- **Trust → the pixel channel is not "self-correcting"; it is "ignored".** The text channel shows
  blind trust (~77–81% adopt a wrong stated number despite the true scene). `pixels_struct`'s
  near-zero follow-rate (≈1%) is NOT skeptical cross-checking — accuracy is only ~12%, because the
  model ignores the rendered geometry and defaults to 90° (so it matches neither truth nor the
  injected value). Claim "rendering makes the VLM robust to wrong measurements" is **not supported**.
- **Net:** for this 3B model, "visual scaffolding" reduces to **"tell the model the number in
  words."** Rendering geometry into pixels adds nothing — a sharper, model-level echo of
  arXiv:2603.06459's pathway deficit (even drawing the geometry into the image does not expose it
  to the text pathway; only symbolic/numeric delivery works).

## CAVEATS & NEXT STEP (important)
- This is ONE small model (Qwen2.5-VL-3B), synthetic only; the `raw` baseline is degenerate
  (4 canned answers), so it is a weak perceiver. **A stronger VLM may read drawn geometry.**
- **Highest-value next experiment:** run `pixels_struct` vs `text` on a stronger model
  (`qwen2.5-vl-7b` alias already exists; or an API model via `OpenAIAdapter`). If `pixels_struct`
  rises toward `text` on a 7B+/frontier model, the visual-channel claim revives; if it stays at
  raw-level, the "scaffolding == just state the number" conclusion generalizes.
  Command: `python "source code/run_vlm_eval.py" --task angle --model qwen2.5-vl-7b --conditions raw,pixels_struct,text,both --split synthetic`
- Update `output/vlm/RESULTS.md` / `COMPARISON.md` to report `pixels_struct` and the refuted RQ2;
  the old RESULTS.md predates this condition.

## 7B ATTEMPT — FAILED (technical, not a result) — 2026-06-10
Ran `qwen2.5-vl-7b` (4-bit) on zero-perturbation `raw,pixels_struct,text,both`. **Output was garbage**
(degenerate markdown/URL spam, e.g. `![](https://i.imgur...`, `![](image.png)`). Parse rates collapsed:
`pixels_struct 0/96`, `text 8/96`, `raw 71/96`, `both 30/96`. The apparent "text 100% / pixels_struct 0%"
is an artifact, NOT an RQ2 signal.
- **Root cause (likely):** only ~6.8 GB VRAM free on the 10 GB RTX 3080 (3 GB used by other apps).
  `device_map="auto"` silently offloaded part of the 7B-4bit vision stack to CPU → the image was not
  ingested correctly (the `![](image.png)` hallucination is the tell). 3B uses the identical code path
  and works (parse 1.0), so this is memory/offload, not a prompt/template bug.
- **Actions taken:** quarantined the 384 rows to `output/vlm/quarantine_qwen2.5-vl-7b_invalid.csv`,
  removed them from `results_long.csv` + `summary.csv`, regenerated figures, and deleted
  `output/vlm/cache/Qwen_Qwen2.5-VL-7B-Instruct` so a fixed re-run re-queries. The 7B *weights* remain
  in the HF hub cache (no re-download needed).
- **To get a valid strong-model RQ2 read, do ONE of:**
  1. Free VRAM (close other GPU apps → ~9.5 GB free) and retry 7B; consider forcing full-GPU load
     (`device_map={"":0}`) so it either fits or OOMs cleanly instead of offloading to garbage, and cap
     `AutoProcessor(min_pixels=..., max_pixels=...)` to shrink vision memory.
  2. Use an **API model** (`OpenAIAdapter`/`AnthropicAdapter`/`GeminiAdapter` are implemented) — robust,
     no VRAM limit, the cleanest decisive perceiver. Command e.g.:
     `python "source code/run_vlm_eval.py" --task angle --model openai:gpt-4o --conditions raw,pixels_struct,text,both --split synthetic --perturbations zero`
- **Until a valid strong-model run exists, the only sound finding is the 3B one: RQ2 refuted for
  Qwen2.5-VL-3B; generalization to stronger models is OPEN.**

### 7B local debugging follow-up (option 1) — STILL BROKEN; root cause = the model, not our pipeline
Tried, in order, each with the 7B response cache cleared first:
1. Freed VRAM to ~8 GB and **forced single-GPU load** (`device_map={"":0}`, no CPU offload). → still
   garbage, and **no OOM**. So it is NOT a memory/offload problem.
2. Switched the Qwen path to the **official `qwen_vl_utils.process_vision_info`** pipeline (image
   referenced in the message; correct `<|image_pad|>` insertion). → still garbage.

**Decisive diagnostic:** the `text` condition (the measured angle is written in the prompt, e.g.
"…estimated the angle as 41.0 degrees") returns `!` / markdown — the model cannot even echo a number
from text. So this is **not an image bug**; the local **4-bit 7B is generating broken output on
text-only input** → almost certainly corrupted/unstable quantized weights or an incomplete/corrupt
download. The 3B (4-bit, same code family) produces real numbers, so 4-bit per se is fine.

**Gotcha for re-tests (IMPORTANT):** the response cache key is `sha256(image_bytes + prompt +
model_id)` — it is **independent of the generation code**. Changing `vlm_adapters.py` does NOT
invalidate cached replies. Always `rm -rf output/vlm/cache/<safe_model_name>` before re-testing a
code change, or you will replay stale outputs (this bit us once during debugging).

**Code changes kept (correct + safe; verified not to touch cached 3B results):**
- `HFLocalAdapter._ensure_loaded`: `device_map={"":0}` when CUDA (fail-loud instead of silent
  offload-to-garbage); `AutoProcessor(max_pixels=768*768)` for Qwen (bounds vision memory; 720×720
  inputs stay native).
- `HFLocalAdapter._answer_uncached`: Qwen branch now uses `process_vision_info` (official recipe).

**To actually get a strong-model RQ2 read, do ONE of:**
1. **Verify/re-download the 7B weights** (a corrupt shard is the likeliest cause):
   `huggingface-cli download Qwen/Qwen2.5-VL-7B-Instruct --resume` (or delete
   `~/.cache/huggingface/hub/models--Qwen--Qwen2.5-VL-7B-Instruct` and re-pull), then re-run the
   `--limit 3` smoke test; only run the full 384 if the smoke replies are real numbers.
2. **Try a different open VLM that fits ~8 GB** as the alternate perceiver — `phi-3.5-vision`
   (already in `MODEL_ALIASES`) or an InternVL3-2B/4B; gives a second-model data point for RQ2.
3. **API model** (`openai:`/`anthropic:`/`gemini:`) when funds are available — cleanest decisive test.

## SECOND MODEL — Phi blocked; SmolVLM2-2.2B run instead (2026-06-10)
- **Phi-3.5-vision: BLOCKED (dependency, not our code).** `ImportError: cannot import name
  'ImageNetInfo' from 'timm.data'` — its custom vision code needs a newer `timm` than the global env.
  Would require a global `pip install -U timm` (risk to other models in the env), so deferred. Code to
  run it IS wired (alias→4bit, eager attn, `<|image_1|>` positional-image branch in `_answer_uncached`).
- **SmolVLM2-2.2B (different family, fits 8 GB, proven path): ran cleanly, parse 100%.**

### RQ2 — second-model replication (angle, zero-perturbation, n=96, within-5° / MAE°)
| condition | Qwen2.5-VL-3B | SmolVLM2-2.2B |
|---|---|---|
| raw | 7.3% / 49.9 | 7.3% / 45.7 |
| **pixels_struct** (structure only, no number) | **11.5% / 36.7** | **8.3% / 42.1** |
| text (number only) | 90.6% / 3.0 | 76.0% / 15.3 |
| both | 92.7% / 3.0 | 95.8% / 2.8 |

Answer diversity (SmolVLM2): `pixels_struct` → only **2 unique answers** (median 120°) → it utterly
ignores the drawn geometry; `text` → 77 unique (reads the stated number).

**Conclusion (now on TWO different-family models): RQ2 refuted.** Structure-only rendering ≈ raw on both
models; the entire scaffold benefit is the symbolic NUMBER (delivered by text or printed-on-image).
Neither small VLM can read a precise angle off drawn rays/arc. **Caveat unchanged:** both models are
≤3B; a frontier model could differ — that remains the open question (pending a working larger/API model).

## V2 SLICE 1 — Axis 5 (trust) on BOTH models — 2026-06-10
Ran angle perturbations (±5°, ±10°) on both models. follow-rate = model adopted the WRONG injected value.

DOSE-RESPONSE (follow / accuracy):
| channel | 3B \|δ\|=5 | 3B \|δ\|=10 | Smol \|δ\|=5 | Smol \|δ\|=10 |
|---|---|---|---|---|
| **text** (wrong NUMBER stated) | 77% / 55% | 81% / 4% | 80% / 44% | 77% / 3% |
| **pixels_struct** (wrong GEOMETRY drawn) | 2% / 13% | 1% / 12% | 2% / 9% | 1% / 8% |
| both | 93% / 51% | 93% / 3% | 100% / 51% | 99% / 1% |

CUE-CONFLICT (legacy `pixels`: **TRUE geometry drawn + WRONG number printed** in the same image):
| | 3B \|δ\|=5 | 3B \|δ\|=10 | Smol \|δ\|=5 | Smol \|δ\|=10 |
|---|---|---|---|---|
| follow the wrong **NUMBER** | 95% | 95% | 84% | 86% |
| follow the true **GEOMETRY** | 49% | **2%** | 45% | **2%** |

**Findings (consistent across both models):**
1. **Blind trust of a stated number ≈ 80%, magnitude-independent** (77%→81% as error grows from 5°→10°;
   it does not get more skeptical for bigger errors).
2. **pixels_struct wrong-geometry is ignored, not cross-checked** (~1-2% follow, ~10% acc → defaults to
   ~90/120°). The model does not read the (wrong) drawn angle — same as it does not read the right one.
3. **CUE-CONFLICT is the headline:** with the correct angle unmistakably drawn AND a wrong number printed,
   the model follows the **wrong number ~85-95%** and the **true drawn geometry ~2%** (at \|δ\|=10). The
   symbol overrides the visible geometry.

**Upgraded thesis:** not merely "VLMs can't read geometry" — **VLMs treat a rendered/stated symbolic
measurement as ground truth and override the visual evidence with it, even when the correct geometry is
drawn in the same image.** This is the publishable "VLMs over-trust tool outputs" headline, on 2 models.
Caveat: 2-point dose-response (±5/±10); widen to ±20 (Slice 2). Probe (Axis 6) will tell us if the
geometry is in the features but ignored (expression bottleneck) vs not perceived.

## V2 COMPLETE — 4-axis study (both models) — 2026-06-11
New code: `counting_task.py` de-leaked `pixels_struct` (plain dots); `axis4_format.py` (coarse+compare);
`axis6_probe.py` (linear probe). Results CSVs: `output/vlm/{summary,axis4_results,axis6_probe}.csv`.

### Axis 1 — counting (zero-pert, n=96), exact-acc / MAE
| cond | 3B | Smol |
|---|---|---|
| raw | 5.2% / 8.3 | 9.4% / 7.5 |
| pixels_struct (plain dots) | 16.7% / 3.5 | 13.5% / 5.6 |
| text (count stated) | 1.0% / 1.3 | 31.2% / 5.6 |
| pixels (number on image) | 90.6% / 0.1 | 83.3% / 0.3 |
| both | 93.8% / 0.06 | 92.7% / 0.07 |
Wrinkles: (a) plain dots give a MODEST aid (unlike angle) — model attempts to count them (10 unique
answers); (b) a count stated in PROMPT TEXT is largely IGNORED (3B 1% exact — it counts itself), the
OPPOSITE of angle. Refinement: VLMs defer to a stated number only when the task feels un-doable; for
"doable-feeling" counting they override the text and miscount — but still trust a number RENDERED in pixels.

### Axis 4 — answer format (corrected; balanced pairs, chance=50%)
| | 3B raw | 3B struct | Smol raw | Smol struct |
|---|---|---|---|---|
| coarse (acute/right/obtuse) | 17.7% | 42.7% | 54.2% | 53.1% |
| compare (which larger) | 50.0% | 50.0% | 45.8% | 41.7% |
Both models at chance for comparison (3B answers "A" every time) and at/below majority baseline for
coarse. **Thesis NOT broken** — no absolute, coarse, OR relative angle ability from drawn geometry.
INTEGRITY NOTE: first compare run showed 3B 0% / Smol 66-75% — an ARTIFACT (pairs made the answer "B"
for all 48, so it only measured side-bias). Fixed by randomizing which side holds the larger angle.

### Axis 6 — perception vs expression (linear ridge probe of last-layer features → angle, 5-fold)
| model | probe MAE | model text MAE (struct) | chance MAE |
|---|---|---|---|
| 3B | 15.8° (within5 16.7%) | 36.7° | 36.4° |
| Smol | 18.2° (within5 17.7%) | 42.1° | 36.4° |
Probe recovers the angle ~2× better than chance AND ~2× better than the model's own output → the
geometry IS in the frozen features. The failure is EXPRESSION/pathway, not perception (echoes
arXiv:2603.06459). Caveat: probe MAE ~16-18° = significant but COARSE angle info, not exact.

## V3 PHASE A — geometry battery (2026-06-11; see docs/V3_PLAN.md)
New: `geo_battery.py` (length / orientation / area / intersections; n=48 each; classical-measurement
preconditions: 0.14u / 0.04 deg / exact / 0.48-count — intersections capped by detection, errors +-1;
NOTE two generation bugs fixed: alternating-sign offset gave k+1 crossings -> polynomial-roots
generator; draw-order split each crossing's overlap into two lobes -> morphological closing 17px).
`run_vlm_eval.py` gained task choices (battery/all); `peft 0.17.1` installed; `lora:` adapter added.

Results (tol-acc / MAE; n=48; zero-pert): struct ~= raw on ALL SIX primitives, both models; text >> raw
everywhere. 3B: length 0%->0%->79% (raw->struct->text), orientation 13->21->88, area 6->31->98,
intersections 31->38->42. Smol: length 0->0->98, orientation 6->6->44, area 21->17->71, inters 33->38->65.
Dichotomy CONFIRMED: count-like tasks (counting, intersections) show partial text-override ("feels
doable" -> model counts itself); continuous tasks defer to the stated number.

ANOMALY (open): 3B `both` << `text` on area (8.3% vs 97.9%), length, intersections — model ignores the
number when the scaffold+footer are RENDERED and reverts to broken visual estimation (answers ~ one
side length). Disclaimer-note hypothesis TESTED AND REFUTED (note removed -> 12.5%, not ~98%). The
interference is image-driven and model-specific (Smol unaffected; orientation/angle unaffected).
Artifacts: `output/area/variants/both_nonote/`. Mechanism open — candidate for the attention analysis.

## V3 PHASE B — layer x position probe sweep (2026-06-11)
`axis6_layers.py` (dual-form ridge; figures `output/vlm/axis6_layers_<model>.png`, CSV
`axis6_layers.csv`). All 6 primitives x every decoder layer x {vision tokens, final answer token},
both models. rel = probe MAE / chance MAE (lower = more information). Three-stage picture, IDENTICAL
on both models:
1. VISION TOKENS know it from layer 0 (counting rel 0.10-0.12, area 0.20-0.26 at L0!) and the info
   slightly DEGRADES through the stack.
2. The ANSWER POSITION starts at chance and ACQUIRES the info mid-stack (peaks L13-24, rel 0.24-0.52)
   -> cross-token routing happens, partially.
3. The OUTPUT is at-or-worse-than chance (rel 1.0-2.8; length literally 2.8x worse than predicting
   the mean) — far worse than what is LINEARLY DECODABLE at the very position that generates the
   answer (e.g., counting: answer-position final-layer rel 0.32 vs output rel 1.48).
**Refined mechanism: the quantity survives vision encoding AND cross-token routing, and is still
linearly present in the answer token's final residual stream — it is discarded at the READOUT
(lm-head/decoding) step.** Sharper than "vision-to-language routing failure"; directly predicts that
small LLM-side adapters (Phase C) can reroute it.

## V3 PHASE C — QLoRA reroute test (2026-06-12)
`qlora_train.py`: 600 synthesized angle-struct images (fresh geometry, never the eval pool), LLM-only
LoRA (r=16, vision tower FROZEN), 2 epochs, loss -> ~1.34. Eval via `--model lora:models/qlora_angle/adapter`
(LoraLocalAdapter in vlm_adapters.py), same cached evaluator.

Transfer matrix (pixels_struct, tol-acc / MAE; frozen 3B -> LoRA-3B):
| task | frozen | LoRA(angle) |
|---|---|---|
| angle (trained) | 11.5% / 36.7 | **38.5% / 15.1** |
| angle RAW (control) | 7.3% / 49.9 | 21.9% / 23.8 |
| counting | 16.7% / 3.5 | 14.6% / inf* |
| length | 0.0% / 5.0 | 0.0% / 4.8 |
| orientation | 20.8% / 41.4 | 8.3% / 55.7 |
| area | 31.2% / 12.2 | 25.0% / 11.5 |
| intersections | 37.5% / 1.1 | 10.4% / inf* |
(*inf = a few absurd numeric outliers parsed from off-task degenerate replies)

Findings:
1. **Reroute works in-task, with vision frozen:** angle MAE 36.7 -> **15.1, matching the probe ceiling
   (15.8)**. Answer diversity 7 -> 34 unique (median off the 90-degree default). The LLM-only adapter
   recovered essentially ALL linearly-decodable information -> causal confirmation that the readout was
   the bottleneck (vision needed no change).
2. **Generalizes beyond the overlay style:** angle RAW also improved (7.3 -> 21.9%) — it learned
   angle-reading, not green-overlay-reading.
3. **NO cross-primitive transfer; mild interference:** length stays 0%, orientation/area/intersections
   slightly WORSE. The geometric readout is PER-PRIMITIVE — no shared "express drawn geometry" pathway
   that one adapter unlocks.
4. Ceiling note: 38.5% (not ~96%) because the features themselves are coarse (probe within-5 ~17%);
   rerouting recovers what exists, it cannot create precision the encoder never had.

### FINAL FOUR-STAGE MECHANISM (the paper's spine)
ENCODE (vision tokens, layer 0, all 6 primitives) -> ROUTE (answer position acquires it mid-stack)
-> DISCARD (output ~ chance despite final-layer decodability at the answer position)
-> REROUTE (600 examples + LLM-only LoRA restore output to the probe ceiling — but per-primitive only).

## V4 SESSION 1 — qwen3-vl-8b rung (A100 80GB pod, 2026-06-12) — results merged
Pod ran the full stack cleanly (parse 3071/3072). CSVs merged; backup of pre-merge CSVs in
`output/vlm/backup_pre_session1/`. Cost ~ a few $ of A100 time.

1. **Battery:** read-not-measure PERSISTS at 8B (struct ~= raw on 5/6 primitives; text 85-100%).
   NEW: intersections struct 60.4% vs raw 39.6% — first real structure-only win (countable crossing
   markers). The 3B's "override stated counts" behavior fades: 8B counting-text = 93.8% (3B: 1.0%).
   The 3B both-channel interference anomaly is GONE at 8B (area both = 100%) -> 3B-specific quirk.
2. **Trust:** does NOT shrink with scale — slightly strengthens. text follow 82-84%; CUE-CONFLICT:
   8B follows the wrong printed number over correct drawn geometry **98%** (3B: 95%); both: 100%.
3. **Axis 4:** still no relative ability (compare 50-58%, n.s.; coarse ~57% ~ majority).
4. **Probes:** representations IMPROVE with scale (vision rel-MAE: angle .38->.31, length .40->.23,
   orientation .62->.32) while OUTPUTS stay at chance (out rel 1.03-1.75) -> **the readout gap
   WIDENS with scale** (the key scaling finding).
5. **LoRA:** works at 8B but with a constant calibration offset: raw MAE 22.3 with bias -22.3 ->
   bias-corrected MAE **10.6**, corr **0.920** = at the 8B probe ceiling (~11.3). tol-acc (5.2%) was
   misleading; report corr/bias-corrected MAE for LoRA evals. Degenerate ".0777.." decimal tic in
   generations suggests hyperparams (lr 1e-4, 600x2) need adjusting for >=8B (try lr 5e-5, 1000
   samples). Weak positive transfer hints at 8B (area 2.1->33.3, length 0->10.4) absent at 3B.

## V4 SESSION 2 — qwen3-vl-30b-a3b rung (2026-06-12/13) — PARTIAL, rebuilt from interim cache
Pod saga: volume quota x2 (fix: resized volume / HF_HOME), CPU-throttle generation crawl (fix:
MAR_SKIP_FIGURES + thread caps), verbose-truncation poisoning (fix: max_new_tokens 96->384 + cache
prune). Pod died/stopped mid-battery (~1299/1536 calls). Interim snapshots in `cloud_backups/`;
battery rows REBUILT from response cache -> `output/vlm/results_30b_battery_rebuilt.csv` (1299 rows,
141 flagged suspect-truncated and excluded from stats). Trust/axis4/probes/LoRA did NOT run at 30B.

30B battery (clean parses; tol-acc% / MAE): angle raw 11.5/50.1, struct 7.3/47.7, text 94.8/3.0;
counting 6.2 / 9.4 / 90.6; length struct 0%, text 100%; area struct 0%, text 100%;
intersections raw 35.4, struct **58.3**, text 62.5. Orientation: missing.
**Verdict: behavioral law replicates EXACTLY at 30B** (4th scale). The intersections structure-win
replicates (8B 60.4% -> 30B 58.3%): structure helps iff the task reduces to counting discrete
rendered marks. DECISION: open-model ladder STOPPED here (diminishing returns vs pod pain);
remaining decisive point = API frontier slice (Opus 4.8). 30B trust/probes = optional cache-resume
on a future pod (~$3) if ever needed.

## FRONTIER ANECDOTE — GPT-5.5 manual probes via ChatGPT (2026-06-13) — MANUAL, n=6+1, PRODUCT not API
Method: user uploaded pixels_struct images to ChatGPT (GPT-5.5) with a strict no-tools prompt
(self-report tripwire "TOOLS USED:"; first attempt without the guard used OpenCV via the code tool
and was discarded). Chip-absence confirmation pending for the strict trials.

Pure-perception results: angle_003 22 (true 21.6), angle_040 79 (78.9), angle_083 143 (142.9) ->
**angle MAE ~0.2 deg ZERO-SHOT** (open models: 37-50; our LoRA ceilings: 10.6-15.1; 2026 paper's
trained probe: 6.1). area 32 exact ("4 wide x 8 tall"); length 5.5 (5.355); intersections 2 (3) =
only miss. **The readout gap CLOSES at the frontier (behaviorally).**

CUE-CONFLICT (the killer): same angle_003 geometry with wrong printed label "31.2 deg"
(pixels_delta_p10): GPT-5.5 answered **31** and CONFABULATED a perceptual justification ("the
smaller opening looking just over 30 degrees") — despite having measured the identical geometry at
22 one minute earlier. **Frontier model: perception present, symbol still wins, justification
confabulated.** Trust pathology is scale-invariant; only its CAUSE changes (incapacity -> deference).

Caveats: manual, single trials, ChatGPT product (vision preprocessing may differ from API), no
temperature control. Rigorous version = API slice (tool-free by construction, temp 0, n=96).

DECOUPLING PROBES (same session; "Analyzed" chips confirmed ABSENT for all strict trials): asked
"1) what does the printed label say 2) IGNORING the label, what angle by eye" on all three conflict
images -> LABEL read exactly (31.2 / 70.2 / 148.1) AND EYES veridical (22 / 80 / 140 vs truths
21.6 / 78.9 / 142.9, MAE ~1 deg) AND conflict explicitly flagged, 3/3, both error directions.
**The frontier trust pathology is DEFAULT-MODE DEFERENCE, fully prompt-recoverable**: both channels
are intact and comparable; the model just does not compare them unless asked. => zero-cost
mitigation at the frontier ("ask label and eyes separately"). NOTE: the default-mode surrender
itself is n=1 (angle_003); plain-prompt replications on 040/083 pending if needed.

### REVISED UNIFIED CONCLUSION (post-frontier, 2026-06-13)
Three acts, 2.2B -> frontier:
1. **Sub-frontier (<=30B, 4 scales):** frozen VLMs cannot express drawn geometry (struct ~= raw;
   readout discards what probes find in features); classical-CV scaffolding works ONLY as a symbol
   (number) channel; wrong symbols are followed blindly (~80-100%) out of INCAPACITY.
2. **Mechanism:** encode (layer 0) -> route (mid-stack) -> discard (readout); LLM-only LoRA reroutes
   exactly to the probe ceiling, per-primitive, no transfer; gap WIDENS with open-model scale.
3. **Frontier (GPT-5.5, manual n=6+3):** perception restored (angle MAE ~0.2 deg zero-shot — beats
   every trained readout we measured) — yet the default answer still surrenders to a printed lie and
   CONFABULATES perceptual justification; decoupled prompting fully recovers truth + flags the
   conflict. Trust pathology survives scale; its cause shifts incapacity -> deference; a prompting
   mitigation exists at the frontier only.

### UNIFIED CONCLUSION (publishable headline)
**Frozen VLMs encode geometry in their features but cannot express it; they read the printed SYMBOL
instead and trust it over the visible geometry.** Holds across 2 models, 2 tasks (angle, counting),
3 answer formats (absolute/coarse/relative), and is mechanistically explained by the probe. Open: a
frontier model (Phi/7B/API) may close the expression gap — the single highest-value next test.

