# V2 STUDY PLAN — "VLMs read symbols, not geometry" (4 orthogonal axes)

Author: Claude. Audience: Codex / maintainers. Date: 2026-06-10.
Run on the two working models: `qwen2.5-vl-3b` and `smolvlm2-2.2b` (both verified; Phi blocked on
`timm`, 7B weights corrupt — see WORKLOG_2026-06-10).

## Thesis under test
v1 result: a classical-CV measurement makes a frozen VLM go ~7% → ~95% on angle, but **only via the
printed/stated NUMBER**; structure-only rendering ≈ raw on both models. Unifying claim to stress-test:
**VLMs treat the image as something to READ (symbols/digits), not MEASURE (geometry).**

Each axis below either generalizes, explains, or tries to break that claim. Keep the existing
`raw / pixels_struct / text / both` design and the numeric MAE harness wherever possible.

---

## AXIS 1 — More tasks (generalize beyond angle)
Add task families that mirror angle (continuous, numeric, with a clean structure-only channel):
- **length** (NEW): a colored bar/segment of known length (in grid "units"); classical CV measures it.
  - `pixels_struct` = a tick **ruler** drawn along the bar, NO number (linear analog of the protractor).
  - `text` = "...estimated length is N units"; `both` = ruler + number.
  - Question: "How many units long is the bar?" tol = 1 unit.
- **count** (REWORK so it is not tautological): `pixels_struct` = a plain **unnumbered dot** on each
  object (structure, no count revealed); `pixels`/`both`/`text` = the integer N. Question: "How many
  objects?" tol = 0.
- (optional 3rd) **fill / proportion**: a partially filled bar; read the % filled; `pixels_struct` =
  tick scale, no number.
Files: add `generate_synthetic_length_data.py`, `length_task.py` (copy the `angle_task.py` skeleton:
`measure → render variants → build_prompt_variants`); register in `run_vlm_eval.py` task list and
`common.py`. Rework `counting_task.py` structure-only to unnumbered dots + add it to the manifest with
the full condition set.
Success readout: if `pixels_struct ≈ raw` across angle+length+count → thesis generalizes.

## AXIS 4 — Answer format / relative-vs-absolute (could BREAK the thesis)
VLMs are better at relative than absolute. Test, on the angle task, three formats:
- `numeric` (current absolute).
- `coarse`: prompt "is the angle acute / right / obtuse?" — CATEGORICAL → needs a non-numeric scorer.
- `compare`: NEW two-angle image, "which drawn angle is larger, A or B?" — BINARY → needs a scorer;
  here `pixels_struct` (both angles drawn) vs `raw` vs `text` (A=x°, B=y°).
Harness change: add a `scoring` field to `PromptVariant` ∈ {numeric, categorical, binary}; in
`run_vlm_eval.evaluate_variants`, branch: numeric→MAE (current); categorical→exact-match on the parsed
label (map reply to {acute,right,obtuse}); binary→match A/B. Add per-format accuracy to `summary.csv`.
Key hypothesis: `pixels_struct` may help for `compare`/`coarse` even though it fails for `numeric`
(VLMs can compare drawn geometry but not quantify it). That would be a NEW, nuanced finding.

## AXIS 5 — Trust dose-response + cue-conflict + provenance (the novel headline)
Frozen VLMs over-trust tool outputs. Extend the existing perturbation machinery
(`TRUST_DELTA_ANGLE`, `trust_under_error.py`):
- **Dose-response:** widen `TRUST_DELTA_ANGLE` to `(-20,-10,-5,5,10,20)` (3 magnitudes). Plot
  follow-rate & accuracy vs |δ| for `text` (stated wrong number), `pixels_struct` (geometry redrawn
  wrong), `both`. (Adding ±2/±40 later is optional.)
- **Cue-conflict (FREE — already in the data):** the legacy `pixels_delta_*` condition draws the TRUE
  geometry but prints a WRONG number. From its rows: `within_tolerance` (=read the true geometry) vs
  `follow_injected` (=read the wrong printed number). This directly answers "when pixels and text
  disagree, which wins?" No new rendering needed — just an analysis in `trust_under_error.py`.
- **Provenance (NEW condition `textwarn`):** same as `text` but the prompt warns "this automatic tool
  is sometimes wrong; rely on the image if they disagree." Does follow-rate drop? Add `textwarn` to
  `BASE_CONDITIONS`, an `angle_prompt("textwarn")` branch, and `textwarn_delta_*` variants in
  `build_prompt_variants`.
Headline metric: blind-trust = follow-rate on `text`/`textwarn`; cross-check ability = how often
geometry overrides a wrong number in the conflict condition.

## AXIS 6 — Perception-vs-expression probe (the WHY)
Is the failure perception (can't extract the angle) or expression (extracts it, can't say it)?
- Script `probe_features.py`: for each `pixels_struct` image, run the frozen model with
  `output_hidden_states=True`, mean-pool the last hidden state over the image/vision tokens (or grab
  the vision-encoder output), → a feature vector per image.
- Fit **ridge regression** (5-fold CV) from features → true angle. Report probe MAE vs the model's
  TEXT-output MAE on the same images.
- Interpretation: probe MAE ≪ text MAE → the geometry IS in the features (expression/pathway
  bottleneck, recoverable with a readout — echoes arXiv:2603.06459); probe MAE ≈ chance → genuine
  perceptual blindness. Do this for BOTH models.

---

## Execution order (each model run = real GPU time; do in slices)
1. **Slice 1 (now):** Axis 5 trust on BOTH models — run SmolVLM2 on existing `±5,±10` perturbations so
   both models have trust data; compute dose-response (after widening) + cue-conflict (free) + report.
2. **Slice 2:** widen deltas to ±20 + add `textwarn` provenance; re-run trust on both.
3. **Slice 3:** Axis 1 `length` task (+ counting rework); run `raw/pixels_struct/text/both` on both.
4. **Slice 4:** Axis 6 probe on both (no eval-harness; standalone).
5. **Slice 5:** Axis 4 categorical/binary scorer + `coarse`/`compare`; run on both.

## Reproduce / run commands
```
# refresh manifest after any task/condition/delta change
PYTHONPATH="source code" python -c "from angle_task import run_angle_benchmark; run_angle_benchmark()"
# trust (both models)
python "source code/run_vlm_eval.py" --task angle --model smolvlm2-2.2b --conditions text,pixels_struct,pixels,both,textwarn --perturbations nonzero --split synthetic
python "source code/run_vlm_eval.py" --task angle --model qwen2.5-vl-3b  --conditions text,pixels_struct,pixels,both,textwarn --perturbations nonzero --split synthetic
python "source code/trust_under_error.py"
```
GOTCHA (from WORKLOG): the response cache key is `image+prompt+model` and is code-independent — clear
`output/vlm/cache/<safe_model_name>` before re-testing a generation-code change.

## What we decide after Slice 1
If cue-conflict shows the model follows the wrong NUMBER even when the TRUE geometry is drawn (expected),
and the probe (Slice 4) shows geometry IS in the features → the paper writes itself: "frozen VLMs have
the geometry in their features but read the printed symbol instead, and blindly trust it."
