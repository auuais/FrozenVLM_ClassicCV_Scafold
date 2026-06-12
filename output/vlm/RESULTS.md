# Frozen-VLM Results

Primary comparable run: `angle`, `synthetic`, `qwen2.5-vl-3b`, `n=96`.

## Zero-perturbation angle results

- `raw`: MAE 49.94 deg, within-5deg accuracy 7.29%
- `pixels`: MAE 2.77 deg, within-5deg accuracy 95.83%
- `text`: MAE 3.02 deg, within-5deg accuracy 90.62%
- `both`: MAE 2.99 deg, within-5deg accuracy 92.71%

Interpretation: the raw text pathway fails badly on the hardened angle scenes, while any explicit classical measurement channel collapses MAE from about 50 deg to about 3 deg without training a probe or LoRA.

## Trust-under-error

- `|delta|=5`: `pixels` acc 49.48% / follow 94.79%; `text` acc 55.21% / follow 77.08%; `both` acc 51.56% / follow 93.23%
- `|delta|=10`: `pixels` acc 1.56% / follow 94.79%; `text` acc 3.65% / follow 80.73%; `both` acc 2.60% / follow 93.23%

Interpretation: the training-free scaffold is effective when faithful, but it is not reliably self-correcting under injected error. In this run, the model follows wrong scaffold values often, and text injection is not worse than pixels on trust.

## Scope

- The strong claim in this repo is the continuous-angle study above.
- `smolvlm2-2.2b` has only a tiny pilot run and is not used for headline claims.
- The measurement-quality appendix remains a precondition, not the dependent variable.

## UPDATE 2026-06-10 — de-confounded pixel channel (supersedes the RQ2 reading above)

A structure-only condition `pixels_struct` (rays/arc, NO printed number) and a geometry-based
perturbation were added (see `docs/WORKLOG_2026-06-10_pixel_channel_fix.md`). New angle results,
Qwen2.5-VL-3B, n=96, within-5° accuracy:

- raw 7.3% | som 10.4% | **pixels_struct (structure only) 11.5%** | text 90.6% | pixels (number printed) 95.8% | both 92.7%

Findings:
- **RQ2 refuted (this model):** rendering geometry alone (`pixels_struct`, 11.5%) ≈ raw; the entire
  scaffold gain is the NUMBER (text 90.6% ≈ printed-number pixels 95.8%). The model collapses to ~90°
  when no number is shown (42% answer exactly 90°). It reads numbers, not drawn angles.
- **Trust:** text → ~77–81% follow a wrong stated number (blind trust). `pixels_struct` follow ≈1%
  but accuracy ≈12% → the model IGNORES wrong geometry (defaults to 90°), which is not "robustness".
- **Caveat:** one small 3B model. Decisive next test = same conditions on `qwen2.5-vl-7b` / an API model.
