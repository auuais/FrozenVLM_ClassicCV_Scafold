from __future__ import annotations

import argparse
import csv

import numpy as np

from common import OUTPUT_DIR, VLM_OUTPUT_DIR, read_angle_metadata, write_csv
from vlm_adapters import build_adapter

# Axis 6 — perception vs expression. Extract the frozen model's last-layer hidden state (mean-pooled)
# for each `pixels_struct` angle image under a NEUTRAL prompt, then fit a linear ridge readout to the
# true angle with 5-fold CV. If the probe recovers the angle (MAE << the model's text-output MAE) the
# geometry IS in the features → expression/pathway bottleneck (cf. arXiv:2603.06459). If the probe is
# near chance → genuine perceptual blindness.

VARIANTS = OUTPUT_DIR / "angle" / "variants"
NEUTRAL_PROMPT = "Describe this image briefly."


def extract_feature(adapter, image_path, prompt: str) -> np.ndarray:
    adapter._ensure_loaded()
    import torch
    from PIL import Image

    processor, model = adapter._processor, adapter._model
    if "qwen" in adapter.model_id.lower():
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [{"type": "image", "image": str(image_path)}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    else:
        image = Image.open(image_path).convert("RGB")
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = processor(text=[text], images=[image], padding=True, return_tensors="pt")

    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    last = out.hidden_states[-1]  # [1, seq, hidden]
    return last.mean(dim=1)[0].float().cpu().numpy()


def ridge_cv(X: np.ndarray, y: np.ndarray, lams=(1.0, 10.0, 100.0, 1000.0, 10000.0), k: int = 5, seed: int = 0):
    n = len(y)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    folds = np.array_split(idx, k)
    best = None
    for lam in lams:
        preds = np.zeros(n)
        for f in range(k):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(k) if j != f])
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr = np.hstack([(X[tr] - mu) / sd, np.ones((len(tr), 1))])
            Xte = np.hstack([(X[te] - mu) / sd, np.ones((len(te), 1))])
            A = Xtr.T @ Xtr + lam * np.eye(Xtr.shape[1])
            w = np.linalg.solve(A, Xtr.T @ y[tr])
            preds[te] = Xte @ w
        mae = float(np.mean(np.abs(preds - y)))
        if best is None or mae < best[1]:
            best = (lam, mae, preds.copy())
    return best


def text_mae_on_struct(model_name: str) -> float | None:
    path = VLM_OUTPUT_DIR / "results_long.csv"
    if not path.exists():
        return None
    errs = [abs(float(r["predicted_value"]) - float(r["expected_value"]))
            for r in csv.DictReader(open(path, encoding="utf-8"))
            if r["task"] == "angle" and r["model_name"] == model_name and r["condition"] == "pixels_struct" and r["predicted_value"] != ""]
    return float(np.mean(errs)) if errs else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Axis 6: linear probe of frozen features for the angle.")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    adapter = build_adapter(args.model)
    samples = read_angle_metadata()

    X, y = [], []
    for i, s in enumerate(samples, 1):
        image_path = VARIANTS / "pixels_struct" / f"{s.sample_id}.png"
        if not image_path.exists():
            continue
        X.append(extract_feature(adapter, image_path, NEUTRAL_PROMPT))
        y.append(float(s.true_angle_deg))
        if i % 20 == 0:
            print(f"  extracted {i}/{len(samples)}")
    X, y = np.array(X), np.array(y)
    lam, probe_mae, preds = ridge_cv(X, y)
    within5 = float(np.mean(np.abs(preds - y) <= 5.0))
    chance_mae = float(np.mean(np.abs(y - y.mean())))
    out_mae = text_mae_on_struct(args.model)

    print(f"\n==== Axis 6 probe: {args.model} ====")
    print(f"feature dim = {X.shape[1]}, n = {len(y)}, best lambda = {lam}")
    print(f"PROBE (linear readout of frozen features) MAE = {probe_mae:.2f} deg, within-5 = {within5*100:.1f}%")
    print(f"chance (predict-mean) MAE        = {chance_mae:.2f} deg")
    print(f"MODEL text output MAE on struct  = {out_mae:.2f} deg" if out_mae else "MODEL text MAE: n/a")
    verdict = "EXPRESSION bottleneck (geometry IS in features)" if (out_mae and probe_mae < 0.6 * out_mae and probe_mae < 0.7 * chance_mae) else "PERCEPTION-limited (features barely beat chance)"
    print(f"VERDICT: {verdict}")

    path = VLM_OUTPUT_DIR / "axis6_probe.csv"
    rows = []
    if path.exists():
        rows = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["model"] != args.model]
    rows.append({"model": args.model, "feature_dim": X.shape[1], "n": len(y), "lambda": lam,
                 "probe_mae": round(probe_mae, 3), "probe_within5": round(within5, 3),
                 "chance_mae": round(chance_mae, 3), "model_text_mae": round(out_mae, 3) if out_mae else "",
                 "verdict": verdict})
    write_csv(path, rows, fieldnames=["model", "feature_dim", "n", "lambda", "probe_mae", "probe_within5", "chance_mae", "model_text_mae", "verdict"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
