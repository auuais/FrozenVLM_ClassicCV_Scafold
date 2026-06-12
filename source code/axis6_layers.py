from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from common import DATA_DIR, OUTPUT_DIR, VLM_OUTPUT_DIR, read_csv_rows, write_csv
from vlm_adapters import build_adapter

# Phase B of V3 (docs/V3_PLAN.md): layer-wise, position-wise probing of continuous geometric
# quantities. For each primitive's `pixels_struct` images we run one forward pass with
# output_hidden_states=True and probe EVERY decoder layer at TWO positions:
#   vision  = mean over image-pad token positions (what the model SEES),
#   last    = the final token position (what conditions the ANSWER).
# The expression-bottleneck prediction: vision-position probes recover the quantity through the
# stack while last-position probes stay near chance — information present but never routed to
# the output pathway.

PROBE_TASKS = ("angle", "counting", "length", "orientation", "area", "intersections")
NEUTRAL_PROMPT = "Describe this image briefly."


def task_ground_truth(task: str) -> dict[str, float]:
    if task == "angle":
        rows = read_csv_rows(DATA_DIR / "synthetic_angle" / "metadata.csv")
        return {r["sample_id"]: float(r["true_angle_deg"]) for r in rows}
    if task == "counting":
        rows = read_csv_rows(DATA_DIR / "synthetic_counting" / "metadata.csv")
        return {r["sample_id"]: float(r["true_count"]) for r in rows}
    rows = read_csv_rows(DATA_DIR / f"synthetic_{task}" / "metadata.csv")
    return {r["sample_id"]: float(r["true_value"]) for r in rows}


def build_inputs(adapter, image_path: Path, prompt: str):
    processor = adapter._processor
    if "qwen" in adapter.model_id.lower():
        from qwen_vl_utils import process_vision_info

        messages = [{"role": "user", "content": [{"type": "image", "image": str(image_path)}, {"type": "text", "text": prompt}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_inputs, video_inputs = process_vision_info(messages)
        return processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[image], padding=True, return_tensors="pt")


def vision_token_positions(input_ids: np.ndarray) -> np.ndarray:
    # Image-pad tokens dominate the sequence as a long run of one repeated id; pick the most
    # frequent id (must repeat >50x) — model-agnostic for Qwen-VL and SmolVLM/Idefics3 alike.
    counts = Counter(input_ids.tolist())
    token_id, count = counts.most_common(1)[0]
    if count < 50:
        raise RuntimeError("Could not identify vision tokens (no dominant repeated token id).")
    return np.where(input_ids == token_id)[0]


def extract_layer_features(adapter, image_path: Path):
    adapter._ensure_loaded()
    import torch

    model = adapter._model
    inputs = build_inputs(adapter, image_path, NEUTRAL_PROMPT)
    device = next(model.parameters()).device
    inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs, output_hidden_states=True)
    ids = inputs["input_ids"][0].cpu().numpy()
    vision_pos = vision_token_positions(ids)
    vision_feats, last_feats = [], []
    for layer_state in out.hidden_states:  # (n_layers+1) x [1, seq, hidden]
        layer = layer_state[0].float().cpu().numpy()
        vision_feats.append(layer[vision_pos].mean(axis=0))
        last_feats.append(layer[-1])
    return np.array(vision_feats), np.array(last_feats)  # [L+1, hidden] each


def ridge_cv_mae(X: np.ndarray, y: np.ndarray, lams=(1.0, 10.0, 100.0, 1000.0, 10000.0), k: int = 5, seed: int = 0) -> float:
    n = len(y)
    rng = np.random.default_rng(seed)
    folds = np.array_split(rng.permutation(n), k)
    best = None
    for lam in lams:
        preds = np.zeros(n)
        for f in range(k):
            te = folds[f]
            tr = np.concatenate([folds[j] for j in range(k) if j != f])
            mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
            Xtr, Xte = (X[tr] - mu) / sd, (X[te] - mu) / sd
            y_mu = y[tr].mean()
            # dual (kernel) form: hidden dim >> n, so solve the n_tr x n_tr system instead
            alpha = np.linalg.solve(Xtr @ Xtr.T + lam * np.eye(len(tr)), y[tr] - y_mu)
            preds[te] = Xte @ (Xtr.T @ alpha) + y_mu
        mae = float(np.mean(np.abs(preds - y)))
        if best is None or mae < best:
            best = mae
    return best


def run_model(model_name: str, tasks: list[str]) -> list[dict[str, object]]:
    adapter = build_adapter(model_name)
    rows: list[dict[str, object]] = []
    for task in tasks:
        truth = task_ground_truth(task)
        struct_dir = OUTPUT_DIR / task / "variants" / "pixels_struct"
        sample_ids = sorted(sid for sid in truth if (struct_dir / f"{sid}.png").exists())
        if not sample_ids:
            print(f"[{task}] no pixels_struct images found, skipping")
            continue
        vision_stack, last_stack, y = [], [], []
        for i, sid in enumerate(sample_ids, 1):
            vision_feats, last_feats = extract_layer_features(adapter, struct_dir / f"{sid}.png")
            vision_stack.append(vision_feats)
            last_stack.append(last_feats)
            y.append(truth[sid])
            if i % 24 == 0:
                print(f"  [{task}] extracted {i}/{len(sample_ids)}")
        vision_stack = np.stack(vision_stack)  # [n, L+1, hidden]
        last_stack = np.stack(last_stack)
        y = np.array(y)
        chance = float(np.mean(np.abs(y - y.mean())))
        n_layers = vision_stack.shape[1]
        for layer in range(n_layers):
            for position, stack in [("vision", vision_stack), ("last", last_stack)]:
                mae = ridge_cv_mae(stack[:, layer, :], y)
                rows.append({"model": model_name, "task": task, "layer": layer, "position": position,
                             "probe_mae": round(mae, 4), "chance_mae": round(chance, 4), "n": len(y)})
        best_v = min(r["probe_mae"] for r in rows if r["task"] == task and r["position"] == "vision" and r["model"] == model_name)
        best_l = min(r["probe_mae"] for r in rows if r["task"] == task and r["position"] == "last" and r["model"] == model_name)
        print(f"[{task}] chance={chance:.2f}  best vision-probe={best_v:.2f}  best last-probe={best_l:.2f}")
    return rows


def save_figures(all_rows: list[dict[str, object]]) -> None:
    models = sorted({str(r["model"]) for r in all_rows})
    for model in models:
        rows = [r for r in all_rows if r["model"] == model]
        tasks = sorted({str(r["task"]) for r in rows})
        fig, axes = plt.subplots(1, 2, figsize=(15, 5.5), sharey=False)
        for ax, position in zip(axes, ["vision", "last"]):
            for task in tasks:
                tr = sorted([r for r in rows if r["task"] == task and r["position"] == position], key=lambda r: int(r["layer"]))
                if not tr:
                    continue
                chance = float(tr[0]["chance_mae"])
                layers = [int(r["layer"]) for r in tr]
                rel = [float(r["probe_mae"]) / chance for r in tr]
                ax.plot(layers, rel, linewidth=2, label=task)
            ax.axhline(1.0, color="gray", linestyle="--", linewidth=1, label="chance")
            ax.set_xlabel("layer")
            ax.set_ylabel("probe MAE / chance MAE")
            ax.set_title(f"{model} — {position} tokens")
            ax.grid(True, alpha=0.25)
            ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(VLM_OUTPUT_DIR / f"axis6_layers_{model}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Layer x position probing of geometric quantities.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--tasks", default=",".join(PROBE_TASKS))
    args = parser.parse_args()
    tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
    rows = run_model(args.model, tasks)

    path = VLM_OUTPUT_DIR / "axis6_layers.csv"
    existing: list[dict[str, object]] = []
    if path.exists():
        existing = [r for r in csv.DictReader(open(path, encoding="utf-8"))
                    if not (r["model"] == args.model and r["task"] in tasks)]
    merged = existing + rows
    write_csv(path, merged, fieldnames=["model", "task", "layer", "position", "probe_mae", "chance_mae", "n"])
    save_figures(merged)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
