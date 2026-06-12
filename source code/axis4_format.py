from __future__ import annotations

import argparse
import csv
import random
import re
from pathlib import Path

import cv2
import numpy as np

from common import OUTPUT_DIR, VLM_OUTPUT_DIR, load_color_image, read_angle_metadata, save_image, write_csv
from vlm_adapters import build_adapter

# Axis 4 — answer format / relative-vs-absolute.
# Reuses the existing angle `raw` and `pixels_struct` variant images. Tests whether the models can do
# COARSE (acute/right/obtuse) and RELATIVE (which of two angles is larger) judgements even though they
# fail at ABSOLUTE numeric estimation. If pixels_struct helps here, the "read-not-measure" thesis is
# nuanced: VLMs can perceive coarse/relative geometry, just not quantify it.

VARIANTS = OUTPUT_DIR / "angle" / "variants"
COARSE_PROMPT = "Classify the angle between the two main rays as exactly one of: acute, right, or obtuse. Answer with one word."
COMPARE_PROMPT = "Two angles are shown, labelled A (left) and B (right). Which angle is larger? Answer with a single letter, A or B."


def coarse_bin(angle: float, margin: float = 2.5) -> str:
    if abs(angle - 90.0) <= margin:
        return "right"
    return "acute" if angle < 90.0 else "obtuse"


def parse_coarse(reply: str) -> str | None:
    r = reply.lower()
    if "obtuse" in r:
        return "obtuse"
    if "acute" in r:
        return "acute"
    if "right" in r:
        return "right"
    return None


def parse_ab(reply: str) -> str | None:
    match = re.search(r"\b([ABab])\b", reply)
    return match.group(1).upper() if match else None


def make_compare_image(image_a: np.ndarray, image_b: np.ndarray) -> np.ndarray:
    height = min(image_a.shape[0], image_b.shape[0])
    left = cv2.resize(image_a, (image_a.shape[1], height))
    right = cv2.resize(image_b, (image_b.shape[1], height))
    gap = np.full((height, 24, 3), 255, dtype=np.uint8)
    composite = cv2.hconcat([left, gap, right])
    cv2.putText(composite, "A", (24, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(composite, "B", (left.shape[1] + 44, 44), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 3, cv2.LINE_AA)
    return composite


def run(model_name: str) -> list[dict[str, object]]:
    adapter = build_adapter(model_name)
    samples = read_angle_metadata()
    rows: list[dict[str, object]] = []

    # COARSE (absolute, 3-way) on raw vs pixels_struct
    for condition in ["raw", "pixels_struct"]:
        correct = total = 0
        for sample in samples:
            image_path = VARIANTS / condition / f"{sample.sample_id}.png"
            if not image_path.exists():
                continue
            pred = parse_coarse(adapter.answer(image_path, COARSE_PROMPT))
            true = coarse_bin(sample.true_angle_deg)
            total += 1
            correct += int(pred == true)
            rows.append({"model": model_name, "format": "coarse", "condition": condition,
                         "sample": sample.sample_id, "true": true, "pred": pred or "", "correct": int(pred == true)})
        print(f"[coarse]  {model_name:14} {condition:14} {correct}/{total} = {correct / max(total,1) * 100:.1f}%")

    # COMPARE (relative, binary). Pair sample i with i+half, but RANDOMIZE which side the larger angle
    # is on (seeded, same assignment for both conditions) so the correct answer is ~50/50 A/B and a
    # side-biased model scores ~chance instead of 0%/100%.
    half = len(samples) // 2
    pairs = [(samples[i], samples[i + half]) for i in range(half)]
    rng = random.Random(20260611)
    a_on_left = [rng.random() < 0.5 for _ in pairs]
    compare_dir = VARIANTS / "_compare"
    for condition in ["raw", "pixels_struct"]:
        correct = total = 0
        for (a, b), put_a_left in zip(pairs, a_on_left):
            if abs(a.true_angle_deg - b.true_angle_deg) < 10.0:
                continue
            left, right = (a, b) if put_a_left else (b, a)
            il = VARIANTS / condition / f"{left.sample_id}.png"
            ir = VARIANTS / condition / f"{right.sample_id}.png"
            if not (il.exists() and ir.exists()):
                continue
            composite = make_compare_image(load_color_image(il), load_color_image(ir))
            composite_path = save_image(compare_dir / condition / f"{left.sample_id}_{right.sample_id}.png", composite)
            pred = parse_ab(adapter.answer(composite_path, COMPARE_PROMPT))
            true = "A" if left.true_angle_deg > right.true_angle_deg else "B"
            total += 1
            correct += int(pred == true)
            rows.append({"model": model_name, "format": "compare", "condition": condition,
                         "sample": f"{left.sample_id}v{right.sample_id}", "true": true, "pred": pred or "", "correct": int(pred == true)})
        print(f"[compare] {model_name:14} {condition:14} {correct}/{total} = {correct / max(total,1) * 100:.1f}%  (true A/B balanced)")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Axis 4: coarse + comparative angle judgements.")
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    rows = run(args.model)
    path = VLM_OUTPUT_DIR / "axis4_results.csv"
    existing = []
    if path.exists():
        existing = [r for r in csv.DictReader(open(path, encoding="utf-8")) if r["model"] != args.model]
    write_csv(path, existing + rows, fieldnames=["model", "format", "condition", "sample", "true", "pred", "correct"])
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
