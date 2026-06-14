from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from common import ROOT_DIR


def _portable_image_path(path_text: str) -> str:
    """Store manifest image paths relative to the repo root so manifests work on any machine
    (Windows local <-> Linux pod) without regeneration."""
    try:
        return str(Path(path_text).resolve().relative_to(ROOT_DIR)).replace("\\", "/")
    except Exception:
        return str(path_text)


@dataclass
class PromptVariant:
    task: str
    sample_id: str
    split: str
    source_dataset: str
    difficulty: str
    notes: str
    condition: str
    base_condition: str
    image_path: str
    prompt: str
    expected_answer: str
    expected_value: float
    tolerance: float
    measurement_text: str
    measurement_value: float | None
    perturbation: float
    unit: str


@dataclass
class MetricSummary:
    sample_count: int
    exact_accuracy: float
    mae: float
    rmse: float
    bias: float
    tolerance_accuracy: float
    mae_ci_low: float
    mae_ci_high: float
    # constant-offset miscalibration can hide a working readout (LoRA-8B lesson: MAE 22.3 with
    # bias -22.3 -> corrected MAE 10.6, corr 0.92), so report these alongside tolerance accuracy
    pearson_r: float = 0.0
    mae_bias_corrected: float = 0.0


@dataclass
class TaskBenchmarkResult:
    task: str
    baseline_name: str
    scaffold_name: str
    baseline_summary: MetricSummary
    scaffold_summary: MetricSummary
    metrics_path: Path
    manifest_path: Path
    results_path: Path
    summary_plot_path: Path
    manifest_variants: list[PromptVariant]


def write_manifest(path: Path, variants: list[PromptVariant]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for variant in variants:
            payload = asdict(variant)
            payload["image_path"] = _portable_image_path(str(payload["image_path"]))
            handle.write(json.dumps(payload, ensure_ascii=True) + "\n")


def load_manifest(path: Path) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                row = json.loads(line)
                image_path = Path(str(row["image_path"]))
                if not image_path.is_absolute():
                    row["image_path"] = str(ROOT_DIR / image_path)
                rows.append(row)
    return rows


def combine_manifests(path: Path, variants: list[PromptVariant]) -> None:
    ordered = sorted(
        variants,
        key=lambda variant: (
            variant.task,
            variant.split,
            variant.sample_id,
            variant.base_condition,
            float(variant.perturbation),
        ),
    )
    write_manifest(path, ordered)


def _bootstrap_mae(errors: np.ndarray, bootstrap_samples: int = 2000, seed: int = 20260610) -> tuple[float, float]:
    if errors.size == 0:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(bootstrap_samples):
        sample = rng.choice(errors, size=errors.size, replace=True)
        draws.append(float(np.mean(np.abs(sample))))
    return float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarize_numeric_predictions(
    pred_truth_pairs: list[tuple[float, float]],
    exact_tolerance: float = 0.0,
    bootstrap_samples: int = 2000,
    seed: int = 20260610,
) -> MetricSummary:
    if not pred_truth_pairs:
        return MetricSummary(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    predictions = np.array([pair[0] for pair in pred_truth_pairs], dtype=np.float32)
    truth = np.array([pair[1] for pair in pred_truth_pairs], dtype=np.float32)
    errors = predictions - truth
    mae_ci_low, mae_ci_high = _bootstrap_mae(errors, bootstrap_samples=bootstrap_samples, seed=seed)
    abs_errors = np.abs(errors)
    bias = float(np.mean(errors))
    pred_std, truth_std = float(np.std(predictions)), float(np.std(truth))
    pearson_r = 0.0
    if pred_std > 1e-9 and truth_std > 1e-9:
        pearson_r = float(np.mean((predictions - predictions.mean()) * (truth - truth.mean())) / (pred_std * truth_std))
    return MetricSummary(
        sample_count=len(pred_truth_pairs),
        exact_accuracy=float(np.mean(abs_errors <= 1e-6)),
        mae=float(np.mean(abs_errors)),
        rmse=float(np.sqrt(np.mean(errors**2))),
        bias=bias,
        tolerance_accuracy=float(np.mean(abs_errors <= exact_tolerance)),
        mae_ci_low=mae_ci_low,
        mae_ci_high=mae_ci_high,
        pearson_r=pearson_r,
        mae_bias_corrected=float(np.mean(np.abs(errors - bias))),
    )
