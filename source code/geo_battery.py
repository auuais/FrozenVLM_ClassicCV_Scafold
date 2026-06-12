from __future__ import annotations

import numpy as np

import cv2

from common import (
    DATA_DIR,
    DATASET_SEED,
    IMAGE_SIZE,
    add_measurement_footer,
    build_background,
    ensure_task_output_dirs,
    load_color_image,
    read_csv_rows,
    save_image,
    write_csv,
)
from harness import PromptVariant, write_manifest

# Phase A of V3 (see docs/V3_PLAN.md): four additional continuous geometric primitives sharing the
# angle/counting channel design. One module on purpose — each primitive needs only a generator, a
# classical measurement from the image, and a structure-only render, so a full per-task file like
# angle_task.py would be 90% duplication.

UNIT_PX = 50.0          # reference square side = 1 unit
REF_TOPLEFT = (14, 14)  # reference square position (length/area tasks)
BATTERY_TASKS = ("length", "orientation", "area", "intersections")
SAMPLES_PER_TASK = 48
MARGIN = 90

TASK_SPECS: dict[str, dict[str, object]] = {
    "length": {"tolerance": 1.0, "unit": "units"},
    "orientation": {"tolerance": 5.0, "unit": "degrees"},
    "area": {"tolerance": 4.0, "unit": "units"},
    "intersections": {"tolerance": 0.0, "unit": "count"},
}


def draw_reference_square(image: np.ndarray) -> None:
    x, y = REF_TOPLEFT
    side = int(UNIT_PX)
    cv2.rectangle(image, (x, y), (x + side, y + side), (110, 110, 110), 3, cv2.LINE_AA)


def add_clutter(image: np.ndarray, rng: np.random.Generator, count: int) -> None:
    height, width = image.shape[:2]
    for _ in range(count):
        cx = int(rng.integers(MARGIN, width - MARGIN))
        cy = int(rng.integers(MARGIN, height - MARGIN))
        size = int(rng.integers(18, 46))
        shade = int(rng.integers(160, 190))
        if rng.random() < 0.5:
            cv2.circle(image, (cx, cy), size, (shade, shade, shade), 2, cv2.LINE_AA)
        else:
            cv2.rectangle(image, (cx - size, cy - size), (cx + size, cy + size), (shade, shade, shade), 2, cv2.LINE_AA)


def clutter_level(count: int) -> str:
    return "low" if count <= 2 else ("medium" if count <= 4 else "high")


def dark_structure_mask(image: np.ndarray, exclude_reference: bool) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 0, 95)
    if exclude_reference:
        x, y = REF_TOPLEFT
        pad = int(UNIT_PX) + 12
        mask[max(0, y - 6) : y + pad, max(0, x - 6) : x + pad] = 0
    return mask


def largest_component_points(mask: np.ndarray) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise RuntimeError("No dark structure found in image.")
    best = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.where(labels == best)
    return np.stack([xs, ys], axis=1).astype(np.float32)


# ---------------------------------------------------------------- length

def generate_length(rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
    image = build_background(IMAGE_SIZE, rng)
    clutter = int(rng.integers(2, 6))
    add_clutter(image, rng, clutter)
    draw_reference_square(image)
    height, width = image.shape[:2]
    length_px = float(rng.uniform(3.0, 11.0)) * UNIT_PX
    angle = float(rng.uniform(0.0, np.pi))
    direction = np.array([np.cos(angle), -np.sin(angle)])
    for _ in range(200):
        center = np.array([rng.uniform(MARGIN + 60, width - MARGIN - 60), rng.uniform(MARGIN + 60, height - MARGIN - 60)])
        p1 = center - direction * length_px / 2.0
        p2 = center + direction * length_px / 2.0
        if all(MARGIN < v < width - MARGIN for v in (p1[0], p2[0])) and all(MARGIN < v < height - MARGIN for v in (p1[1], p2[1])):
            break
    cv2.line(image, tuple(np.int32(p1)), tuple(np.int32(p2)), (35, 35, 35), 7, cv2.LINE_AA)
    return image, length_px / UNIT_PX, clutter


def measure_length(image: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    points = largest_component_points(dark_structure_mask(image, exclude_reference=True))
    rect = cv2.minAreaRect(points.reshape(-1, 1, 2))
    length_px = max(rect[1])
    box = cv2.boxPoints(rect)
    edge_a = np.linalg.norm(box[0] - box[1])
    pair = (box[0], box[1]) if edge_a < np.linalg.norm(box[1] - box[2]) else (box[1], box[2])
    mid1 = (pair[0] + pair[1]) / 2.0
    mid2 = box.mean(axis=0) * 2.0 - mid1
    return float(length_px / UNIT_PX), {"endpoints": np.array([mid1, mid2])}


def render_length_struct(image: np.ndarray, aux: dict[str, np.ndarray]) -> np.ndarray:
    overlay = image.copy()
    p1, p2 = aux["endpoints"]
    cv2.line(overlay, tuple(np.int32(p1)), tuple(np.int32(p2)), (60, 200, 60), 6, cv2.LINE_AA)
    for p in (p1, p2):
        cv2.circle(overlay, tuple(np.int32(p)), 10, (30, 30, 30), -1, cv2.LINE_AA)
    return overlay


# ---------------------------------------------------------------- orientation

def generate_orientation(rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
    image = build_background(IMAGE_SIZE, rng)
    clutter = int(rng.integers(2, 6))
    add_clutter(image, rng, clutter)
    height, width = image.shape[:2]
    theta = float(rng.uniform(5.0, 175.0))
    direction = np.array([np.cos(np.deg2rad(theta)), -np.sin(np.deg2rad(theta))])
    center = np.array([width / 2.0 + rng.uniform(-90, 90), height / 2.0 + rng.uniform(-90, 90)])
    p1, p2 = center - direction * 200.0, center + direction * 200.0
    cv2.line(image, tuple(np.int32(p1)), tuple(np.int32(p2)), (35, 35, 35), 7, cv2.LINE_AA)
    return image, theta, clutter


def measure_orientation(image: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    points = largest_component_points(dark_structure_mask(image, exclude_reference=False))
    vx, vy, cx, cy = cv2.fitLine(points.reshape(-1, 1, 2), cv2.DIST_L2, 0, 0.01, 0.01).flatten()
    theta = float(np.degrees(np.arctan2(-vy, vx)) % 180.0)
    return theta, {"center": np.array([cx, cy]), "direction": np.array([vx, vy])}


def render_orientation_struct(image: np.ndarray, aux: dict[str, np.ndarray]) -> np.ndarray:
    overlay = image.copy()
    center, direction = aux["center"], aux["direction"]
    p1, p2 = center - direction * 210.0, center + direction * 210.0
    cv2.line(overlay, tuple(np.int32(p1)), tuple(np.int32(p2)), (60, 200, 60), 5, cv2.LINE_AA)
    for offset in range(-220, 221, 28):  # dashed horizontal baseline through the line centre
        cv2.line(overlay, (int(center[0] + offset), int(center[1])), (int(center[0] + offset + 14), int(center[1])), (130, 130, 130), 3, cv2.LINE_AA)
    return overlay


# ---------------------------------------------------------------- area

def generate_area(rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
    image = build_background(IMAGE_SIZE, rng)
    clutter = int(rng.integers(2, 6))
    add_clutter(image, rng, clutter)
    draw_reference_square(image)
    height, width = image.shape[:2]
    w_units, h_units = int(rng.integers(2, 9)), int(rng.integers(2, 9))
    w_px, h_px = int(w_units * UNIT_PX), int(h_units * UNIT_PX)
    x = int(rng.integers(MARGIN, width - MARGIN - w_px))
    y = int(rng.integers(MARGIN + 40, height - MARGIN - h_px))
    cv2.rectangle(image, (x, y), (x + w_px, y + h_px), (185, 150, 60), -1, cv2.LINE_AA)
    return image, float(w_units * h_units), clutter


def measure_area(image: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv[:, :, 1], 70, 255)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise RuntimeError("No saturated rectangle found.")
    contour = max(contours, key=cv2.contourArea)
    return float(cv2.contourArea(contour) / (UNIT_PX * UNIT_PX)), {"contour": contour}


def render_area_struct(image: np.ndarray, aux: dict[str, np.ndarray]) -> np.ndarray:
    overlay = image.copy()
    cv2.drawContours(overlay, [aux["contour"]], -1, (60, 200, 60), 5, cv2.LINE_AA)
    x, y = REF_TOPLEFT
    cv2.rectangle(overlay, (x - 6, y - 6), (x + int(UNIT_PX) + 6, y + int(UNIT_PX) + 6), (60, 200, 60), 3, cv2.LINE_AA)
    return overlay


# ---------------------------------------------------------------- intersections

def generate_intersections(rng: np.random.Generator) -> tuple[np.ndarray, float, int]:
    image = build_background(IMAGE_SIZE, rng)
    clutter = int(rng.integers(2, 6))
    add_clutter(image, rng, clutter)
    height, width = image.shape[:2]
    crossings = int(rng.integers(0, 5))
    x0, x1 = MARGIN + 20, width - MARGIN - 20
    y_line = float(rng.uniform(height * 0.35, height * 0.65))
    slope = float(rng.uniform(-0.25, 0.25))
    ts = np.linspace(0.0, 1.0, 160)
    base = np.stack([x0 + ts * (x1 - x0), y_line + slope * ts * (x1 - x0)], axis=1)
    # polynomial offset with exactly `crossings` roots in (0,1): the curve crosses the line k times
    # and nowhere else; roots kept apart and local extrema kept large so crossings stay distinct.
    while True:
        roots = np.sort(rng.uniform(0.12, 0.88, size=crossings))
        if crossings < 2 or float(np.min(np.diff(roots))) > 0.14:
            break
    poly = np.ones_like(ts)
    for root in roots:
        poly = poly * (ts - root)
    sign = 1.0 if rng.random() < 0.5 else -1.0
    amplitude = float(rng.uniform(60.0, 95.0))
    offset = sign * amplitude * poly / (np.max(np.abs(poly)) + 1e-9)
    curve = base + np.stack([np.zeros_like(offset), offset], axis=1)
    cv2.polylines(image, [np.int32(base.reshape(-1, 1, 2))], False, (200, 60, 40), 5, cv2.LINE_AA)
    cv2.polylines(image, [np.int32(curve.reshape(-1, 1, 2))], False, (40, 40, 210), 5, cv2.LINE_AA)
    return image, float(crossings), clutter


def measure_intersections(image: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
    blue = cv2.inRange(image, (140, 0, 0), (255, 110, 110))
    red = cv2.inRange(image, (0, 0, 150), (110, 110, 255))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    overlap = cv2.bitwise_and(cv2.dilate(blue, kernel), cv2.dilate(red, kernel))
    # the curve drawn second overwrites the line's pixels at the crossing, splitting each crossing's
    # overlap into two lobes (one per side) — close the gap so one crossing = one component
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    overlap = cv2.morphologyEx(overlap, cv2.MORPH_CLOSE, close_kernel)
    count, _labels, stats, centroids = cv2.connectedComponentsWithStats(overlap)
    centers = [centroids[i] for i in range(1, count) if stats[i, cv2.CC_STAT_AREA] >= 25]
    return float(len(centers)), {"centers": np.array(centers).reshape(-1, 2)}


def render_intersections_struct(image: np.ndarray, aux: dict[str, np.ndarray]) -> np.ndarray:
    overlay = image.copy()
    for cx, cy in aux["centers"]:
        cv2.circle(overlay, (int(cx), int(cy)), 13, (210, 100, 210), 3, cv2.LINE_AA)
    return overlay


# ---------------------------------------------------------------- prompts / text channel

def battery_prompt(task: str, condition: str, measurement_text: str | None = None) -> str:
    bases = {
        "length": "A small reference square drawn in the top-left corner has a side length of exactly 1 unit. How many units long is the dark line segment? Answer with a single number.",
        "orientation": "What is the orientation of the main straight dark line, in degrees measured counterclockwise from horizontal (0 to 180)? Answer with a single number.",
        "area": "A small reference square drawn in the top-left corner has a side length of exactly 1 unit. What is the area of the colored rectangle in square units? Answer with a single number.",
        "intersections": "How many times do the blue line and the red curve cross each other? Answer with a single integer.",
    }
    struct_hint = {
        "length": " The segment is highlighted in green with dots at its endpoints.",
        "orientation": " The line is highlighted in green; the dashed gray line is a horizontal reference.",
        "area": " The rectangle outline and the reference square are highlighted in green.",
        "intersections": " Each crossing point is circled in magenta.",
    }
    prompt = bases[task]
    if condition == "pixels_struct":
        return prompt + struct_hint[task]
    if condition in {"text", "both"} and measurement_text:
        return f"{prompt} {measurement_text}"
    return prompt


def measurement_sentence(task: str, value: float) -> str:
    if task == "length":
        return f"A classical CV tool measured the segment length as {value:.1f} units."
    if task == "orientation":
        return f"A classical CV tool measured the line orientation as {value:.1f} degrees."
    if task == "area":
        return f"A classical CV tool measured the rectangle area as {value:.1f} square units."
    return f"A classical CV tool counted {int(round(value))} crossing points."


GENERATORS = {
    "length": (generate_length, measure_length, render_length_struct),
    "orientation": (generate_orientation, measure_orientation, render_orientation_struct),
    "area": (generate_area, measure_area, render_area_struct),
    "intersections": (generate_intersections, measure_intersections, render_intersections_struct),
}


def build_battery_task(task: str) -> None:
    generate, measure, render_struct = GENERATORS[task]
    spec = TASK_SPECS[task]
    data_dir = DATA_DIR / f"synthetic_{task}"
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = ensure_task_output_dirs(task)
    rng = np.random.default_rng(DATASET_SEED + sum(map(ord, task)))

    meta_rows: list[dict[str, object]] = []
    variants: list[PromptVariant] = []
    measurement_errors: list[float] = []

    for index in range(1, SAMPLES_PER_TASK + 1):
        sample_id = f"{task}_{index:03d}"
        image, true_value, clutter = generate(rng)
        image_path = save_image(data_dir / f"{sample_id}.png", image)
        loaded = load_color_image(image_path)
        measured_value, aux = measure(loaded)
        measurement_errors.append(abs(measured_value - true_value))

        struct_image = render_struct(loaded, aux)
        text_sentence = measurement_sentence(task, measured_value)
        raw_path = save_image(paths["variants_dir"] / "raw" / f"{sample_id}.png", loaded)
        struct_path = save_image(paths["variants_dir"] / "pixels_struct" / f"{sample_id}.png", struct_image)
        both_path = save_image(paths["variants_dir"] / "both" / f"{sample_id}.png", add_measurement_footer(struct_image, text_sentence))

        difficulty = clutter_level(clutter)
        common_args = dict(task=task, sample_id=sample_id, split="synthetic", source_dataset=f"synthetic_{task}",
                           difficulty=difficulty, notes=f"clutter={clutter}")
        expected = f"{true_value:.1f}"
        for condition, image_file, prompt in [
            ("raw", raw_path, battery_prompt(task, "raw")),
            ("pixels_struct", struct_path, battery_prompt(task, "pixels_struct")),
            ("text", raw_path, battery_prompt(task, "text", text_sentence)),
            ("both", both_path, battery_prompt(task, "both", text_sentence)),
        ]:
            variants.append(PromptVariant(condition=condition, base_condition=condition, image_path=str(image_file),
                                          prompt=prompt, expected_answer=expected, expected_value=float(true_value),
                                          tolerance=float(spec["tolerance"]), measurement_text=text_sentence,
                                          measurement_value=float(measured_value), perturbation=0.0,
                                          unit=str(spec["unit"]), **common_args))
        meta_rows.append({"sample_id": sample_id, "filename": f"{sample_id}.png", "true_value": f"{true_value:.3f}",
                          "measured_value": f"{measured_value:.3f}", "difficulty": difficulty, "notes": f"clutter={clutter}"})

    write_csv(data_dir / "metadata.csv", meta_rows, fieldnames=["sample_id", "filename", "true_value", "measured_value", "difficulty", "notes"])
    write_manifest(paths["manifest_path"], variants)
    mae = float(np.mean(measurement_errors))
    print(f"[{task}] n={SAMPLES_PER_TASK}  classical-measurement MAE={mae:.3f} {spec['unit']}  manifest={paths['manifest_path']}")


def main() -> None:
    for task in BATTERY_TASKS:
        build_battery_task(task)


if __name__ == "__main__":
    main()
