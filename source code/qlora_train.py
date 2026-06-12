from __future__ import annotations

import argparse

import numpy as np

import cv2

from common import IMAGE_SIZE, MODELS_DIR, build_background, save_image
from angle_task import FittedRay, draw_angle_overlay

# Phase C of V3 (docs/V3_PLAN.md): QLoRA on ANGLE-struct only, LLM-layer adapters only.
# Question: does teaching the model to EXPRESS one drawn quantity (angle) unlock the others
# (length/orientation/area/counting/intersections)? Train images are synthesized directly from
# known geometry (never from the eval pool) but rendered with the same struct overlay style.
# Eval afterwards via run_vlm_eval.py --model lora:<adapter_dir> (see vlm_adapters.build_adapter).

TRAIN_DIR = MODELS_DIR / "qlora_angle" / "train_images"


def adapter_dir_for(base_alias: str):
    if base_alias == "qwen2.5-vl-3b":  # original v3 run location, kept for cache continuity
        return MODELS_DIR / "qlora_angle" / "adapter"
    return MODELS_DIR / f"qlora_angle_{base_alias}" / "adapter"
TRAIN_PROMPT = (
    "Two rays meet at the marked vertex and are highlighted in the image. "
    "Estimate the angle in degrees between those two highlighted rays. Answer with a single number."
)


def make_ray(vertex: np.ndarray, angle_deg: float, length: float) -> FittedRay:
    radians = np.deg2rad(angle_deg)
    direction = np.array([np.cos(radians), np.sin(radians)], dtype=np.float32)
    return FittedRay(vertex=vertex.astype(np.float32), direction=direction, angle_deg=float(angle_deg % 360.0), length=float(length))


def synthesize_training_pair(rng: np.random.Generator) -> tuple[np.ndarray, float]:
    image = build_background(IMAGE_SIZE, rng)
    height, width = image.shape[:2]
    vertex = np.array([width / 2.0 + rng.uniform(-120, 120), height / 2.0 + rng.uniform(-120, 120)])
    base_angle = float(rng.uniform(0.0, 360.0))
    separation = float(rng.uniform(12.0, 168.0))
    side = 1.0 if rng.random() < 0.5 else -1.0
    ray_a = make_ray(vertex, base_angle, rng.uniform(160, 240))
    ray_b = make_ray(vertex, base_angle + side * separation, rng.uniform(160, 240))
    for ray in (ray_a, ray_b):  # underlying dark rays, like the synthetic angle scenes
        end = ray.vertex + ray.direction * ray.length
        cv2.line(image, tuple(np.int32(ray.vertex)), tuple(np.int32(end)), (35, 35, 35), 7, cv2.LINE_AA)
    # a couple of light distractors
    for _ in range(int(rng.integers(1, 4))):
        cx, cy = int(rng.integers(80, width - 80)), int(rng.integers(80, height - 80))
        shade = int(rng.integers(160, 190))
        cv2.circle(image, (cx, cy), int(rng.integers(15, 40)), (shade, shade, shade), 2, cv2.LINE_AA)
    struct = draw_angle_overlay(image, ray_a, ray_b, separation, show_label=False)
    return struct, separation


def build_dataset(n_samples: int, seed: int) -> list[tuple[str, str]]:
    rng = np.random.default_rng(seed)
    TRAIN_DIR.mkdir(parents=True, exist_ok=True)
    pairs: list[tuple[str, str]] = []
    for index in range(n_samples):
        struct, angle = synthesize_training_pair(rng)
        path = save_image(TRAIN_DIR / f"train_{index:04d}.png", struct)
        pairs.append((str(path), f"{angle:.1f}"))
    return pairs


def llm_lora_targets(model) -> list[str]:
    # LLM-only adapters: target attention/MLP projections inside the language stack, leaving the
    # vision tower frozen — if this suffices, the bottleneck is expression, not perception.
    suffixes = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
    names = [name for name, _ in model.named_modules()
             if ".layers." in name and "visual" not in name and name.endswith(suffixes)]
    if not names:
        raise RuntimeError("No LLM projection modules found for LoRA.")
    return names


def train(n_samples: int, epochs: int, seed: int, base_alias: str = "qwen2.5-vl-3b", lr: float = 1e-4) -> None:
    import torch
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from qwen_vl_utils import process_vision_info
    from transformers import AutoProcessor

    from vlm_adapters import MODEL_ALIASES, HFLocalAdapter

    alias = MODEL_ALIASES[base_alias]
    adapter = HFLocalAdapter(alias["model_id"], dtype=str(alias["dtype"]), quant=str(alias["quant"]))
    adapter._ensure_loaded()
    model, processor = adapter._model, adapter._processor
    if adapter.quant == "4bit":
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                             target_modules=llm_lora_targets(model), task_type="CAUSAL_LM")
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()

    pairs = build_dataset(n_samples, seed)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    accum, step_losses = 8, []
    device = next(model.parameters()).device
    model.train()
    global_step = 0
    for epoch in range(epochs):
        order = np.random.default_rng(seed + epoch).permutation(len(pairs))
        for batch_index, pair_index in enumerate(order):
            image_path, answer = pairs[int(pair_index)]
            messages = [
                {"role": "user", "content": [{"type": "image", "image": image_path}, {"type": "text", "text": TRAIN_PROMPT}]},
                {"role": "assistant", "content": [{"type": "text", "text": answer}]},
            ]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
            image_inputs, video_inputs = process_vision_info(messages)
            inputs = processor(text=[text], images=image_inputs, videos=video_inputs, padding=True, return_tensors="pt")
            inputs = {k: (v.to(device) if hasattr(v, "to") else v) for k, v in inputs.items()}
            # supervise only the answer: mask everything before the final assistant span
            labels = inputs["input_ids"].clone()
            answer_ids = processor.tokenizer(answer, add_special_tokens=False)["input_ids"]
            labels[:, :] = -100
            seq = inputs["input_ids"][0].tolist()
            for start in range(len(seq) - len(answer_ids), -1, -1):
                if seq[start : start + len(answer_ids)] == answer_ids:
                    labels[0, start : start + len(answer_ids)] = inputs["input_ids"][0, start : start + len(answer_ids)]
                    break
            loss = model(**inputs, labels=labels).loss / accum
            loss.backward()
            step_losses.append(float(loss.detach()) * accum)
            if (batch_index + 1) % accum == 0:
                optimizer.step()
                optimizer.zero_grad()
                global_step += 1
                if global_step % 10 == 0:
                    print(f"epoch {epoch} step {global_step}  loss {np.mean(step_losses[-accum*10:]):.4f}")
    out_dir = adapter_dir_for(base_alias)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out_dir))
    (out_dir / "base.txt").write_text(base_alias + "\n", encoding="utf-8")
    print(f"saved adapter to {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description="QLoRA angle-struct training (LLM-only adapters).")
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260611)
    parser.add_argument("--base", default="qwen2.5-vl-3b", help="MODEL_ALIASES key of the base model")
    parser.add_argument("--lr", type=float, default=1e-4, help="use 5e-5 for >=8B bases (calibration-offset lesson)")
    args = parser.parse_args()
    train(args.samples, args.epochs, args.seed, base_alias=args.base, lr=args.lr)


if __name__ == "__main__":
    main()
