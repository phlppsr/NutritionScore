"""Monocular depth (for M4): Depth Anything V2 (metric, indoor, small) once over all dishes.

Output: data/depth_da2/<dish_id>.npy, float16, [480, 640], depth in METERS
(same size and orientation as rgb.png and depth_raw.png, so crop.py cuts it like image and masks).
Dishes that already have a file are skipped, so the script can be stopped and started again.

Usage (from the repo root):
    python -m src.data.depth --limit 5      (test: first 5 dishes)
    python -m src.data.depth
"""

import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

from src.data.nutrition5k import load_split_ids

ROOT = Path(__file__).resolve().parents[2]   # data -> src -> repo root
MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
IMAGE_H, IMAGE_W = 480, 640


def load_model(device):
    """Downloads and returns (processor, model) in eval mode."""
    processor = AutoImageProcessor.from_pretrained(MODEL_NAME)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_NAME).to(device).eval()
    return processor, model


def estimate_depth(model, processor, pil_image, device):
    """PIL image (640 x 480) -> depth in meters, numpy float32 [480, 640]."""
    inputs = processor(images=pil_image, return_tensors="pt").to(device)
    with torch.no_grad():
        depth = model(**inputs).predicted_depth            # [1, h, w], smaller than the image
    depth = depth.unsqueeze(1)                             # [1, 1, h, w] (interpolate wants B, C, H, W)
    depth = F.interpolate(depth, size=(IMAGE_H, IMAGE_W), mode="bilinear", align_corners=False)
    return depth[0, 0].cpu().numpy().astype(np.float32)   # [480, 640]


def all_dish_ids(split_dir):
    """Dish ids of train, val and test (sorted, so --limit always takes the same dishes)."""
    ids = []
    for name in ["train", "val", "test"]:
        ids.extend(load_split_ids(split_dir, name))
    return sorted(set(ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="only the first n dishes (test)")
    args = parser.parse_args()

    data_root = ROOT / "data"
    out_dir = data_root / "depth_da2"
    out_dir.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor, model = load_model(device)

    dish_ids = all_dish_ids(ROOT / "splits")
    if args.limit is not None:
        dish_ids = dish_ids[:args.limit]
    print(f"device: {device} | dishes: {len(dish_ids)}")

    start = time.time()
    n_done = 0
    for i, dish_id in enumerate(dish_ids):
        out_path = out_dir / f"{dish_id}.npy"
        if out_path.exists():
            continue # already computed (restart after a stop)

        image_path = data_root / "nutrition5k" / "imagery" / "realsense_overhead" / dish_id / "rgb.png"
        pil_image = Image.open(image_path).convert("RGB")
        depth = estimate_depth(model, processor, pil_image, device)
        np.save(out_path, depth.astype(np.float16))
        n_done += 1

        if n_done % 50 == 0 or args.limit is not None:
            seconds = time.time() - start
            print(f"{i + 1}/{len(dish_ids)} | {seconds / n_done:.2f} s per image | "
                  f"median depth {np.median(depth):.3f} m")

    seconds = time.time() - start
    print(f"done: {n_done} new files in {seconds:.0f} s | saved to {out_dir}")


if __name__ == "__main__":
    main()
