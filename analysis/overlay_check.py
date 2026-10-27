"""Overlay check: draws the ingredient masks on top of the RGB image,
so we can SEE that image and masks fit together.

Usage (from the repo root):
    python analysis/overlay_check.py
    python analysis/overlay_check.py --dish-ids dish_1556575327 dish_1558725621
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
from src.data.masks import load_ingredient_table, get_dish_ingredients, load_mask, split_mask
from src.data.nutrition5k import load_split_ids

COLORS = [(255, 0, 0), (0, 160, 255), (255, 200, 0), (0, 200, 80), (200, 0, 255), (255, 120, 0)]


def load_rgb(data_root, dish_id):
    """Returns the rgb image of a dish as uint8 array [H, W, 3]."""
    # build the path (same as in dataset.py), open, convert to RGB, np.array

    data_root = Path(data_root)
    file_path = data_root / "nutrition5k" / "imagery" / "realsense_overhead" / dish_id / "rgb.png"

    img = Image.open(file_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    return arr


def make_overlay(rgb, single_masks, alpha=0.5):
    """rgb [H, W, 3] uint8, single_masks [K, H, W] bool -> overlay image [H, W, 3] uint8."""
    # 1. copy of rgb as float
    # 2. for every mask k: color = COLORS[k % len(COLORS)], blend the pixels where the mask is True
    # 3. back to uint8 and return

    float_arr = np.array(rgb, dtype=np.float32, copy=True)

    for i, mask in enumerate(single_masks):
        color = COLORS[i % len(COLORS)]
        float_arr[mask] = (1-alpha) * float_arr[mask] + alpha * np.array(color)

    arr = np.array(float_arr, dtype=np.uint8)
    return arr


def save_comparison(rgb, overlay, lines, out_path):
    """Original and overlay side by side, with a text header on top.

    rgb, overlay: uint8 arrays [H, W, 3]
    lines: list of (text, color) tuples, one header line each
    """
    h, w = rgb.shape[:2]                      
    line_height = 14
    header_h = line_height * len(lines) + 6

    canvas = Image.new("RGB", (2 * w, h + header_h), (0, 0, 0))
    canvas.paste(Image.fromarray(rgb), (0, header_h))
    canvas.paste(Image.fromarray(overlay), (w, header_h))

    draw = ImageDraw.Draw(canvas)
    y = 3
    for text, color in lines:
        draw.text((4, y), text, fill=color)
        y += line_height

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main():
    parser = argparse.ArgumentParser(description="Overlay Check Parser")
    parser.add_argument("--data-root", default=str(repo_root / "data"))
    parser.add_argument("--out-dir", default=str(repo_root / "outputs" / "overlay"))
    parser.add_argument("--dish-ids", nargs="+", default=None)
    args = parser.parse_args()

    data_root = Path(args.data_root)
    out_dir = Path(args.out_dir)

    if args.dish_ids is None:
        train_ids = load_split_ids(repo_root / "splits", "train")
        dish_ids = train_ids[::130][:6]
    else:
        dish_ids = args.dish_ids

    table = load_ingredient_table(data_root)

    for dish_id in dish_ids:
        rgb = load_rgb(data_root, dish_id)
        rows = get_dish_ingredients(table, dish_id)
        mask = load_mask(data_root, dish_id)
        single_masks = split_mask(mask, rows["label_value"].tolist())
        overlay = make_overlay(rgb, single_masks)

        lines = [(dish_id, (255, 255, 255))]
        names = rows["annotation_name"].tolist()
        for i, name in enumerate(names):
            pixels = int(single_masks[i].sum())
            lines.append((f"{i + 1}: {name} ({pixels} px)", COLORS[i % len(COLORS)]))

        out_path = out_dir / f"{dish_id}.png"
        save_comparison(rgb, overlay, lines, out_path)

    print(f"Saved {len(dish_ids)} images to {out_dir}")


if __name__ == "__main__":
    main()
