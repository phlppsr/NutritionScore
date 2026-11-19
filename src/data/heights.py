"""Height features per ingredient mask (for M4 / M4-GT), computed ONCE for all dishes.

For every dish: depth map -> table plane (RANSAC) -> relative height h_rel -> h_mean, h_p90 per mask.
Two depth sources:
    da2  Depth Anything V2 (data/depth_da2/<dish_id>.npy, meters, float16)    -> M4
    rs   RealSense         (depth_raw.png, 1/10000 m, 0 = no measurement)   -> M4-GT (upper bound)

Output: features/heights_<source>.csv, one row per mask:
    dish_id, label_value, h_mean, h_p90, inlier_share
The folder features/ is NOT inside data/, so the csv goes into the code zip and reaches Kaggle.

run from the repo root:
    python -m src.data.heights --source da2 --limit 5      (test)
    python -m src.data.heights --source da2
    python -m src.data.heights --source rs
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.geometry import fit_table_plane, relative_height, height_features
from src.data.masks import load_ingredient_table, get_dish_ingredients, load_mask, split_mask
from src.data.nutrition5k import load_split_ids

ROOT = Path(__file__).resolve().parents[2]   # data -> src -> repo root
SOURCES = ["da2", "rs"]


def load_depth(data_root, dish_id, source):
    """-> depth [480, 640] float32 in METERS (0 = no measurement)."""
    if source == "da2":
        return np.load(data_root / "depth_da2" / f"{dish_id}.npy").astype(np.float32)
    if source == "rs":
        path = data_root / "nutrition5k" / "imagery" / "realsense_overhead" / dish_id / "depth_raw.png"
        return np.array(Image.open(path)).astype(np.float32) / 10000 # 1/10000 m -> m
    raise ValueError(f"unknown depth source: {source}")


def dish_rows(data_root, dish_id, ingredients, source):
    """All masks of ONE dish -> list of dicts (one dict = one later csv row).
    ingredients = get_dish_ingredients(...) of this dish (sorted by label_value)."""
    label_mask = load_mask(data_root, dish_id) # [480, 640], 0 = background
    background = label_mask == 0
    label_values = ingredients["label_value"].tolist()
    single_masks = split_mask(label_mask, label_values) # [K, 480, 640], not cropped

    depth = load_depth(data_root, dish_id, source)
    plane, share = fit_table_plane(depth, background)
    h_rel = relative_height(depth, plane)
    features = height_features(h_rel, single_masks) # [K, 2]

    rows = []
    for label_value, (h_mean, h_p90) in zip(label_values, features):
        rows.append({"dish_id": dish_id, "label_value": int(label_value),
                     "h_mean": float(h_mean), "h_p90": float(h_p90), "inlier_share": float(share)})
    return rows


def all_dish_ids(split_dir):
    """Dish ids of train, val and test, sorted."""
    ids = []
    for name in ["train", "val", "test"]:
        ids.extend(load_split_ids(split_dir, name))
    return sorted(set(ids))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, choices=SOURCES)
    parser.add_argument("--limit", type=int, default=None, help="only the first n dishes (test)")
    args = parser.parse_args()

    data_root = ROOT / "data"
    out_dir = ROOT / "features"
    out_dir.mkdir(exist_ok=True)
    out_path = out_dir / f"heights_{args.source}.csv"
    if args.limit is not None:
        out_path = out_dir / f"heights_{args.source}_test.csv" 

    ingredient_table = load_ingredient_table(data_root)
    dish_ids = all_dish_ids(ROOT / "splits")
    if args.limit is not None:
        dish_ids = dish_ids[:args.limit]

    rows = []
    start = time.time()
    for i, dish_id in enumerate(dish_ids):
        ingredients = get_dish_ingredients(ingredient_table, dish_id)
        rows.extend(dish_rows(data_root, dish_id, ingredients, args.source)) # extend: add the dicts one by one
        if (i + 1) % 100 == 0:
            print(f"{i + 1}/{len(dish_ids)} dishes | {time.time() - start:.0f} s")

    df = pd.DataFrame(rows)
    df.to_csv(out_path, index=False)

    print(f"source {args.source}: {len(df)} masks of {len(dish_ids)} dishes in {time.time() - start:.0f} s -> {out_path}")
    print(f"  masks with h_mean == 0: {(df['h_mean'] == 0).mean():.3f}")
    print(f"  median h_mean {df['h_mean'].median():.4f} | median h_p90 {df['h_p90'].median():.4f} | "
          f"median inlier share {df['inlier_share'].median():.2f}")


if __name__ == "__main__":
    main()
