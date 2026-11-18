"""Geometry features per ingredient: area (M3). Later: height from depth (M4), plane fit.

area_frac = number of mask pixels / number of pixels of the cropped image (480 x 480).
The network gets  log(area_frac + AREA_EPS), standardized with the mean / std of the TRAIN split.
"""

from pathlib import Path

import numpy as np

from src.data.masks import load_ingredient_table
from src.data.nutrition5k import load_split_ids

CROP_PIXELS = 480 * 480
AREA_EPS = 1e-4          # keeps log() finite for (tiny) masks


def log_area(area_frac):
    """area_frac (numpy array or torch tensor) -> log(area_frac + AREA_EPS)"""
    if isinstance(area_frac, np.ndarray):
        return np.log(area_frac + AREA_EPS)
    import torch
    return torch.log(area_frac + AREA_EPS)


def area_stats(data_root, split_dir):
    """Mean and std of log(area_frac + eps) over all masks of the TRAIN split (train statistics only,
    like the nutrient table). mask_pixels in the csv is counted on the uncropped 480 x 640 image
    (the crop removes only 0.18 % of the mask pixels) - accurate enough for a standardization.
    -> (mean, std) as floats"""
    ingredient_table = load_ingredient_table(data_root)
    train_ids = load_split_ids(split_dir, "train")

    rows = ingredient_table[ingredient_table["dish_id"].isin(train_ids)]
    area = rows["mask_pixels"].to_numpy(dtype=np.float64) / CROP_PIXELS
    x = log_area(area)
    return float(x.mean()), float(x.std())


if __name__ == "__main__":
    # run from the repo root:  python -m src.data.geometry
    ROOT = Path(__file__).resolve().parents[2]
    mean, std = area_stats(ROOT / "data", ROOT / "splits")
    print("log(area_frac + eps) train mean / std:", round(mean, 4), round(std, 4))
