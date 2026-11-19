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


def fit_table_plane(depth, background, n_iter=200, rel_threshold=0.02, n_sample=5000, seed=0):
    """Fits the table plane Z = a*x + b*y + c with RANSAC.
    depth [480, 640] float32 (meters, 0 = no measurement), background [480, 640] bool.
    rel_threshold: inlier if |residual| < rel_threshold * median depth of the background.
    -> (a, b, c) floats, inlier share (float)"""
    rng = np.random.default_rng(seed)

    valid = background & (depth > 0)
    ys, xs = np.nonzero(valid)
    zs = depth[ys, xs]
    if len(xs) < 3:
        raise ValueError(f"only {len(xs)} valid background pixels, a plane needs at least 3")

    idx = rng.choice(len(xs), size=min(n_sample, len(xs)), replace=False)
    xs, ys, zs = xs[idx], ys[idx], zs[idx]
    xs = xs.astype(np.float64)  
    ys = ys.astype(np.float64)
    zs = zs.astype(np.float64)
    thresh = rel_threshold * np.median(zs)

    best_count = 0
    best_inliers = None 
    for _ in range(n_iter):
        indices = rng.choice(len(xs), size=3, replace=False) 
        A = np.column_stack([xs[indices], ys[indices], np.ones(3)])
        z = zs[indices]
        try:
            a, b, c = np.linalg.solve(A, z) 
        except np.linalg.LinAlgError:
            continue 

        residual = np.abs(a * xs + b * ys + c - zs)
        inliers = residual < thresh 
        count = int(inliers.sum())

        if count > best_count:
            best_count = count
            best_inliers = inliers 

    if best_inliers is None:
        raise ValueError("RANSAC found no plane (all samples were degenerate)")

    # refine: least squares through ALL inliers of the best plane (not only its 3 points)
    A = np.column_stack([xs[best_inliers], ys[best_inliers], np.ones(best_count)])
    z = zs[best_inliers]
    a, b, c = np.linalg.lstsq(A, z, rcond=None)[0]

    inlier_share = best_count / len(xs)
    return (float(a), float(b), float(c)), float(inlier_share)


def relative_height(depth, plane):
    """depth [480, 640], plane (a, b, c) -> h_rel [480, 640] float32.
    h_rel = (Z_table - Z) / Z_table, clipped at 0; pixels without depth (0) -> np.nan"""
    a, b, c = plane
    depth = depth.astype(np.float64)
    xs, ys = np.meshgrid(np.arange(depth.shape[1]), np.arange(depth.shape[0]))
    z_table = a * xs + b * ys + c 

    h_rel = (z_table - depth) / z_table
    h_rel = np.maximum(h_rel, 0.0) 
    h_rel[depth == 0] = np.nan 
    return h_rel.astype(np.float32)


def height_features(h_rel, single_masks):
    """h_rel [480, 640] (may contain nan), single_masks [K, 480, 640] bool
    -> [K, 2] float32: h_mean, h_p90 per mask (nan pixels are ignored)"""
    features = []
    for mask in single_masks:
        values = h_rel[mask] 
        values = values[~np.isnan(values)]     
        if len(values) == 0:
            features.append([0.0, 0.0]) 
        else:
            features.append([np.mean(values), np.percentile(values, 90)])
    return np.array(features, dtype=np.float32) 


# ---------------------------------------------------------------------------------------------
# M4: height features from the precomputed csv (src/data/heights.py -> features/heights_<source>.csv)
# The network gets  log(h + HEIGHT_EPS)  for h_mean and h_p90, standardized with TRAIN statistics.
# ---------------------------------------------------------------------------------------------

FEATURES_DIR = Path(__file__).resolve().parents[2] / "features"    # repo root / features
HEIGHT_COLUMNS = ["h_mean", "h_p90"]
HEIGHT_EPS = 0.01        # ~4 mm at 0.37 m; keeps log() finite for masks with height 0


def load_heights(source):
    """features/heights_<source>.csv -> dict {(dish_id, label_value): np.array([h_mean, h_p90], float32)}"""
    import pandas as pd
    df = pd.read_csv(FEATURES_DIR / f"heights_{source}.csv")
    heights = {}
    for row in df.itertuples():
        key = (row.dish_id, int(row.label_value))
        heights[key] = np.array([row.h_mean, row.h_p90], dtype=np.float32)
    return heights


def log_height(h):
    """h (numpy array or torch tensor, any shape) -> log(h + HEIGHT_EPS), like log_area"""
    if isinstance(h, np.ndarray):
        return np.log(h + HEIGHT_EPS)
    import torch
    return torch.log(h + HEIGHT_EPS)


def height_stats(source, split_dir):
    """Mean and std of log_height over all masks of the TRAIN split, one value per column.
    -> (mean [2], std [2]) as lists of floats"""
    import pandas as pd
    df = pd.read_csv(FEATURES_DIR / f"heights_{source}.csv")
    train_ids = load_split_ids(split_dir, "train")
    df = df[df["dish_id"].isin(train_ids)]

    x = log_height(df[HEIGHT_COLUMNS].to_numpy(dtype=np.float64))     # [N, 2]
    return x.mean(axis=0).tolist(), x.std(axis=0).tolist()           # axis 0 = over the masks, 1 value per column


if __name__ == "__main__":
    # run from the repo root:  python -m src.data.geometry
    ROOT = Path(__file__).resolve().parents[2]
    mean, std = area_stats(ROOT / "data", ROOT / "splits")
    print("log(area_frac + eps) train mean / std:", round(mean, 4), round(std, 4))

    # height of the ingredients of one dish, from Depth Anything and from RealSense
    from PIL import Image
    from src.data.masks import load_mask, split_mask, get_dish_ingredients

    data_root = ROOT / "data"
    dish_id = sorted(p.stem for p in (data_root / "depth_da2").glob("*.npy"))[0]
    label_mask = load_mask(data_root, dish_id)
    background = label_mask == 0
    ingredients = get_dish_ingredients(load_ingredient_table(data_root), dish_id)
    single_masks = split_mask(label_mask, ingredients["label_value"].tolist())     # [K, 480, 640], not cropped
    print("dish:", dish_id, "| labels in the mask:", np.unique(label_mask).tolist())

    depth_da2 = np.load(data_root / "depth_da2" / f"{dish_id}.npy").astype(np.float32)
    raw_path = data_root / "nutrition5k" / "imagery" / "realsense_overhead" / dish_id / "depth_raw.png"
    depth_rs = np.array(Image.open(raw_path)).astype(np.float32) / 10000             # 1/10000 m -> m

    for name, depth in [("Depth Anything", depth_da2), ("RealSense", depth_rs)]:
        plane, share = fit_table_plane(depth, background)
        h_rel = relative_height(depth, plane)
        print(f"\n{name}: plane a={plane[0]:.2e} b={plane[1]:.2e} c={plane[2]:.3f} | inlier share {share:.2f}")
        print(f"  h_rel background median {np.nanmedian(h_rel[background]):.4f} | "
              f"whole image p99 {np.nanpercentile(h_rel, 99):.4f}")
        features = height_features(h_rel, single_masks)
        for ingredient_name, (h_mean, h_p90) in zip(ingredients["annotation_name"], features):
            print(f"  {ingredient_name:25s} h_mean {h_mean:.4f}  h_p90 {h_p90:.4f}  "
                  f"(~{h_mean * 37:.1f} / {h_p90 * 37:.1f} cm at 0.37 m)")
