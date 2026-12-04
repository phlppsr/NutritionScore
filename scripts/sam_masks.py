"""Automatic ingredient masks from the Segment Anything Model (SAM) for the realistic test.

SAM generates candidate masks for every image. Each annotated ingredient gets at most one SAM mask
(greedy one-to-one matching, IoU >= --iou-thr) and keeps its annotated class (oracle class).
The result is saved as label PNGs in the same format as the masks of Hand et al., plus matching.csv
and dishes.csv with the statistics.

Usage (from the repo root):
    python -m scripts.sam_masks --split test --source sam --checkpoint sam_vit_h_4b8939.pth --out features/sam
    python -m scripts.sam_masks --split test --source gt --out features/sam_gtcheck     # self-test with the human masks
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.data.masks import get_dish_ingredients, load_ingredient_table, load_mask, split_mask
from src.data.nutrition5k import load_split_ids

ROOT = Path(__file__).resolve().parents[1]


def load_rgb(data_root, dish_id):
    path = data_root / "nutrition5k/imagery/realsense_overhead" / dish_id / "rgb.png"
    with Image.open(path) as image:
        return np.array(image.convert("RGB"))


def load_gt(ingredient_table, data_root, dish_id):
    rows = get_dish_ingredients(ingredient_table, dish_id)
    labels = rows.label_value.tolist()
    return rows, labels, split_mask(load_mask(data_root, dish_id), labels)


def build_generator(checkpoint, model_type, device):
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    model = sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device)
    return SamAutomaticMaskGenerator(model)


def predict_sam(generator, image):
    regions = generator.generate(image)
    if not regions:
        return np.zeros((0, *image.shape[:2]), dtype=bool)
    return np.stack([region["segmentation"] for region in regions])


def iou_matrix(pred, gt):
    if not len(pred):
        return np.zeros((0, len(gt)))
    p = pred.reshape(len(pred), -1).astype(np.float32)
    g = gt.reshape(len(gt), -1).astype(np.float32)
    intersection = p @ g.T
    union = p.sum(1)[:, None] + g.sum(1) - intersection
    return intersection / np.maximum(union, 1)


def match(iou, thr):
    pairs = sorted(zip(*np.where(iou >= thr)), key=lambda pair: -iou[pair])
    used_pred, used_gt = set(), set()
    matches = []
    for p, g in pairs:
        if p not in used_pred and g not in used_gt:
            matches.append((p, g, float(iou[p, g])))
            used_pred.add(p)
            used_gt.add(g)
    return matches


def build_label_map(pred, matches, label_values, shape):
    if not all(0 < value < 256 for value in label_values):
        raise ValueError("Ingredient labels must be between 1 and 255")
    result = np.zeros(shape, dtype=np.uint8)
    for p, g, _ in sorted(matches, key=lambda pair: pred[pair[0]].sum(), reverse=True):
        result[pred[p]] = label_values[g]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["val", "test"], required=True)
    parser.add_argument("--source", choices=["gt", "sam"], required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-type", choices=["vit_b", "vit_l", "vit_h"], default="vit_h")
    parser.add_argument("--iou-thr", type=float, default=0.5)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not 0 < args.iou_thr <= 1 or (args.limit is not None and args.limit < 1):
        parser.error("Use a positive limit and an IoU threshold in (0, 1]")
    generator = None
    if args.source == "sam":
        import torch
        if args.checkpoint is None:
            parser.error("--source sam requires --checkpoint")
        generator = build_generator(args.checkpoint, args.model_type, "cuda" if torch.cuda.is_available() else "cpu")

    data = ROOT / "data"
    table = load_ingredient_table(data)
    ids = load_split_ids(ROOT / "splits", args.split)[:args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    matching, dishes = [], []
    for index, dish in enumerate(ids, 1):
        start = time.perf_counter()
        rows, labels, gt = load_gt(table, data, dish)
        pred = gt if generator is None else predict_sam(generator, load_rgb(data, dish))
        matches = match(iou_matrix(pred, gt), args.iou_thr)
        result = build_label_map(pred, matches, labels, gt.shape[1:])
        Image.fromarray(result).save(args.out / f"{dish}.png")
        if generator is None and not np.array_equal(result, load_mask(data, dish)):
            raise ValueError(f"{dish}: GT reconstruction differs from the original")
        counts = np.bincount(result.ravel(), minlength=256)
        scores = {g: score for _, g, score in matches}
        for g, label in enumerate(labels):
            found = int(counts[label] > 0)
            matching.append(dict(dish_id=dish, label_value=label, annotation_name=rows.annotation_name.iloc[g],
                                 matched=found, iou=scores[g] if found else 0.0,
                                 gt_pixels=int(gt[g].sum()), pred_pixels=int(counts[label])))
        food = gt.any(axis=0)
        covered = result > 0
        elapsed = time.perf_counter() - start
        n_matched = int(np.count_nonzero(counts[1:]))
        dishes.append(dict(dish_id=dish, n_sam=len(pred), n_gt=len(gt), n_matched=n_matched,
                           gt_food_pixels=int(food.sum()), covered_pixels=int((food & covered).sum()),
                           extra_pixels=int((~food & covered).sum()), seconds=elapsed))
        print(f"{index}/{len(ids)} {dish}: {n_matched}/{len(gt)} matched, {elapsed:.2f}s", flush=True)
    matching, dishes = pd.DataFrame(matching), pd.DataFrame(dishes)
    matching.to_csv(args.out / "matching.csv", index=False)
    dishes.to_csv(args.out / "dishes.csv", index=False)
    pixels = dishes.gt_food_pixels.sum()
    print(f"Detected {matching.matched.mean():.2%}, matched IoU {matching.loc[matching.matched == 1, 'iou'].mean():.4f}, "
          f"coverage {dishes.covered_pixels.sum()/pixels:.2%}, extra {dishes.extra_pixels.sum()/pixels:.2%}, "
          f"zero-match dishes {(dishes.n_matched == 0).sum()}, {dishes.n_sam.mean():.1f} candidates/image, "
          f"{dishes.seconds.mean():.2f}s/image")


if __name__ == "__main__":
    main()
