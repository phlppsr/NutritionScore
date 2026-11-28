"""Summarize a completed mask run and illustrate a match and a missed ingredient."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from scripts.sam_masks import ROOT, load_rgb
from src.data.masks import load_mask
from src.data.nutrition5k import load_split_ids


def verify_masks(folder, rows, dishes, expected_ids):
    """Cross-check saved PNGs against both CSVs and the original annotations."""
    if dishes.dish_id.tolist() != expected_ids or set(rows.dish_id) != set(expected_ids):
        raise ValueError("CSV dish IDs differ from the requested split")
    if {p.stem for p in folder.glob("*.png")} != set(expected_ids):
        raise ValueError("Output PNGs differ from the requested split")
    for dish in dishes.itertuples():
        gt = load_mask(ROOT / "data", dish.dish_id)
        with Image.open(folder / f"{dish.dish_id}.png") as image:
            pred = np.array(image)
        ingredients = rows[rows.dish_id == dish.dish_id]
        labels = ingredients.label_value.to_numpy()
        if pred.shape != gt.shape or pred.dtype != np.uint8:
            raise ValueError(f"Invalid label map for {dish.dish_id}")
        gt_counts = np.bincount(gt.ravel(), minlength=256)
        pred_counts = np.bincount(pred.ravel(), minlength=256)
        valid = (
            set(labels) == set(np.flatnonzero(gt_counts[1:]) + 1)
            and set(np.flatnonzero(pred_counts[1:]) + 1).issubset(labels)
            and ingredients.label_value.is_unique
            and np.array_equal(gt_counts[labels], ingredients.gt_pixels)
            and np.array_equal(pred_counts[labels], ingredients.pred_pixels)
            and np.array_equal(pred_counts[labels] > 0, ingredients.matched)
            and dish.n_gt == len(labels)
            and dish.n_matched == ingredients.matched.sum()
            and dish.gt_food_pixels == (gt > 0).sum()
            and dish.covered_pixels == ((gt > 0) & (pred > 0)).sum()
            and dish.extra_pixels == ((gt == 0) & (pred > 0)).sum()
        )
        if not valid:
            raise ValueError(f"PNG and CSV counts disagree for {dish.dish_id}")


def outline(rgb, mask):
    """Draw both sides of each ingredient boundary over the original photo."""
    pixels = rgb.copy()
    edge = np.zeros(mask.shape, dtype=bool)
    edge[1:] |= mask[1:] != mask[:-1]
    edge[:, 1:] |= mask[:, 1:] != mask[:, :-1]
    pixels[edge] = (0, 255, 255)
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mask_dir", type=Path)
    parser.add_argument("--title", required=True)
    parser.add_argument("--split", required=True, choices=["val", "test"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = pd.read_csv(args.mask_dir / "matching.csv")
    dishes = pd.read_csv(args.mask_dir / "dishes.csv")
    ids = load_split_ids(ROOT / "splits", args.split)[:args.limit]
    verify_masks(args.mask_dir, rows, dishes, ids)
    found = rows[rows.matched == 1]
    missed = rows[rows.matched == 0]
    food = dishes.gt_food_pixels.sum()
    mean_iou = f"{found.iou.mean():.4f}" if len(found) else "Undefined (no matches)"
    lines = [f"# {args.title}", "",
             f"The generator found **{len(found)} of {len(rows)} annotated ingredients ({len(found)/len(rows):.2%})** "
             f"across {len(dishes)} dishes. {int((dishes.n_matched == 0).sum())} dishes had zero matches.", "",
             "| Measure | Result |", "|---|---:|",
             f"| Mean IoU of accepted candidates before overlap resolution | {mean_iou} |",
             f"| Annotated food pixels covered | {dishes.covered_pixels.sum():,} / {food:,} ({dishes.covered_pixels.sum()/food:.2%}) |",
             f"| Extra pixels outside annotated food, as a share of annotated food area | {dishes.extra_pixels.sum():,} ({dishes.extra_pixels.sum()/food:.2%}) |",
             f"| Mean candidates per dish | {dishes.n_sam.mean():.1f} |",
             f"| Mean processing time per dish, excluding model startup | {dishes.seconds.mean():.2f} s |", "",
             "Ingredient names come from the human annotations. Each ingredient and candidate can be paired once at IoU 0.5 or higher. "
             "Unmatched candidates are discarded. Coverage and extra pixels are measured on the saved label maps.", ""]
    examples = []
    if len(found):
        examples.append(("Highest-IoU match", found.loc[found.iou.idxmax()]))
    if len(missed):
        examples.append(("Largest missed ingredient by annotated area", missed.loc[missed.gt_pixels.idxmax()]))
    if len(dishes) == 2:
        shown = {row.dish_id for _, row in examples}
        for dish in dishes.dish_id:
            if dish not in shown:
                examples.append(("Second validation example", rows[rows.dish_id == dish].iloc[0]))
    for index, (caption, row) in enumerate(examples, 1):
        dish = row.dish_id
        gt = load_mask(ROOT / "data", dish)
        rgb = load_rgb(ROOT / "data", dish)
        with Image.open(args.mask_dir / f"{dish}.png") as png:
            pred = np.array(png)
        panels = [Image.fromarray(rgb), outline(rgb, gt == row.label_value), outline(rgb, pred == row.label_value)]
        sheet = Image.new("RGB", (960, 265), "white")
        draw = ImageDraw.Draw(sheet)
        for i, (panel, label) in enumerate(zip(panels, ["Photo", "Human outline", "SAM outline"])):
            sheet.paste(panel.resize((320, 240), Image.Resampling.LANCZOS), (320*i, 25))
            draw.text((320*i+8, 6), label, fill="black")
        name = f"example_{index}.png"
        sheet.save(args.out / name)
        lines.extend([f"## {caption}", "", f"{dish}, {row.annotation_name} (label {row.label_value}). "
                      f"The annotation covers {row.gt_pixels:,} pixels. The saved outline covers {row.pred_pixels:,} pixels. "
                      + (f"Candidate IoU was {row.iou:.4f}." if row.matched else "No outline survived matching for this ingredient."),
                      "", f"![{caption} for {row.annotation_name}]({name})", ""])
    (args.out / "report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
