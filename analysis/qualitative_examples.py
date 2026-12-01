"""Qualitative examples for the report: two test dishes with their ingredient masks
and the dish values predicted by B1 and M3-R (mean over seeds 42-44).

Usage (from the repo root):
    python analysis/qualitative_examples.py --out report/figures/qualitative.pdf
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

repo_root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "analysis"))
from src.data.masks import load_ingredient_table, get_dish_ingredients, load_mask, split_mask
from overlay_check import load_rgb, make_overlay

NUTRIENTS = [("mass", "Mass (g)"), ("calories", "Calories (kcal)"), ("fat", "Fat (g)"),
             ("carb", "Carbs (g)"), ("protein", "Protein (g)")]


def mean_over_seeds(model, seeds=(42, 43, 44)):
    """Per-dish predictions of one model, averaged over the seeds."""
    runs = [pd.read_csv(repo_root / "results" / model / f"seed{s}" / "eval_per_dish.csv").set_index("dish_id")
            for s in seeds]
    out = runs[0].copy()
    pred_cols = [c for c in out.columns if c.startswith("pred_")]
    out[pred_cols] = sum(r.loc[out.index, pred_cols] for r in runs) / len(runs)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(repo_root / "data"))
    parser.add_argument("--dishes", nargs="+", default=["dish_1564503219", "dish_1562788601"])
    parser.add_argument("--out", default=str(repo_root / "report" / "figures" / "qualitative.pdf"))
    args = parser.parse_args()

    data_root = Path(args.data_root)
    table = load_ingredient_table(data_root)
    b1, m3r = mean_over_seeds("b1"), mean_over_seeds("m3r")

    fig, axes = plt.subplots(len(args.dishes), 2, figsize=(3.5, 1.75 * len(args.dishes)),
                             gridspec_kw={"width_ratios": [1, 1.25]})
    for row, dish_id in enumerate(args.dishes):
        rgb = load_rgb(data_root, dish_id)
        rows = get_dish_ingredients(table, dish_id)
        masks = split_mask(load_mask(data_root, dish_id), rows["label_value"].tolist())
        overlay = make_overlay(rgb, masks)[:, 160:]          # same crop as our models (right 480 x 480)

        ax_img, ax_tab = axes[row]
        ax_img.imshow(overlay)
        ax_img.set_axis_off()
        ax_img.set_title(f"({'ab'[row]}) {len(masks)} ingredients", fontsize=7, pad=2)

        cells = [[label,
                  f"{b1.loc[dish_id, 'gt_' + key]:.0f}",
                  f"{b1.loc[dish_id, 'pred_' + key]:.0f}",
                  f"{m3r.loc[dish_id, 'pred_' + key]:.0f}"] for key, label in NUTRIENTS]
        ax_tab.set_axis_off()
        tab = ax_tab.table(cellText=cells, colLabels=["", "True", "B1", "M3-R"],
                           loc="center", cellLoc="center", colWidths=[0.42, 0.19, 0.19, 0.2])
        tab.auto_set_font_size(False)
        tab.set_fontsize(6.5)
        tab.scale(1, 1.25)
        for (r, c), cell in tab.get_celld().items():
            cell.set_linewidth(0.3)
            if c == 0:
                cell.set_text_props(ha="left")
                cell._loc = "left"

    fig.tight_layout(pad=0.2, w_pad=0.3, h_pad=0.4)
    out = Path(args.out)
    fig.savefig(out, bbox_inches="tight")
    fig.savefig(out.with_suffix(".png"), dpi=200, bbox_inches="tight")
    print("saved", out)
    for d in args.dishes:
        print(d, get_dish_ingredients(table, d)["annotation_name"].tolist())


if __name__ == "__main__":
    main()
