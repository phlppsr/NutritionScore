"""Oracle: true grams x nutrient table (error bound of the table, no model involved).

For every dish: sum over its masks of  grams_k * table[class_k].  Compared with the real dish values.
Masks without values (has_nutrition == 0) have no known grams and count as 0.
The error that remains is caused only by the table (class averages) and by what the masks do not cover.

Usage (from the repo root):   python -m analysis.oracle
"""

from pathlib import Path

import numpy as np

from src.data.masks import (
    load_ingredient_table,
    load_class_vocab,
    get_dish_ingredients,
    build_dish_targets,
)
from src.data.nutrition5k import load_split_ids, load_dish_targets
from src.data.nutrient_table import build_nutrient_table
from src.metrics import compute_metrics, NUTRIENT_NAMES

ROOT = Path(__file__).resolve().parents[1]


def oracle_predictions(table, data_root, split_dir, vocab_dir, split="test"):
    """-> pred [N, 5] and gt [N, 5] for all dishes of the split (same order as the split file)."""

    ingredient_table = load_ingredient_table(data_root)
    vocab = load_class_vocab(vocab_dir)
    dish_targets = load_dish_targets(data_root)
    dish_ids = load_split_ids(split_dir, split)

    pred = np.zeros((len(dish_ids), 5), dtype=np.float64)
    gt = np.zeros((len(dish_ids), 5), dtype=np.float64)

    for i, dish_id in enumerate(dish_ids):
        rows = get_dish_ingredients(ingredient_table, dish_id)
        targets = build_dish_targets(rows, vocab)

        for k in range(len(rows)):
            if targets["ingr_has_gt"][k]:
                grams = targets["y_ingr"][k, 0]                    # column 0 = mass in grams
                class_number = targets["mask_class"][k]
                pred[i] += grams * table[class_number]

        gt[i] = dish_targets[dish_id]

    return pred, gt


if __name__ == "__main__":
    data_root = ROOT / "data"
    split_dir = ROOT / "splits"
    vocab_dir = ROOT / "configs"

    table, _ = build_nutrient_table(data_root, split_dir, vocab_dir)

    for split in ["test", "val"]:
        pred, gt = oracle_predictions(table, data_root, split_dir, vocab_dir, split)
        metrics = compute_metrics(pred, gt)
        print(f"--- oracle on {split} ({len(gt)} dishes) ---")
        for name in NUTRIENT_NAMES:
            print(f"  {name:9s} PMAE {metrics['pmae_' + name]:6.2f} %")
        print(f"  mean PMAE {metrics['mean_pmae']:.2f} %")
        print("  mean prediction / mean gt:", np.round(pred.mean(axis=0) / gt.mean(axis=0), 3))
