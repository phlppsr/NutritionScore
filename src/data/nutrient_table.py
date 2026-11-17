"""nutrient_per_gram[class][nutrient], computed from the train split only.

Used by M2-M4 (grams x table = nutrients) and by analysis/oracle.py.
Column order everywhere: mass, calories, fat, carb, protein (mass per gram is always 1).
"""

from pathlib import Path

import numpy as np

from src.data.masks import (
    load_ingredient_table,
    load_class_vocab,
    get_dish_ingredients,
    build_dish_targets,
)
from src.data.nutrition5k import load_split_ids


def build_nutrient_table(data_root, split_dir, vocab_dir):
    """Nutrient per gram for every class, from the train split only.
    Returns table [num_classes, 5] (float64) and grams_per_class [num_classes] (train grams per class).
    Classes without any train row use the average over all train ingredients."""

    ingredient_table = load_ingredient_table(data_root)
    vocab = load_class_vocab(vocab_dir)
    train_ids = load_split_ids(split_dir, "train")
    num_classes = len(vocab)

    # sum the values of all masks per class: [num_classes, 5]
    sums = np.zeros((num_classes, 5), dtype=np.float64)
    for dish_id in train_ids:
        rows = get_dish_ingredients(ingredient_table, dish_id)
        targets = build_dish_targets(rows, vocab)
        for k in range(len(rows)):
            if targets["ingr_has_gt"][k]:
                class_number = targets["mask_class"][k]
                sums[class_number] += targets["y_ingr"][k]

    # average over ALL train ingredients, column 0 = grams
    total = sums.sum(axis=0)
    global_per_gram = total / total[0]

    # per class: values / grams
    table = np.zeros((num_classes, 5), dtype=np.float64)
    for class_number in range(num_classes):
        grams = sums[class_number, 0]
        if grams > 0:
            table[class_number] = sums[class_number] / grams
        else:
            table[class_number] = global_per_gram

    grams_per_class = sums[:, 0]
    return table, grams_per_class


if __name__ == "__main__":
    # run from the repo root:  python -m src.data.nutrient_table
    ROOT = Path(__file__).resolve().parents[2]
    table, grams = build_nutrient_table(ROOT / "data", ROOT / "splits", ROOT / "configs")
    vocab = load_class_vocab(ROOT / "configs")
    names = sorted(vocab, key=vocab.get)

    print("table:", table.shape) # expect (40, 5)
    print("rice (30):", np.round(table[vocab["rice"]], 3))# expect about [1, 1.289, 0.012, 0.263, 0.031]
    print("mass column all 1:", bool(np.allclose(table[:, 0], 1.0))) # expect True
    for class_number in range(len(names)):
        if grams[class_number] == 0:
            print("no train rows, fallback used for:", names[class_number])
