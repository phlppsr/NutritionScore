"""Dish-level ground truth, the list of usable dishes and the train / val / test splits."""

from pathlib import Path

import numpy as np
import pandas as pd

from src.data.masks import TARGET_COLUMNS


def load_dish_targets(data_root: Path) -> dict[str, np.ndarray]:
    """Reads hand_annotations/data/dish_nutrition.csv and returns {dish_id: array of 5 floats}.
    Order of the 5 values: mass, calories, fat, carb, protein (float32)."""

    data_root = Path(data_root)
    csv_path = data_root / "hand_annotations" / "data" / "dish_nutrition.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={'dish_id': str})

    needed = {"dish_id", "mass", "calories", "fat", "carb", "protein"}

    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"There are missing columns in the csv: {missing}")
    # one float32 array with the 5 values per dish
    dishes = {}
    for _, dish in df.iterrows():
        dish_values = []
        for col in TARGET_COLUMNS:
            dish_values.append(dish[col])
        dishes[dish["dish_id"]] = np.array(dish_values, np.float32)

    return dishes


def load_index(data_root: Path) -> pd.DataFrame:
    """Reads subset_filtered.csv and keeps the usable dishes (keep == 1), sorted by dish_id."""

    data_root = Path(data_root)
    csv_path = data_root / "subset_filtered.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={'dish_id': str})
    needed = {"dish_id", "split", "local_image_dir", "keep"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"There are missing columns in the csv: {missing}")

    assert df["dish_id"].is_unique

    filter_df = df["keep"] == 1
    selected = df[filter_df].copy()
    selected = selected.sort_values("dish_id").reset_index(drop=True)
    # 1017 dishes after the container filter

    return selected


def make_val_split(index: pd.DataFrame, val_frac: float, seed: int) -> dict[str, list[str]]:
    """Splits off a random val_frac of the official train split as validation set.
    Returns {"train": [...], "val": [...], "test": [...]} with sorted dish IDs."""

    if val_frac <= 0.0 or val_frac >= 1.0:
        raise ValueError("val_frac must be between 0 and 1")

    rng = np.random.default_rng(seed)

    train_data = index.loc[index["split"] == "train", "dish_id"].to_numpy()
    test_data = index.loc[index["split"] == "test", "dish_id"].to_numpy()

    amount_train_data = len(train_data)
    order = rng.permutation(amount_train_data)

    amount_val = int(np.floor(amount_train_data * val_frac))
    val_pos = order[:amount_val]
    train_pos = order [amount_val:]

    val_ids = train_data[val_pos]
    train_ids = train_data[train_pos]

    val_list = sorted(val_ids.tolist())
    train_list = sorted(train_ids.tolist())
    test_list = sorted(test_data.tolist())

    output_dict = {
        "train": train_list,
        "val": val_list,
        "test": test_list,
    }

    return output_dict


def save_split_ids(splits: dict[str, list[str]], out_dir: Path) -> None:
    """Writes <out_dir>/<split>.txt for every split, one dish ID per line."""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, dishes in splits.items():
        file_path = out_dir / f"{name}.txt"

        with open(file_path, "w", encoding="utf-8") as f:
            for dish in dishes:
                f.write(dish + "\n")


def load_split_ids(out_dir: Path, name: str) -> list[str]:
    """Reads <out_dir>/<name>.txt -> list of dish IDs."""

    out_dir = Path(out_dir)
    file_path = out_dir / f"{name}.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"Split file not found: {file_path}")

    result = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            dish_id = line.strip()
            if dish_id != "":
                result.append(dish_id)

    return result


if __name__ == "__main__":
    # quick check (the split files themselves are written by scripts/make_splits.py)
    ROOT = Path(__file__).resolve().parents[2]   # data -> src -> repo root
    splits = make_val_split(load_index(ROOT / "data"), 0.1, 42)
    print({name: len(ids) for name, ids in splits.items()})   # expect train 777, val 86, test 154
