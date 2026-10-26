import numpy as np
import pandas as pd
from pathlib import Path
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
    # 5. loop over the rows, put the 5 values into one float32 array per dish
    dishes = {}
    for _, dish in df.iterrows():
        dish_values = []
        for col in TARGET_COLUMNS:
            dish_values.append(dish[col])
        dishes[dish["dish_id"]] = np.array(dish_values, np.float32)

    return dishes


def load_index(data_root: Path) -> pd.DataFrame:
    """read subset_filtered.csv, just keep == 1, sorted by dish_id"""

    data_root = Path(data_root)
    csv_path = data_root / "subset_filtered.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={'dish_id': str})
    # print(df.dtypes)
    # print(df.head())

    needed = {"dish_id", "split", "local_image_dir", "keep"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"There are missing columns in the csv: {missing}")

    assert df["dish_id"].is_unique

    filter_df = df["keep"] == 1
    selected = df[filter_df].copy()
    selected = selected.sort_values("dish_id").reset_index(drop=True)
    #print(len(selected)) # has to be 1017

    return selected


def make_val_split(index: pd.DataFrame, val_frac: float, seed: int) -> dict[str, list[str]]:
    """returns {"train": [...], "val": [...], "test": [...]} with dish_ids"""

    if val_frac <= 0.0 or val_frac >= 1.0:
        raise ValueError("val_frac should be picked correctly (0 < val_frac < 1)")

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
    """Save a txt for each split, one dish_id per row"""

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, dishes in splits.items():
        file_path = out_dir / f"{name}.txt"

        with open(file_path, "w", encoding="utf-8") as f:
            for dish in dishes:
                f.write(dish + "\n")


def load_split_ids(out_dir: Path, name: str) -> list[str]:
    """Read the txts of file splits"""

    out_dir = Path(out_dir)
    file_path = out_dir / f"{name}.txt"

    if not file_path.exists():
        raise FileNotFoundError(f"Trying to load the ids. The file does not exist: {file_path}")

    result = []

    with open(file_path, "r", encoding="utf-8") as f:
        for line in f:
            dish_id = line.strip()
            if dish_id != "":
                result.append(dish_id)

    return result


if __name__ == '__main__':
    ROOT = Path(__file__).resolve().parents[2]   # data -> src -> Repo-Root
    df = load_index(ROOT / "data")
    data_dict = make_val_split(df, 0.1, 42)

    save_split_ids(data_dict, "./Splits")
    print(load_split_ids("./Splits", "train"))