from pathlib import Path
import numpy as np
import pandas as pd

def load_index(data_root: Path) -> pd.DataFrame:
    """read subset_filtered.csv, just keep == 1, sorted by dish_id."""
    csv_path = data_root / "subset_filtered.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={'dish_id': str})
    #print(df.dtypes)
    #print(df.head())
    assert df["dish_id"].is_unique

    needed = {"dish_id", "split", "local_image_dir", "keep"}
    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"There are missing columns in the csv: {missing}")

    filter_df = df["keep"] == 1
    selected = df[filter_df].copy()
    selected = selected.sort_values("dish_id").reset_index(drop=True)
    #print(len(selected)) # has to be 1017

    return selected


def make_val_split(index: pd.DataFrame, val_frac: float, seed: int) -> dict[str, list[str]]:
    """Gibt {"train": [...], "val": [...], "test": [...]} mit dish_ids zurück."""

def save_split_ids(splits: dict[str, list[str]], out_dir: Path) -> None:
    """Pro Split eine Textdatei, eine dish_id pro Zeile."""

def load_split_ids(out_dir: Path, name: str) -> list[str]:
    """Liest eine dieser Dateien wieder ein."""


if __name__ == '__main__':
    data_path = 'C:/Users/schae/NutritionScore/data'
    load_index(Path(data_path))