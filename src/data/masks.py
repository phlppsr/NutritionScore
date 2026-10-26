"""Zutaten-Tabelle, Klassen-Vokabular und Masken von Hand et al.

Verbindet die Maskenbilder (PNG) mit der Zutaten-CSV: Klassennamen -> feste Nummern,
Maske -> Einzelmasken pro Zutat, Ground Truth pro Zutat und pro Klasse.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image

TARGET_COLUMNS = ["mass", "calories", "fat", "carb", "protein"]

# --- Zutaten-Tabelle -------------------------------------------------------

def load_ingredient_table(data_root: Path) -> pd.DataFrame:
    """reads hand_annotations/data/ingredient_nutrition.csv (one row per mask).
    missing nutrition scores (has_nutrition == 0) get NaN 
    -> rows with has_nutrition == 0 have NaN in all five nutrient columns (kept as NaN on purpose)"""

    data_root = Path(data_root)
    csv_path = data_root / "hand_annotations" / "data" / "ingredient_nutrition.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"dish_id": str})

    needed = { "dish_id", "annotation_name", "label_value", "has_nutrition", "mass", "calories", "fat", "carb", "protein"}

    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in csv: {missing}")

    sorted_df = df.sort_values(["dish_id", "label_value"])
    sorted_df = sorted_df.reset_index(drop=True)

    return sorted_df



def get_dish_ingredients(table: pd.DataFrame, dish_id: str) -> pd.DataFrame:
    """Returns the rows of a meal, sorted by label_value"""

    rows = table[table["dish_id"] == dish_id]

    if len(rows) == 0:
        raise ValueError(f"No ingredient rows found for {dish_id}")

    rows = rows.sort_values("label_value").reset_index(drop=True)
    return rows


# --- Klassen-Vokabular -----------------------------------------------------

def build_class_vocab(table: pd.DataFrame) -> dict[str, int]:
    """build {class-name: number} of all annotation_name-values, sorted, numbers: 0-39"""

    unique_classes = table["annotation_name"].unique()
    sorted_classes = sorted(unique_classes)

    vocab = {}

    for i, curr_class in enumerate(sorted_classes):
        vocab[curr_class] = i

    return vocab


def save_class_vocab(vocab: dict[str, int], path: Path) -> None:
    """saves the vocab in a JSON-file"""

    path = Path(path)
    full_path = path / "vocab.json"
    path.mkdir(parents=True, exist_ok=True)

    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)


def load_class_vocab(path: Path) -> dict[str, int]:
    """Liest das Vokabular aus der JSON-Datei wieder ein."""

    path = Path(path)
    full_path = path / "vocab.json"
    with open(full_path, "r", encoding="utf-8") as f:
        vocab_back = json.load(f)

    return vocab_back


# --- Masken ----------------------------------------------------------------

def load_mask(data_root: Path, dish_id: str) -> np.ndarray:
    """loads the mask of one meal"""

    data_root = Path(data_root)
    mask_path = data_root / "hand_annotations" / "data" / "masks" / f"{dish_id}.png"

    if not mask_path.exists():
        raise FileNotFoundError(f"Not found: {mask_path}")

    img = Image.open(mask_path)
    mask = np.array(img)

    return mask


def split_mask(mask: np.ndarray, label_values: list[int]) -> np.ndarray:
    """splits mask in binary single masks, for each label one mask"""

    if len(label_values) == 0:
        raise ValueError("label_values is empty")

    single_masks = []
    for value in label_values:
        single = (mask == value)
        single_masks.append(single)

    return np.stack(single_masks, axis=0)


# --- Ground Truth ----------------------------------------------------------

def build_dish_targets(rows: pd.DataFrame, vocab: dict[str, int]) -> dict:
    """Builds the ground truth of one dish from its rows (sorted by label_value)."""

    num_masks = len(rows)
    if num_masks == 0:
        raise ValueError("rows is empty")

    # class number per mask
    mask_class_list = []
    for name in rows["annotation_name"]:
        mask_class_list.append(vocab[name])
    mask_class = np.array(mask_class_list, dtype=np.int64)

    # five values per mask, NaN -> 0, remember which rows are valid
    y_ingr = rows[TARGET_COLUMNS].to_numpy(dtype=np.float32).copy()
    ingr_has_gt = ~np.isnan(y_ingr).any(axis=1)
    y_ingr[~ingr_has_gt] = 0.0

    # slot number per mask (same class -> same slot)
    slot_of = {}
    cls_index_list = []
    for class_number in mask_class_list:
        if class_number not in slot_of:
            slot_of[class_number] = len(slot_of)
        cls_index_list.append(slot_of[class_number])
    cls_index = np.array(cls_index_list, dtype=np.int64)
    num_slots = len(slot_of)

    # sum of the values per slot, hide slots with a missing member
    y_cls = np.zeros((num_slots, len(TARGET_COLUMNS)), dtype=np.float32)
    cls_has_gt = np.ones(num_slots, dtype=bool)
    for k in range(num_masks):
        slot = cls_index[k]
        if ingr_has_gt[k]:
            y_cls[slot] += y_ingr[k] # adding 2 masks of the same class
        else:
            cls_has_gt[slot] = False # there are some gt labels missing
    y_cls[~cls_has_gt] = 0.0

    return {
        "mask_class": mask_class,
        "y_ingr": y_ingr,
        "ingr_has_gt": ingr_has_gt,
        "cls_index": cls_index,
        "y_cls": y_cls,
        "cls_has_gt": cls_has_gt }

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]   # data -> src -> Repo-Root
    df = load_ingredient_table(ROOT / "data")
    vocab = build_class_vocab(df)
    save_class_vocab(vocab, ROOT / "configs")

    # testing one specific dish
    dish_id = "dish_1558725621"
    rows = get_dish_ingredients(df, dish_id)
    mask = load_mask(ROOT / "data", dish_id)
    label_values = rows["label_value"].tolist()
    splitted_masks = split_mask(mask, label_values)
    targets = build_dish_targets(rows, vocab)

    print("mask shape:", mask.shape, "dtype:", mask.dtype)
    print("mask unique values:", np.unique(mask))
    print("single masks shape:", splitted_masks.shape)

    print("pixel sums vs. mask_pixels:")
    pixel_sums = splitted_masks.sum(axis=(1, 2))
    for label, name, got, expected in zip(label_values, rows["annotation_name"], pixel_sums, rows["mask_pixels"]):
        print(f"  label {label} ({name}): sum={got}, mask_pixels={expected}")

    print("targets:")
    for key, value in targets.items():
        print(f"  {key}: shape={value.shape}, value=\n{value}")
