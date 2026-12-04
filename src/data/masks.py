"""Ingredient table, class vocabulary and masks of Hand et al.

Connects the mask images (PNG) with the ingredient CSV: class names -> fixed numbers,
label mask -> one binary mask per ingredient, ground truth per ingredient and per class.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image

TARGET_COLUMNS = ["mass", "calories", "fat", "carb", "protein"]


def load_ingredient_table(data_root: Path) -> pd.DataFrame:
    """Reads hand_annotations/data/ingredient_nutrition.csv (one row per mask), sorted by dish and label.
    Rows with has_nutrition == 0 have NaN in all five nutrient columns (kept as NaN on purpose)."""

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
    """Returns the rows of one dish, sorted by label_value."""

    rows = table[table["dish_id"] == dish_id]

    if len(rows) == 0:
        raise ValueError(f"No ingredient rows found for {dish_id}")

    rows = rows.sort_values("label_value").reset_index(drop=True)
    return rows


# --- class vocabulary ------------------------------------------------------

def build_class_vocab(table: pd.DataFrame) -> dict[str, int]:
    """Builds {class name: number} from all annotation_name values, sorted alphabetically (0-39)."""

    unique_classes = table["annotation_name"].unique()
    sorted_classes = sorted(unique_classes)

    vocab = {}

    for i, curr_class in enumerate(sorted_classes):
        vocab[curr_class] = i

    return vocab


def save_class_vocab(vocab: dict[str, int], path: Path) -> None:
    """Saves the vocabulary as <path>/vocab.json."""

    path = Path(path)
    full_path = path / "vocab.json"
    path.mkdir(parents=True, exist_ok=True)

    with open(full_path, "w", encoding="utf-8") as f:
        json.dump(vocab, f, indent=2)


def load_class_vocab(path: Path) -> dict[str, int]:
    """Loads the vocabulary from <path>/vocab.json."""

    path = Path(path)
    full_path = path / "vocab.json"
    with open(full_path, "r", encoding="utf-8") as f:
        vocab_back = json.load(f)

    return vocab_back



def load_mask(data_root: Path, dish_id: str) -> np.ndarray:
    """Loads the label mask of one dish (one label value per ingredient, 0 = background)."""

    data_root = Path(data_root)
    mask_path = data_root / "hand_annotations" / "data" / "masks" / f"{dish_id}.png"

    if not mask_path.exists():
        raise FileNotFoundError(f"Not found: {mask_path}")

    img = Image.open(mask_path)
    mask = np.array(img)

    return mask


def split_mask(mask: np.ndarray, label_values: list[int]) -> np.ndarray:
    """Splits the label mask into one binary mask per label value -> [K, H, W] bool."""

    if len(label_values) == 0:
        raise ValueError("label_values is empty")

    single_masks = []
    for value in label_values:
        single = (mask == value)
        single_masks.append(single)

    return np.stack(single_masks, axis=0)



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
            y_cls[slot] += y_ingr[k] # two masks of the same class are added up
        else:
            cls_has_gt[slot] = False # a member of this class has no ground truth
    y_cls[~cls_has_gt] = 0.0

    return {
        "mask_class": mask_class,
        "y_ingr": y_ingr,
        "ingr_has_gt": ingr_has_gt,
        "cls_index": cls_index,
        "y_cls": y_cls,
        "cls_has_gt": cls_has_gt }

if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]   # data -> src -> repo root
    df = load_ingredient_table(ROOT / "data")
    vocab = build_class_vocab(df)
    save_class_vocab(vocab, ROOT / "configs")

    # check one dish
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
