"""Zutaten-Tabelle, Klassen-Vokabular und Masken von Hand et al.

Verbindet die Maskenbilder (PNG) mit der Zutaten-CSV: Klassennamen -> feste Nummern,
Maske -> Einzelmasken pro Zutat, Ground Truth pro Zutat und pro Klasse.
"""

from pathlib import Path
import json
import numpy as np
import pandas as pd


# --- Zutaten-Tabelle -------------------------------------------------------

def load_ingredient_table(data_root: Path) -> pd.DataFrame:
    """reads hand_annotations/data/ingredient_nutrition.csv (one row per mask).
    missing nutrition scores (has_nutrition == 0) get NaN -> there are some cases missing!!!"""

    data_root = Path(data_root)
    csv_path = data_root / "hand_annotations" / "data" / "ingredient_nutrition.csv"

    if not csv_path.exists():
        raise FileNotFoundError(f"Not found: {csv_path}")

    df = pd.read_csv(csv_path, dtype={"dish_id": str})
    print(df.shape[0])

    needed = { "dish_id", "annotation_name", "label_value", "has_nutrition", "mass", "calories", "fat", "carb", "protein"}

    missing = needed - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in csv: {missing}")

    sorted_df = df.sort_values(["dish_id", "label_value"])
    sorted_df = sorted_df.reset_index(drop=True)

    return sorted_df



def get_dish_ingredients(table: pd.DataFrame, dish_id: str) -> pd.DataFrame:
    """Gibt die Zeilen eines Gerichts zurück, sortiert nach label_value."""


# --- Klassen-Vokabular -----------------------------------------------------

def build_class_vocab(table: pd.DataFrame) -> dict[str, int]:
    """build {class-name: number} of all annotation_name-values, sorted, numbers: 0-39"""

    unique_names = table["annotation_name"].unique()


    print(unique_names)



def save_class_vocab(vocab: dict[str, int], path: Path) -> None:
    """Speichert das Vokabular als JSON-Datei."""


def load_class_vocab(path: Path) -> dict[str, int]:
    """Liest das Vokabular aus der JSON-Datei wieder ein."""


# --- Masken ----------------------------------------------------------------

def load_mask(data_root: Path, dish_id: str) -> np.ndarray:
    """Lädt die indizierte Masken-PNG eines Gerichts als 2D-Array (H x W, uint8).
    Pixelwert 0 = nicht annotiert, 1, 2, 3, ... = Zutat mit diesem label_value."""


def split_mask(mask: np.ndarray, label_values: list[int]) -> np.ndarray:
    """Zerlegt die indizierte Maske in K binäre Einzelmasken (K x H x W),
    eine pro label_value, in der Reihenfolge der übergebenen Liste."""


# --- Ground Truth ----------------------------------------------------------

def build_dish_targets(rows: pd.DataFrame, vocab: dict[str, int]) -> dict:
    """Baut die Ground Truth eines Gerichts aus seinen Zeilen (kommt später, Details dann):
    Klassen-Nummer pro Zutat, 5 Werte pro Zutat (mass, calories, fat, carb, protein),
    Flag ingr_has_gt pro Zutat, Index der Klasse (cls_index) und Summe pro Klasse (y_cls)."""


if __name__ == "__main__":
    ROOT = Path(__file__).resolve().parents[2]   # data -> src -> Repo-Root
    df = load_ingredient_table(ROOT / "data")

    build_class_vocab(df)