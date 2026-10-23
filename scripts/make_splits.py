"""Erzeugt die ID-Listen für Train / Val / Test und speichert sie in splits/.

Aufruf (aus dem Repo-Root oder aus scripts/):
    python scripts/make_splits.py
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # damit "from src..." von überall funktioniert

from src.data.nutrition5k import add_val_split, load_index, save_split_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=ROOT / "data")
    parser.add_argument("--out", default=ROOT / "splits")
    parser.add_argument("--val_frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    index = load_index(args.data)
    index = add_val_split(index, args.val_frac, args.seed)
    save_split_ids(index, args.out)

    print(index["split"].value_counts().to_string())
    print("gesamt:", len(index))


if __name__ == "__main__":
    main()
