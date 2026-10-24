"""Create the train / val / test dish-ID lists and save them to splits/.

Reads data/subset_filtered.csv (only dishes with keep == 1), splits Hand et al.'s
train set into train and val with a fixed seed, keeps their test set unchanged,
and writes one text file per split (train.txt, val.txt, test.txt), one dish_id
per line. The training code only reads these files, it never shuffles itself.

Usage (works from any working directory):
    python scripts/make_splits.py
    python scripts/make_splits.py --val-frac 0.1 --seed 42

Options:
    --data-root   folder containing subset_filtered.csv  (default: data)
    --out-dir     folder for the split files             (default: splits)
    --val-frac    fraction of the train set used as val  (default: 0.10)
    --seed        random seed for the val selection      (default: 42)
"""

import argparse
import sys
from pathlib import Path

repo_root = Path(__file__).resolve().parents[1] # one stage above scripts
sys.path.insert(0, str(repo_root))
from src.data.nutrition5k import load_index, make_val_split, save_split_ids

def main():
    parser = argparse.ArgumentParser(description="Shuffles Dishes")
    parser.add_argument("--data-root", default=str(repo_root / "data"))
    parser.add_argument("--out-dir", default=str(repo_root / "splits"))
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    index = load_index(args.data_root)
    split_dict = make_val_split(index, args.val_frac, args.seed)
    save_split_ids(split_dict, args.out_dir)


if __name__ == "__main__":
    main()