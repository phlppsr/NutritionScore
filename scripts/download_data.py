#!/usr/bin/env python3
"""Downloads the data: the ingredient masks of Hand et al. and the matching part of Nutrition5k.

Steps:
  1. clone the annotations of Hand et al. (masks, CSVs) to <out>/hand_annotations
  2. read the dish IDs that have a mask (1056)
  3. ask the Nutrition5k bucket which of them have an overhead image
  4. download only these dishes (RGB + depth), metadata/ and dish_ids/splits/
  5. filter the metadata and split files to these dish IDs
  6. delete all other dish_* folders in imagery/realsense_overhead/
  7. check the result and write <out>/subset_manifest.csv

Needs git and gsutil (pip install gsutil, or the Google Cloud SDK). Pillow is optional (size check).

Usage:
  python scripts/download_data.py                # everything, output to ./data
  python scripts/download_data.py --dry-run      # plan only: no download, no deletion
  python scripts/download_data.py --out <dir>    # other output folder
  python scripts/download_data.py --no-prune     # keep the other dish folders
The script can be restarted; files that are already there are skipped.
"""
import argparse
import csv
import os
import random
import shutil
import stat
import subprocess
import sys
from pathlib import Path

REPO_URL = "https://github.com/liamhand/ingredient-level-nutrition-regression"
BUCKET = "gs://nutrition5k_dataset/nutrition5k_dataset"
EXPECTED_DISHES = 1056      # number of annotated dishes (README of Hand et al.)
MIN_SANE = 1000             # below this, something is wrong: stop before deleting anything


# ----------------------------------------------------------------- helpers
def die(msg):
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)


def rmtree(path):
    """shutil.rmtree that also works on Windows (read-only .git files)."""
    def onerror(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)
    shutil.rmtree(path, onerror=onerror)


def dir_size(path):
    return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def human(n):
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}"
        n /= 1024


def gsutil_ls(url):
    r = subprocess.run(["gsutil", "ls", url], capture_output=True, text=True)
    if r.returncode != 0:
        die(f"'gsutil ls {url}' failed:\n{r.stderr.strip()}")
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def gsutil_cp(sources, dest, batch=50):
    """gsutil -m cp -r -n <sources...> <dest> in batches of 50 URLs.
    -n skips existing files, so a download can be resumed. Batches instead of 'cp -I',
    because -I only handled the first sources on Windows, and 50 URLs stay below the
    Windows limit for the command line."""
    dest.mkdir(parents=True, exist_ok=True)
    sources = list(sources)
    n_batches = max(1, -(-len(sources) // batch))
    for i in range(0, len(sources), batch):
        if n_batches > 1:
            print(f"      batch {i // batch + 1}/{n_batches}")
        r = subprocess.run(["gsutil", "-m", "cp", "-r", "-n",
                            *sources[i:i + batch], str(dest) + os.sep])
        if r.returncode != 0:
            print(f"  WARNING: gsutil cp ended with code {r.returncode} "
                  f"(missing files are caught by the check below)")


# files every dish folder must contain
REQUIRED_FILES = ("rgb.png", "depth_raw.png")


def is_complete(root, dish):
    return all((root / dish / f).is_file() for f in REQUIRED_FILES)


# ----------------------------------------------------------------- step 1
def get_annotations(out):
    ann = out / "hand_annotations"
    if (ann / "data" / "dish_nutrition.csv").exists():
        print(f"[1/7] Annotations already there: {ann}")
        return ann
    print(f"[1/7] Cloning the annotations from {REPO_URL}")
    tmp = out / ".clone_tmp"
    if tmp.exists():
        rmtree(tmp)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    r = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(tmp)], env=env)
    if r.returncode != 0:
        die("git clone failed.")
    commit = subprocess.run(["git", "-C", str(tmp), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    rmtree(tmp / ".git")
    tmp.rename(ann)
    (ann / "COMMIT.txt").write_text(commit + "\n")
    print(f"      commit {commit[:10]} saved to COMMIT.txt")
    return ann


# ----------------------------------------------------------------- step 2
def load_keep_set(ann):
    csv_path = ann / "data" / "dish_nutrition.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with_nutrition = {r["dish_id"]: r["split"] for r in rows}
    masks = {p.stem for p in (ann / "data" / "masks").glob("dish_*.png")}
    keep = sorted(set(with_nutrition) & masks)
    print(f"[2/7] Dish IDs: {len(with_nutrition)} in dish_nutrition.csv, "
          f"{len(masks)} masks, {len(keep)} with both")
    if set(with_nutrition) != masks:
        print(f"      note: {len(set(with_nutrition) ^ masks)} IDs are only in one of the two sources")
    if len(keep) < MIN_SANE:
        die(f"Only {len(keep)} IDs found (expected ~{EXPECTED_DISHES}). "
            "The annotations look different - stopping before anything is deleted.")
    return keep, {d: with_nutrition[d] for d in keep}


# ----------------------------------------------------------------- step 3
def available_dishes():
    print("[3/7] Asking the bucket which dishes have an overhead image")
    lines = gsutil_ls(f"{BUCKET}/imagery/realsense_overhead/")
    avail = {ln.rstrip("/").split("/")[-1] for ln in lines if ln.endswith("/")}
    avail = {a for a in avail if a.startswith("dish_")}
    print(f"      {len(avail)} dishes with an overhead folder in the bucket")
    return avail


# ----------------------------------------------------------------- step 4
def download(n5k, need, dry):
    print(f"[4/7] Downloading to {n5k}")
    if dry:
        print(f"      (dry run) would download metadata/, dish_ids/splits/ and {len(need)} dish folders")
        return
    print("      - metadata/")
    gsutil_cp([f"{BUCKET}/metadata"], n5k)
    print("      - dish_ids/splits/")
    gsutil_cp([f"{BUCKET}/dish_ids/splits"], n5k / "dish_ids")
    print(f"      - {len(need)} dish folders (RGB + depth), this takes a while ...")
    root = n5k / "imagery" / "realsense_overhead"

    def urls(ds):
        return [f"{BUCKET}/imagery/realsense_overhead/{d}" for d in ds]

    gsutil_cp(urls(need), root)

    # retry incomplete dishes (stops as soon as a round brings nothing new)
    miss = [d for d in need if not is_complete(root, d)]
    rounds = 0
    while miss and rounds < 5:
        rounds += 1
        print(f"      {len(miss)} dishes incomplete, retry {rounds}")
        gsutil_cp(urls(miss), root)
        still = [d for d in miss if not is_complete(root, d)]
        if len(still) == len(miss):
            miss = still
            break
        miss = still
    if miss:
        print(f"      WARNING: {len(miss)} dishes could not be downloaded completely, "
              f"e.g. {miss[:3]}")


# ----------------------------------------------------------------- step 5
def filter_text_file(path, keep):
    """Keeps the lines whose first field is not a dish ID or is in keep."""
    with open(path, encoding="utf-8", newline="") as f:
        lines = f.read().splitlines(keepends=True)
    kept, dropped = [], 0
    for ln in lines:
        first = ln.split(",", 1)[0].strip()
        if first.startswith("dish_") and first not in keep:
            dropped += 1
        else:
            kept.append(ln)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.writelines(kept)
    tmp.replace(path)
    return len(kept), dropped


def filter_metadata(n5k, keep, dry):
    print("[5/7] Filtering the metadata and split files to the annotated dishes")
    keep = set(keep)
    files = []
    # only the dish metadata and the split lists; ingredients_metadata.csv has no dish rows
    for sub, pattern in (("metadata", "dish_metadata*.csv"), ("dish_ids/splits", "*.txt")):
        d = n5k / sub
        if d.is_dir():
            files += sorted(d.glob(pattern))
    if not files:
        print("      no files found (dry run or failed download)")
        return
    for p in files:
        if dry:
            print(f"      (dry run) {p.name}")
            continue
        kept, dropped = filter_text_file(p, keep)
        if kept == 0:
            p.unlink()
            print(f"      {p.name}: no annotated dishes -> file deleted")
        else:
            print(f"      {p.name}: {kept} lines kept, {dropped} removed")


# ----------------------------------------------------------------- step 6
def prune(out, n5k, keep, no_prune, dry):
    root = n5k / "imagery" / "realsense_overhead"
    print("[6/7] Deleting the dishes without a mask")
    if no_prune:
        print("      skipped (--no-prune)")
        return
    if not root.is_dir():
        print("      folder does not exist, nothing to do")
        return
    # safety checks: only inside <out>, only dish_* folders, plausible keep set
    if out.resolve() not in root.resolve().parents:
        die("The folder to prune is outside the output folder - stopped.")
    if len(keep) < MIN_SANE:
        die("The set of dishes to keep is implausibly small - deletion stopped.")
    keep = set(keep)
    extra = [d for d in root.iterdir()
             if d.is_dir() and d.name.startswith("dish_") and d.name not in keep]
    size = sum(dir_size(d) for d in extra)
    if dry:
        print(f"      (dry run) would delete {len(extra)} folders ({human(size)})")
        return
    for d in extra:
        rmtree(d)
    print(f"      {len(extra)} folders deleted, {human(size)} freed")


# ----------------------------------------------------------------- step 7
def verify(out, ann, n5k, keep, splits, avail):
    print("[7/7] Checking the result")
    root = n5k / "imagery" / "realsense_overhead"
    local = {d.name for d in root.iterdir() if d.is_dir()} if root.is_dir() else set()
    have = [d for d in keep if is_complete(root, d)]
    no_img = [d for d in keep if d not in have]
    incomplete = [d for d in no_img if d in avail]     # in the bucket, but not complete locally
    leftover = local - set(keep)
    print(f"      dishes with mask: {len(keep)} | with complete local image: {len(have)} | without image: {len(no_img)}")
    print(f"      other dish folders left: {len(leftover)}")
    for s in ("train", "test"):
        tot = sum(1 for d in keep if splits[d] == s)
        got = sum(1 for d in have if splits[d] == s)
        print(f"      {s}: {got}/{tot} with image")
    if no_img:
        print(f"      without image (first 5): {no_img[:5]}  -> full list in subset_manifest.csv")

    # size check mask vs. RGB image (only if Pillow is installed)
    try:
        from PIL import Image
        sample = random.Random(0).sample(have, min(20, len(have))) if have else []
        bad = 0
        for d in sample:
            rgb = root / d / "rgb.png"
            m = Image.open(ann / "data" / "masks" / f"{d}.png").size
            i = Image.open(rgb).size
            if m != i:
                bad += 1
                print(f"      SIZE MISMATCH {d}: mask {m} vs. image {i}")
        if sample:
            print(f"      size check mask/image: {len(sample) - bad}/{len(sample)} identical")
    except ImportError:
        print("      (Pillow not installed - size check skipped)")

    manifest = out / "subset_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "split", "has_mask", "in_bucket_overhead", "local_image_dir"])
        for d in keep:
            w.writerow([d, splits[d], 1, int(d in avail) if avail is not None else "",
                        f"nutrition5k/imagery/realsense_overhead/{d}" if d in have else ""])
    print(f"      manifest: {manifest}")
    if incomplete:
        print(f"\n      INCOMPLETE: {len(incomplete)} dishes from the bucket are missing locally "
              f"(e.g. {incomplete[:3]}).")
    return not incomplete


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="output folder (default: ./data)")
    ap.add_argument("--dry-run", action="store_true", help="no download, no deletion")
    ap.add_argument("--no-prune", action="store_true", help="keep the dish folders without a mask")
    args = ap.parse_args()

    for tool in ("git", "gsutil"):
        if shutil.which(tool) is None:
            hint = " (pip install gsutil, or the Google Cloud SDK)" if tool == "gsutil" else ""
            die(f"'{tool}' not found{hint}.")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    n5k = out / "nutrition5k"

    ann = get_annotations(out)
    keep, splits = load_keep_set(ann)
    avail = available_dishes()
    need = [d for d in keep if d in avail]
    missing = [d for d in keep if d not in avail]
    print(f"      {len(need)} of {len(keep)} dishes with mask have an overhead image in the bucket, "
          f"{len(missing)} do not")

    download(n5k, need, args.dry_run)
    filter_metadata(n5k, keep, args.dry_run)
    prune(out, n5k, keep, args.no_prune, args.dry_run)
    if args.dry_run:
        print("[7/7] check skipped (dry run)")
        print("\nDry run done - nothing was downloaded or deleted.")
        return
    ok = verify(out, ann, n5k, keep, splits, avail)
    if not ok:
        die("Download incomplete - just start the script again, it continues where it stopped.")
    print("\nDone - everything is complete.")


if __name__ == "__main__":
    main()
