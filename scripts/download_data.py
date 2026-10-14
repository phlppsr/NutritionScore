#!/usr/bin/env python3
"""
CAP 5410 - Datensatz-Setup: Hand-Annotationen + Nutrition5k (nur der passende Teil).

Was das Skript macht
  1. Klont die Annotationen von Hand et al. (Masken, CSVs) nach <out>/hand_annotations
  2. Liest daraus die 1056 Dish-IDs mit Maske
  3. Fragt den Nutrition5k-Bucket ab, fuer welche davon ein Overhead-Bild existiert
  4. Laedt NUR diese Gerichte (RGB + Tiefe) + metadata/ + dish_ids/splits/
  5. Filtert die Metadaten- und Split-Dateien auf die 1056 IDs
  6. Loescht alle uebrigen dish_*-Ordner in imagery/realsense_overhead/ (Ueberschuss)
  7. Prueft das Ergebnis und schreibt <out>/subset_manifest.csv

Voraussetzungen: Python >= 3.8, git, gsutil (pip install gsutil  ODER Google Cloud SDK).
Optional: Pillow (fuer den Groessencheck Maske vs. Bild).

Aufruf
  python download_data.py                # alles, Ausgabe nach ./data
  python download_data.py --dry-run      # nur planen: nichts laden, nichts loeschen
  python download_data.py --out /pfad    # anderer Zielordner
  python download_data.py --no-prune     # Ueberschuss behalten
Das Skript ist wiederholbar (bereits geladene Dateien werden uebersprungen).
"""
import argparse
import csv
import os
import random
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_URL = "https://github.com/liamhand/ingredient-level-nutrition-regression"
BUCKET = "gs://nutrition5k_dataset/nutrition5k_dataset"
EXPECTED_DISHES = 1056      # laut Hand et al. README
MIN_SANE = 1000             # darunter wird nichts geloescht / abgebrochen


# ----------------------------------------------------------------- helpers
def die(msg):
    print(f"\nFEHLER: {msg}", file=sys.stderr)
    sys.exit(1)


def rmtree(path):
    """rmtree, das auch unter Windows (read-only .git-Dateien) klappt."""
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
        die(f"'gsutil ls {url}' fehlgeschlagen:\n{r.stderr.strip()}")
    return [ln.strip() for ln in r.stdout.splitlines() if ln.strip()]


def gsutil_cp(sources, dest, batch=50):
    """gsutil -m cp -r -n  <sources...> <dest>  in Batches.
    -n: vorhandene Dateien ueberspringen => wiederaufnehmbar.
    Batches statt 'cp -I': -I hat unter Windows nur die ersten 2 Quellen verarbeitet,
    und 50 URLs pro Aufruf bleiben sicher unter dem Windows-Limit fuer Kommandozeilen."""
    dest.mkdir(parents=True, exist_ok=True)
    sources = list(sources)
    n_batches = max(1, -(-len(sources) // batch))
    for i in range(0, len(sources), batch):
        if n_batches > 1:
            print(f"      Batch {i // batch + 1}/{n_batches}")
        r = subprocess.run(["gsutil", "-m", "cp", "-r", "-n",
                            *sources[i:i + batch], str(dest) + os.sep])
        if r.returncode != 0:
            print(f"  WARNUNG: gsutil cp endete mit Code {r.returncode} "
                  f"(wird unten durch die Pruefung abgefangen)")


# Dateien, die ein Gericht-Ordner mindestens haben muss (aus dem echten Bucket-Log bekannt)
REQUIRED_FILES = ("rgb.png", "depth_raw.png")


def is_complete(root, dish):
    return all((root / dish / f).is_file() for f in REQUIRED_FILES)


# ----------------------------------------------------------------- step 1
def get_annotations(out):
    ann = out / "hand_annotations"
    if (ann / "data" / "dish_nutrition.csv").exists():
        print(f"[1/7] Annotationen schon vorhanden: {ann}")
        return ann
    print(f"[1/7] Klone Annotationen von {REPO_URL}")
    tmp = out / ".clone_tmp"
    if tmp.exists():
        rmtree(tmp)
    env = dict(os.environ, GIT_LFS_SKIP_SMUDGE="1")
    r = subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(tmp)], env=env)
    if r.returncode != 0:
        die("git clone fehlgeschlagen.")
    commit = subprocess.run(["git", "-C", str(tmp), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    rmtree(tmp / ".git")
    tmp.rename(ann)
    (ann / "COMMIT.txt").write_text(commit + "\n")
    print(f"      Commit {commit[:10]} gespeichert (Reproduzierbarkeit).")
    return ann


# ----------------------------------------------------------------- step 2
def load_keep_set(ann):
    csv_path = ann / "data" / "dish_nutrition.csv"
    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    with_nutrition = {r["dish_id"]: r["split"] for r in rows}
    masks = {p.stem for p in (ann / "data" / "masks").glob("dish_*.png")}
    keep = sorted(set(with_nutrition) & masks)
    print(f"[2/7] Dish-IDs: {len(with_nutrition)} in dish_nutrition.csv, "
          f"{len(masks)} Masken, {len(keep)} mit beidem")
    if set(with_nutrition) != masks:
        print(f"      Hinweis: {len(set(with_nutrition) ^ masks)} IDs nur in einer der beiden Quellen")
    if len(keep) < MIN_SANE:
        die(f"Nur {len(keep)} IDs gefunden (erwartet ~{EXPECTED_DISHES}). "
            "Annotationen kaputt/anders aufgebaut - breche ab, bevor etwas geloescht wird.")
    return keep, {d: with_nutrition[d] for d in keep}


# ----------------------------------------------------------------- step 3
def available_dishes():
    print("[3/7] Frage Bucket ab: welche Gerichte haben ein Overhead-Bild?")
    lines = gsutil_ls(f"{BUCKET}/imagery/realsense_overhead/")
    avail = {ln.rstrip("/").split("/")[-1] for ln in lines if ln.endswith("/")}
    avail = {a for a in avail if a.startswith("dish_")}
    print(f"      {len(avail)} Gerichte mit Overhead-Ordner im Bucket")
    return avail


# ----------------------------------------------------------------- step 4
def download(n5k, need, dry):
    print(f"[4/7] Download nach {n5k}")
    if dry:
        print(f"      (dry-run) wuerde metadata/, dish_ids/splits/ und {len(need)} Gericht-Ordner laden")
        return
    print("      - metadata/")
    gsutil_cp([f"{BUCKET}/metadata"], n5k)
    print("      - dish_ids/splits/")
    gsutil_cp([f"{BUCKET}/dish_ids/splits"], n5k / "dish_ids")
    print(f"      - {len(need)} Gericht-Ordner (RGB + Tiefe), das dauert eine Weile ...")
    root = n5k / "imagery" / "realsense_overhead"

    def urls(ds):
        return [f"{BUCKET}/imagery/realsense_overhead/{d}" for d in ds]

    gsutil_cp(urls(need), root)

    # Pruefung + Nachlade-Runden fuer Luecken (hoert auf, sobald eine Runde nichts mehr bringt)
    miss = [d for d in need if not is_complete(root, d)]
    rounds = 0
    while miss and rounds < 5:
        rounds += 1
        print(f"      {len(miss)} Gerichte unvollstaendig, Nachlade-Runde {rounds}")
        gsutil_cp(urls(miss), root)
        still = [d for d in miss if not is_complete(root, d)]
        if len(still) == len(miss):
            miss = still
            break
        miss = still
    if miss:
        print(f"      WARNUNG: {len(miss)} Gerichte konnten nicht vollstaendig geladen werden, "
              f"z. B. {miss[:3]}")


# ----------------------------------------------------------------- step 5
def filter_text_file(path, keep):
    """Behaelt Zeilen, deren erstes Feld keine dish_-ID ist oder in keep liegt."""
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
    print("[5/7] Filtere Metadaten- und Split-Dateien auf die Annotations-IDs")
    keep = set(keep)
    files = []
    # Nur Dish-Metadaten und Split-Listen filtern; die Zutatentabelle (ingredients_metadata.csv)
    # enthaelt keine Dish-Zeilen und bleibt unangetastet.
    for sub, pattern in (("metadata", "dish_metadata*.csv"), ("dish_ids/splits", "*.txt")):
        d = n5k / sub
        if d.is_dir():
            files += sorted(d.glob(pattern))
    if not files:
        print("      keine Dateien gefunden (dry-run oder Download fehlgeschlagen)")
        return
    for p in files:
        if dry:
            print(f"      (dry-run) {p.name}")
            continue
        kept, dropped = filter_text_file(p, keep)
        if kept == 0:
            p.unlink()
            print(f"      {p.name}: keine Annotations-IDs enthalten -> Datei geloescht")
        else:
            print(f"      {p.name}: {kept} Zeilen behalten, {dropped} entfernt")


# ----------------------------------------------------------------- step 6
def prune(out, n5k, keep, no_prune, dry):
    root = n5k / "imagery" / "realsense_overhead"
    print("[6/7] Ueberschuss loeschen")
    if no_prune:
        print("      uebersprungen (--no-prune)")
        return
    if not root.is_dir():
        print("      Ordner existiert nicht, nichts zu tun")
        return
    # Sicherheitsgurte: nur innerhalb von <out>, nur dish_*-Ordner, keep-Menge plausibel
    if out.resolve() not in root.resolve().parents:
        die("Prune-Pfad liegt ausserhalb des Zielordners - abgebrochen.")
    if len(keep) < MIN_SANE:
        die("keep-Menge unplausibel klein - Loeschen abgebrochen.")
    keep = set(keep)
    extra = [d for d in root.iterdir()
             if d.is_dir() and d.name.startswith("dish_") and d.name not in keep]
    size = sum(dir_size(d) for d in extra)
    if dry:
        print(f"      (dry-run) wuerde {len(extra)} Ordner loeschen ({human(size)})")
        return
    for d in extra:
        rmtree(d)
    print(f"      {len(extra)} Ordner geloescht, {human(size)} frei")


# ----------------------------------------------------------------- step 7
def verify(out, ann, n5k, keep, splits, avail):
    print("[7/7] Pruefung")
    root = n5k / "imagery" / "realsense_overhead"
    local = {d.name for d in root.iterdir() if d.is_dir()} if root.is_dir() else set()
    have = [d for d in keep if is_complete(root, d)]
    no_img = [d for d in keep if d not in have]
    incomplete = [d for d in no_img if d in avail]     # im Bucket vorhanden, lokal aber nicht komplett
    leftover = local - set(keep)
    print(f"      Masken-IDs: {len(keep)} | davon mit vollstaendigem lokalem Bild: {len(have)} | ohne Bild: {len(no_img)}")
    print(f"      Ueberschuss-Ordner uebrig: {len(leftover)}")
    for s in ("train", "test"):
        tot = sum(1 for d in keep if splits[d] == s)
        got = sum(1 for d in have if splits[d] == s)
        print(f"      {s}: {got}/{tot} mit Bild")
    if no_img:
        print(f"      Ohne Bild (erste 5): {no_img[:5]}  -> Liste in subset_manifest.csv")

    # Groessencheck Maske vs. RGB (nur wenn Pillow da ist)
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
                print(f"      GROESSE ABWEICHEND {d}: Maske {m} vs. Bild {i}")
        if sample:
            print(f"      Groessencheck Maske/Bild: {len(sample) - bad}/{len(sample)} identisch")
    except ImportError:
        print("      (Pillow fehlt - Groessencheck uebersprungen)")

    manifest = out / "subset_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "split", "has_mask", "in_bucket_overhead", "local_image_dir"])
        for d in keep:
            w.writerow([d, splits[d], 1, int(d in avail) if avail is not None else "",
                        f"nutrition5k/imagery/realsense_overhead/{d}" if d in have else ""])
    print(f"      Manifest: {manifest}")
    if incomplete:
        print(f"\n      UNVOLLSTAENDIG: {len(incomplete)} Gerichte aus dem Bucket fehlen lokal "
              f"(z. B. {incomplete[:3]}).")
    return not incomplete


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data", help="Zielordner (Standard: ./data)")
    ap.add_argument("--dry-run", action="store_true", help="nichts laden, nichts loeschen")
    ap.add_argument("--no-prune", action="store_true", help="Ueberschuss nicht loeschen")
    args = ap.parse_args()

    for tool in ("git", "gsutil"):
        if shutil.which(tool) is None:
            hint = " (pip install gsutil  oder Google Cloud SDK)" if tool == "gsutil" else ""
            die(f"'{tool}' nicht gefunden{hint}.")

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    n5k = out / "nutrition5k"

    ann = get_annotations(out)
    keep, splits = load_keep_set(ann)
    avail = available_dishes()
    need = [d for d in keep if d in avail]
    missing = [d for d in keep if d not in avail]
    print(f"      Von {len(keep)} Masken-IDs haben {len(need)} ein Overhead-Bild im Bucket, "
          f"{len(missing)} nicht")

    download(n5k, need, args.dry_run)
    filter_metadata(n5k, keep, args.dry_run)
    prune(out, n5k, keep, args.no_prune, args.dry_run)
    if args.dry_run:
        print("[7/7] Pruefung uebersprungen (dry-run)")
        print("\nDry-run fertig - es wurde nichts geladen oder geloescht.")
        return
    ok = verify(out, ann, n5k, keep, splits, avail)
    if not ok:
        die("Download unvollstaendig - Skript einfach nochmal starten, es macht dort weiter.")
    print("\nFertig - alles vollstaendig.")


if __name__ == "__main__":
    main()
