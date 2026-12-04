#!/usr/bin/env python3
"""Removes dishes served in bowls, cups and other containers, where the food is hidden.

Two steps:
  1) survey  computes a simple height measure per dish from the depth map, writes preview images
             (RGB + height map) and a web page <data>/container_survey/review.html.
             On the page, click the dishes to remove (sorted by height, so containers come first),
             then "Export" downloads excluded.csv.
  2) apply   reads excluded.csv and writes <data>/subset_filtered.csv
             (subset_manifest.csv + columns container_excluded and keep).
             No image files are deleted; the rest of the code only uses rows with keep == 1.

Usage (from the repo root):
  python scripts/container_filter.py survey --data data
  python scripts/container_filter.py apply --data data --excluded exclude-labels/excluded.csv
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

THUMB_W, THUMB_H = 224, 168
DEPTH_CLIP = 2000          # height map preview: 0 .. 20 cm above the table (unit: 1e-4 m)
UNITS_PER_MM = 10.0        # Nutrition5k README: 10,000 units = 1 m  ->  10 units = 1 mm


def die(msg):
    print(f"\nERROR: {msg}", file=sys.stderr)
    sys.exit(1)


# ------------------------------------------------------------------ survey
def read_depth(path):
    return np.asarray(Image.open(path)).astype(np.float32)


def border_mode(d, w=20):
    """Most frequent depth value along the image border = estimate of the table depth."""
    strip = np.concatenate([d[:w].ravel(), d[-w:].ravel(), d[:, :w].ravel(), d[:, -w:].ravel()])
    strip = strip[strip > 0]
    if strip.size == 0:
        return float("nan")
    hist = np.bincount((strip // 20).astype(np.int64))      # bins of 20 units = 2 mm
    return float(hist.argmax() * 20 + 10)


def load_dishes(data):
    manifest = data / "subset_manifest.csv"
    root = data / "nutrition5k" / "imagery" / "realsense_overhead"
    if not manifest.exists():
        die(f"{manifest} is missing - run download_data.py first.")
    dishes = []
    with open(manifest, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("local_image_dir"):
                d = root / r["dish_id"]
                if (d / "rgb.png").is_file() and (d / "depth_raw.png").is_file():
                    dishes.append((r["dish_id"], r["split"], d))
    if not dishes:
        die("No dishes with an image found.")
    return dishes


def survey(data):
    dishes = load_dishes(data)
    out = data / "container_survey"
    (out / "thumbs").mkdir(parents=True, exist_ok=True)
    print(f"Pass 1/2: reading the depth maps ({len(dishes)} dishes)")
    feats = {}
    small = {}
    for i, (dish, split, d) in enumerate(dishes, 1):
        depth = read_depth(d / "depth_raw.png")
        valid = depth > 0
        feats[dish] = dict(
            dish_id=dish, split=split, table_border=border_mode(depth),
            p1=float(np.percentile(depth[valid], 1)) if valid.any() else float("nan"),
            valid_frac=float(valid.mean()),
        )
        small[dish] = depth[::4, ::4].copy()
        if i % 100 == 0:
            print(f"  {i}/{len(dishes)}")

    modes = np.array([f["table_border"] for f in feats.values()])
    modes = modes[~np.isnan(modes)]
    table = float(np.median(modes))
    q1, q3 = np.percentile(modes, [25, 75])
    print(f"\nTable depth (median of the border values): {table:.0f} units = {table / UNITS_PER_MM:.0f} mm")
    print(f"Spread of the border values (IQR): {(q3 - q1) / UNITS_PER_MM:.1f} mm  "
          f"-> {'camera height looks fixed' if (q3 - q1) / UNITS_PER_MM < 10 else 'WARNING: border values vary, read the height measure with care'}")

    for f in feats.values():
        f["h_max_mm"] = (table - f["p1"]) / UNITS_PER_MM if not np.isnan(f["p1"]) else float("nan")

    print("Pass 2/2: preview images")
    for i, (dish, split, d) in enumerate(dishes, 1):
        rgb = Image.open(d / "rgb.png").convert("RGB").resize((THUMB_W, THUMB_H))
        h = np.clip(table - small[dish], 0, DEPTH_CLIP)
        h[small[dish] <= 0] = 0
        dep = Image.fromarray((h / DEPTH_CLIP * 255).astype(np.uint8)).resize((THUMB_W, THUMB_H)).convert("RGB")
        card = Image.new("RGB", (2 * THUMB_W, THUMB_H))
        card.paste(rgb, (0, 0))
        card.paste(dep, (THUMB_W, 0))
        card.save(out / "thumbs" / f"{dish}.jpg", quality=80)
        if i % 200 == 0:
            print(f"  {i}/{len(dishes)}")

    rows = sorted(feats.values(), key=lambda r: -(r["h_max_mm"] if not np.isnan(r["h_max_mm"]) else -1e9))
    with open(out / "container_features.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["dish_id", "split", "table_border", "p1", "valid_frac", "h_max_mm"])
        for r in rows:
            w.writerow([r["dish_id"], r["split"], r["table_border"], r["p1"],
                        round(r["valid_frac"], 4), round(r["h_max_mm"], 1)])

    cards = [{"id": r["dish_id"], "split": r["split"],
              "h": None if np.isnan(r["h_max_mm"]) else round(r["h_max_mm"])} for r in rows]
    (out / "review.html").write_text(HTML.replace("__DATA__", json.dumps(cards)), encoding="utf-8")
    print(f"\nDone. Open in the browser:\n  {out / 'review.html'}")
    print("Click the containers, then 'Export', and move excluded.csv to")
    print(f"  {out}")


# ------------------------------------------------------------------ apply
def apply(data, excluded_path):
    manifest = data / "subset_manifest.csv"
    excluded_path = Path(excluded_path) if excluded_path else data / "container_survey" / "excluded.csv"
    if not manifest.exists():
        die(f"{manifest} is missing.")
    if not excluded_path.exists():
        die(f"{excluded_path} is missing - press 'Export' in review.html and move the file there.")
    with open(excluded_path, newline="", encoding="utf-8") as f:
        excl = {ln[0].strip() for ln in csv.reader(f)
                if ln and ln[0].strip().startswith("dish_") and ln[0].strip() != "dish_id"}
    with open(manifest, newline="", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        rows = list(rdr)
        fields = list(rdr.fieldnames)
    ids = {r["dish_id"] for r in rows}
    unknown = excl - ids
    if unknown:
        print(f"WARNING: {len(unknown)} IDs in excluded.csv are not in the manifest, e.g. {sorted(unknown)[:3]}")
    fields = [c for c in fields if c not in ("container_excluded", "keep")] + ["container_excluded", "keep"]
    counts = {}
    for r in rows:
        r["container_excluded"] = int(r["dish_id"] in excl)
        r["keep"] = int(bool(r.get("local_image_dir")) and not r["container_excluded"])
        c = counts.setdefault(r["split"], dict(total=0, with_image=0, excluded=0, keep=0))
        c["total"] += 1
        c["with_image"] += int(bool(r.get("local_image_dir")))
        c["excluded"] += r["container_excluded"]
        c["keep"] += r["keep"]
    out = data / "subset_filtered.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f"Written: {out}")
    for s, c in sorted(counts.items()):
        print(f"  {s:5s} total {c['total']:4d} | with image {c['with_image']:4d} | "
              f"excluded {c['excluded']:3d} | keep {c['keep']:4d}")
    print(f"  keep in total: {sum(c['keep'] for c in counts.values())}")


# ------------------------------------------------------------------ HTML
HTML = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Container review</title>
<style>
:root{--bg:#fafaf7;--fg:#1d1d1b;--mut:#6b6b66;--card:#fff;--line:#d9d8d2;--acc:#c0392b}
@media(prefers-color-scheme:dark){:root{--bg:#161615;--fg:#ecebe6;--mut:#9a9992;--card:#222220;--line:#3a3a37;--acc:#ff6b5b}}
body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.4 system-ui,sans-serif}
header{position:sticky;top:0;z-index:5;background:var(--bg);border-bottom:1px solid var(--line);padding:10px 16px;display:flex;gap:12px;align-items:center;flex-wrap:wrap}
header b{font-size:16px} .mut{color:var(--mut)}
button{font:inherit;padding:6px 12px;border:1px solid var(--line);background:var(--card);color:var(--fg);border-radius:6px;cursor:pointer}
button:hover{border-color:var(--fg)}
#grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:12px;padding:16px}
.card{background:var(--card);border:2px solid var(--line);border-radius:8px;overflow:hidden;cursor:pointer;user-select:none}
.card img{display:block;width:100%;height:auto}
.card .meta{display:flex;justify-content:space-between;padding:6px 10px;font-size:13px}
.card.on{border-color:var(--acc)} .card.on .meta{background:var(--acc);color:#fff}
.hide{display:none}
@media(max-width:520px){#grid{grid-template-columns:1fr;padding:12px 16px}}
</style></head><body>
<header>
  <b>Container review</b>
  <span id="cnt" class="mut"></span>
  <button id="only">Marked only</button>
  <button id="exp">Export excluded.csv</button>
  <span class="mut">click = exclude · left RGB, right height above table · sorted by height ↓</span>
</header>
<div id="grid"></div>
<script>
const DATA = __DATA__;
const KEY = "excl_v1";
let marked = new Set();
try { marked = new Set(JSON.parse(localStorage.getItem(KEY) || "[]")); } catch (e) {}
function save() { try { localStorage.setItem(KEY, JSON.stringify([...marked])); } catch (e) {} }
const grid = document.getElementById("grid"), cnt = document.getElementById("cnt");
let onlyMarked = false;
function refresh() {
  cnt.textContent = marked.size + " of " + DATA.length + " marked";
  for (const el of grid.children) {
    const on = marked.has(el.dataset.id);
    el.classList.toggle("on", on);
    el.classList.toggle("hide", onlyMarked && !on);
  }
}
DATA.forEach((d, i) => {
  const el = document.createElement("div");
  el.className = "card"; el.dataset.id = d.id;
  el.innerHTML = '<img loading="lazy" alt="' + d.id + '" src="thumbs/' + d.id + '.jpg">' +
    '<div class="meta"><span>#' + (i + 1) + ' · ' + d.id + ' · ' + d.split + '</span><span>' +
    (d.h === null ? "–" : d.h + " mm") + '</span></div>';
  el.onclick = () => { marked.has(d.id) ? marked.delete(d.id) : marked.add(d.id); save(); refresh(); };
  grid.appendChild(el);
});
document.getElementById("only").onclick = e => {
  onlyMarked = !onlyMarked; e.target.textContent = onlyMarked ? "Show all" : "Marked only"; refresh();
};
document.getElementById("exp").onclick = () => {
  const ids = DATA.map(d => d.id).filter(id => marked.has(id));
  const blob = new Blob(["dish_id\n" + ids.join("\n") + "\n"], {type: "text/csv"});
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "excluded.csv"; a.click();
};
refresh();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("survey", help="height measure, preview images and review.html")
    s.add_argument("--data", default="data", help="folder with the data from download_data.py")
    a = sub.add_parser("apply", help="apply excluded.csv -> subset_filtered.csv")
    a.add_argument("--data", default="data")
    a.add_argument("--excluded", help="path to excluded.csv (default: <data>/container_survey/excluded.csv)")
    args = ap.parse_args()
    data = Path(args.data).resolve()
    if args.cmd == "survey":
        survey(data)
    else:
        apply(data, args.excluded)


if __name__ == "__main__":
    main()
