"""Result tables for the report: collects every evaluated run, averages over seeds, paired bootstrap.

Reads eval_per_dish.csv (test split) of every run, either from the result zips in outputs/
(as downloaded from Kaggle, e.g. m3r_results.zip) or from unpacked folders outputs/<exp>/seed<seed>/.
If the same run exists twice, the newest file wins.

Writes to outputs/aggregate/:
    runs.csv         one row per run (exp, seed): mean PMAE, PMAE and MAE per nutrient
    summary.csv      one row per model: number of seeds, mean +- std of the mean PMAE, PMAE per nutrient (seed mean)
    complexity.csv   mean PMAE by number of masks (1, 2, 3-4, 5-6, 7+), seed mean
    bias.csv         sum of predictions / sum of ground truth per nutrient (seed mean); < 1 = underestimation
    bootstrap.csv    paired bootstrap of the comparisons in COMPARISONS
    summary.md       the same tables as markdown (to paste into notes / the report)

All numbers are computed from eval_per_dish.csv, so they are consistent with each other
(metrics.json of the runs gives the same mean PMAE).

Paired bootstrap: the 154 test dishes are resampled with replacement (the same dishes for both models).
Statistic = mean PMAE, averaged over the seeds that BOTH models have. -> difference A - B with a 95 % interval.

run from the repo root:   python -m scripts.aggregate_results
"""

import argparse
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NUTRIENTS = ["mass", "calories", "fat", "carb", "protein"]
BINS = [("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-6", 5, 6), ("7+", 7, 1000)]   # as in Hand et al.

# order of the rows in the tables + short description for the markdown
MODELS = {
    "b1": "B1: whole image (Hand preprocessing)",
    "b1s": "B1-s: whole image (our crop)",
    "b2": "B2: one cutout per ingredient",
    "m1": "M1: mask pooling + global vector",
    "m1ng": "M1-ng: M1 without global vector",
    "m2": "M2: grams x table, gram + dish loss",
    "m2nodish": "M2 without dish loss",
    "m3": "M3: M2-nodish + area",
    "m3r": "M3-R: M3 + residual head",
    "m4": "M4: M3-R + height (Depth Anything)",
    "m4gt": "M4-GT: M3-R + height (RealSense)",
    "m1_sam": "M1 with SAM masks",
    "m3_sam": "M3 with SAM masks",
    "m3r_sam": "M3-R with SAM masks and known ingredient classes",
}

# (A, B, what the comparison tests): difference A - B, negative = A is better
COMPARISONS = [
    ("m1", "b2", "mask pooling vs. cutouts"),
    ("m1", "m1ng", "global vector"),
    ("m1", "b1", "M1 vs. whole-image baseline"),
    ("m2nodish", "m2", "dish loss in M2"),
    ("m2nodish", "m1", "explicit grams vs. direct nutrients"),
    ("m3", "m2nodish", "area feature"),
    ("m3", "m1", "M3 vs. M1"),
    ("m3r", "m3", "residual head"),
    ("m4", "m3r", "height from Depth Anything"),
    ("m4gt", "m3r", "height from RealSense"),
    ("m4gt", "m4", "estimated vs. real depth"),
    ("m3r", "b1", "best model vs. B1"),
    ("m3r", "b1s", "best model vs. B1-s"),
    ("b1s", "b1", "crop vs. Hand preprocessing"),
    ("m3r_sam", "m3r", "SAM vs. human masks, M3-R"),
    ("m3r_sam", "b1", "M3-R with SAM vs. whole-image baseline"),
    ("m3_sam", "m3", "SAM vs. human masks, M3"),
    ("m1_sam", "m1", "SAM vs. human masks, M1"),
]

RUN_PATTERN = re.compile(r"(?:^|/)outputs/(?P<exp>[^/]+)/seed(?P<seed>\d+)/eval_per_dish\.csv$")


# ------------------------------------------------------------------ collecting the runs

def collect_runs(outputs_dir):
    """-> dict {(exp, seed): DataFrame of eval_per_dish.csv, index = dish_id, sorted}.
    Looks into every *.zip in outputs_dir and into the unpacked folders. Newest file wins."""
    found = {}   # (exp, seed) -> (mtime, loader)

    def offer(key, mtime, loader):
        if key not in found or mtime > found[key][0]:
            found[key] = (mtime, loader)

    for zip_path in sorted(outputs_dir.glob("*.zip")):
        mtime = zip_path.stat().st_mtime
        with zipfile.ZipFile(zip_path) as z:
            for name in z.namelist():
                match = RUN_PATTERN.search(name)
                if match:
                    key = (match["exp"], int(match["seed"]))
                    offer(key, mtime, lambda zp=zip_path, n=name: _read_csv_from_zip(zp, n))

    for csv_path in outputs_dir.glob("*/seed*/eval_per_dish.csv"):   # unpacked runs (not *_val.csv)
        exp = csv_path.parent.parent.name
        seed = int(csv_path.parent.name.replace("seed", ""))
        offer((exp, seed), csv_path.stat().st_mtime, lambda p=csv_path: pd.read_csv(p))

    runs = {}
    for key, (_, loader) in found.items():
        if {"overfit", "timing", "smoke", "gtcheck"}.intersection(key[0].split("_")):
            continue                                  # test runs, not results
        df = loader()
        runs[key] = df.set_index("dish_id").sort_index()
    return runs


def _read_csv_from_zip(zip_path, name):
    with zipfile.ZipFile(zip_path) as z:
        return pd.read_csv(io.BytesIO(z.read(name)))


# ------------------------------------------------------------------ metrics

def arrays(df):
    """-> pred [5, N], gt [5, N], num_ingr [N]"""
    pred = np.array([df["pred_" + n].to_numpy(dtype=np.float64) for n in NUTRIENTS])
    gt = np.array([df["gt_" + n].to_numpy(dtype=np.float64) for n in NUTRIENTS])
    return pred, gt, df["num_ingr"].to_numpy()


def pmae(pred, gt):
    """PMAE per nutrient in % = MAE / mean of the ground truth = sum |error| / sum gt. -> [5]"""
    return np.abs(pred - gt).sum(axis=1) / gt.sum(axis=1) * 100


def run_table(runs):
    rows = []
    for (exp, seed), df in sorted(runs.items()):
        pred, gt, _ = arrays(df)
        p = pmae(pred, gt)
        row = {"exp": exp, "seed": seed, "n_dishes": len(df), "mean_pmae": p.mean()}
        for k, n in enumerate(NUTRIENTS):
            row["pmae_" + n] = p[k]
        for k, n in enumerate(NUTRIENTS):
            row["mae_" + n] = np.abs(pred[k] - gt[k]).mean()
        rows.append(row)
    return pd.DataFrame(rows)


def ordered_models(exps):
    """Known models in the order of MODELS, unknown ones (new experiments) at the end."""
    known = [m for m in MODELS if m in exps]
    return known + sorted(set(exps) - set(known))


def summary_table(run_df):
    rows = []
    for exp in ordered_models(run_df["exp"].unique()):
        sub = run_df[run_df["exp"] == exp]
        row = {"exp": exp, "seeds": ",".join(str(s) for s in sorted(sub["seed"])), "n_seeds": len(sub),
               "mean_pmae": sub["mean_pmae"].mean(),
               "std_pmae": sub["mean_pmae"].std(ddof=1) if len(sub) > 1 else np.nan}
        for n in NUTRIENTS:
            row["pmae_" + n] = sub["pmae_" + n].mean()
        rows.append(row)
    return pd.DataFrame(rows)


def complexity_table(runs):
    rows = []
    for exp in ordered_models({e for e, _ in runs}):
        per_seed = []
        for (e, seed), df in runs.items():
            if e != exp:
                continue
            pred, gt, num_ingr = arrays(df)
            values = {}
            for name, low, high in BINS:
                sel = (num_ingr >= low) & (num_ingr <= high)
                values[name] = pmae(pred[:, sel], gt[:, sel]).mean() if sel.any() else np.nan
                values["n_" + name] = int(sel.sum())
            per_seed.append(values)
        row = {"exp": exp}
        for name, _, _ in BINS:
            row[name] = np.mean([v[name] for v in per_seed])
        for name, _, _ in BINS:
            row["n_" + name] = per_seed[0]["n_" + name]
        rows.append(row)
    return pd.DataFrame(rows)


def bias_table(runs):
    rows = []
    for exp in ordered_models({e for e, _ in runs}):
        ratios = []
        for (e, seed), df in runs.items():
            if e == exp:
                pred, gt, _ = arrays(df)
                ratios.append(pred.sum(axis=1) / gt.sum(axis=1))
        row = {"exp": exp}
        for k, n in enumerate(NUTRIENTS):
            row[n] = np.mean([r[k] for r in ratios])
        rows.append(row)
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ paired bootstrap

def bootstrap_table(runs, n_boot, rng_seed=0):
    """Paired bootstrap over the dishes for every comparison in COMPARISONS whose models both exist."""
    rng = np.random.default_rng(rng_seed)
    rows = []
    for a, b, meaning in COMPARISONS:
        seeds = sorted({s for e, s in runs if e == a} & {s for e, s in runs if e == b})
        if not seeds:
            continue
        dish_ids = runs[(a, seeds[0])].index
        for s in seeds:                                # all runs must contain the same dishes
            assert runs[(a, s)].index.equals(dish_ids) and runs[(b, s)].index.equals(dish_ids)

        gt = arrays(runs[(a, seeds[0])])[1]            # [5, N]
        err_a = np.stack([np.abs(arrays(runs[(a, s)])[0] - gt) for s in seeds])   # [S, 5, N]
        err_b = np.stack([np.abs(arrays(runs[(b, s)])[0] - gt) for s in seeds])

        def stat(err, idx):
            # mean PMAE of the resampled dishes idx [R, N], averaged over the seeds -> [R]
            num = err[:, :, idx].sum(axis=-1)          # [S, 5, R]
            den = gt[:, idx].sum(axis=-1)              # [5, R]
            return (num / den * 100).mean(axis=(0, 1))

        n = len(dish_ids)
        observed = stat(err_a, np.arange(n)[None]) - stat(err_b, np.arange(n)[None])
        diffs = []
        for start in range(0, n_boot, 1000):          # chunks of 1000 resamples (memory)
            idx = rng.integers(0, n, size=(min(1000, n_boot - start), n))
            diffs.append(stat(err_a, idx) - stat(err_b, idx))
        diffs = np.concatenate(diffs)

        wins = sum(pmae(*arrays(runs[(a, s)])[:2]).mean() < pmae(*arrays(runs[(b, s)])[:2]).mean() for s in seeds)
        rows.append({"a": a, "b": b, "tests": meaning, "seeds": ",".join(map(str, seeds)),
                     "diff": float(observed[0]), "ci_low": np.percentile(diffs, 2.5),
                     "ci_high": np.percentile(diffs, 97.5), "p_a_better": float(np.mean(diffs < 0)),
                     "seed_wins_a": f"{wins}/{len(seeds)}",
                     "significant": bool(np.percentile(diffs, 97.5) < 0 or np.percentile(diffs, 2.5) > 0)})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ markdown

def to_markdown(summary, complexity, bias, boot):
    def fmt(x, nd=2):
        return "" if pd.isna(x) else f"{x:.{nd}f}"

    lines = ["# Results (test split, 154 dishes)", ""]
    lines += ["## Mean PMAE in % (seed mean)", "",
              "| Model | Seeds | Mean | Std | " + " | ".join(NUTRIENTS) + " |",
              "|---|---|---|---|" + "---|" * len(NUTRIENTS)]
    for _, r in summary.iterrows():
        lines.append(f"| {MODELS.get(r.exp, r.exp)} | {r.seeds} | {fmt(r.mean_pmae)} | {fmt(r.std_pmae)} | "
                     + " | ".join(fmt(r['pmae_' + n]) for n in NUTRIENTS) + " |")
    lines += ["", "## Paired bootstrap (difference A - B in percentage points, negative = A better)", "",
              "| A | B | Tests | Seeds | Diff | 95 % CI | Seed wins A | Significant |", "|---|---|---|---|---|---|---|---|"]
    for _, r in boot.iterrows():
        lines.append(f"| {r.a} | {r.b} | {r.tests} | {r.seeds} | {r['diff']:+.2f} | "
                     f"[{r.ci_low:+.2f}; {r.ci_high:+.2f}] | {r.seed_wins_a} | {'yes' if r.significant else 'no'} |")
    names = [b[0] for b in BINS]
    lines += ["", "## Mean PMAE by number of masks (seed mean)", "",
              "| Model | " + " | ".join(f"{b} (n={int(complexity.iloc[0]['n_' + b])})" for b in names) + " |",
              "|---|" + "---|" * len(names)]
    for _, r in complexity.iterrows():
        lines.append(f"| {r.exp} | " + " | ".join(fmt(r[b], 1) for b in names) + " |")
    lines += ["", "## Sum of predictions / sum of ground truth (seed mean, < 1 = underestimation)", "",
              "| Model | " + " | ".join(NUTRIENTS) + " |", "|---|" + "---|" * len(NUTRIENTS)]
    for _, r in bias.iterrows():
        lines.append(f"| {r.exp} | " + " | ".join(fmt(r[n], 3) for n in NUTRIENTS) + " |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--outputs", default=str(ROOT / "outputs"))
    parser.add_argument("--n-boot", type=int, default=10000)
    args = parser.parse_args()

    outputs_dir = Path(args.outputs)
    out_dir = outputs_dir / "aggregate"
    out_dir.mkdir(exist_ok=True)

    runs = collect_runs(outputs_dir)
    print(f"{len(runs)} runs:", ", ".join(f"{e}/{s}" for e, s in sorted(runs)))

    run_df = run_table(runs)
    summary = summary_table(run_df)
    complexity = complexity_table(runs)
    bias = bias_table(runs)
    boot = bootstrap_table(runs, args.n_boot)

    run_df.to_csv(out_dir / "runs.csv", index=False)
    summary.to_csv(out_dir / "summary.csv", index=False)
    complexity.to_csv(out_dir / "complexity.csv", index=False)
    bias.to_csv(out_dir / "bias.csv", index=False)
    boot.to_csv(out_dir / "bootstrap.csv", index=False)
    markdown = to_markdown(summary, complexity, bias, boot)
    (out_dir / "summary.md").write_text(markdown, encoding="utf-8")

    print(markdown)
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
