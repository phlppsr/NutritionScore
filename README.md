# NutritionScore

**Weighing the Ingredients: Ingredient-Level Gram Estimation for Nutrient Prediction from Overhead Food Images**

Final project for **CAP 5410 – Advanced Computer Vision**, Florida Polytechnic University (Fall 2026), project type A.
Authors: Philipp Schäfer, Johannes Böhme.

The network estimates the weight in grams of every ingredient on an overhead image of a dish (Nutrition5k), and the
nutrients follow from a table of nutrients per gram, like weighing each ingredient on a kitchen scale. Ingredient masks
come from Hand et al. (2026). The full description, all results and the discussion are in the report (`report/`).

## Main results (test split, 154 dishes, mean PMAE in %, lower is better)

| Model | Description | Seeds | Mean PMAE |
|---|---|---|---|
| B1 | whole image (baseline) | 3 | 22.29 ± 0.75 |
| B2 | one cutout per ingredient (baseline) | 1 | 28.13 |
| M1 | mask pooling on the whole-image feature map | 3 | 27.66 ± 0.27 |
| M3 | grams per ingredient × nutrient table, with mask area | 3 | 23.71 ± 0.46 |
| **M3-R** | **M3 + residual head (final model)** | 3 | **22.11 ± 0.82** |
| M4 / M4-GT | M3-R + height from estimated / measured depth | 1 | 21.55 / 21.45 |
| M3-R (SAM) | M3-R with automatic SAM masks instead of human masks | 3 | 51.64 ± 0.43 |

All models and the paired bootstrap comparisons: `results/aggregate/summary.md`.

## Repository structure

```
configs/          one YAML config per model (b1, b1s, b2, m1, m1ng, m2, m2nodish, m3, m3r, m4, m4gt) + class vocabulary
src/              data loading, models, losses, metrics, training (train.py) and evaluation (evaluate.py)
  data/           dataset, masks, nutrient table, crop, depth (Depth Anything V2) and height features
  models/         backbone, mask pooling, heads, GramNet
scripts/          data download, container filter, splits, SAM masks, result aggregation
analysis/         oracle, depth validation, overlay check, SAM report, qualitative figure
features/         precomputed height features (heights_da2.csv, heights_rs.csv) and SAM masks (features/sam/)
splits/           train / val / test dish IDs (777 / 86 / 154)
exclude-labels/   dishes removed by the container filter (bowls, cups, ...)
results/          config, training log, metrics and per-dish predictions of every run (no weights)
weights/          trained weights for the demo (not in git, see Trained weights)
demo/             demo notebook (our presentation) and its helper code
report/           LaTeX source of the report (IEEE template)
tests/            sanity checks
docs/             plan and results of the SAM test
```

## Requirements

- Python 3.10 or newer, Git
- A CUDA GPU for training (we used NVIDIA T4 GPUs on Kaggle, about 1–2 h per run). Evaluation also runs on CPU.

```bash
git clone https://github.com/phlppsr/NutritionScore.git
cd NutritionScore
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt  # for a CUDA build install torch/torchvision first, see pytorch.org
```

Only needed for single steps:

| Step | Extra package |
|---|---|
| Depth maps for M4 (`src/data/depth.py`) | `pip install transformers` |
| SAM masks (`scripts/sam_masks.py`) | `pip install git+https://github.com/facebookresearch/segment-anything.git` and the ViT-H checkpoint `sam_vit_h_4b8939.pth` |
| Figures (`analysis/`) and the demo | `pip install matplotlib notebook` |

## Data

The data is **not** part of this repository (folder `data/` is git-ignored). Both sources are CC BY 4.0.

1. **Nutrition5k** (Thames et al., CVPR 2021), overhead RGB-D images and dish metadata from the Google Cloud bucket `nutrition5k_dataset` (needs `gsutil`).
2. **Ingredient masks** of Hand et al. (2026): https://github.com/liamhand/ingredient-level-nutrition-regression

One script downloads both, but only the 1,056 dishes that have masks:

```bash
python scripts/download_data.py --out data                                         # ~ 1,000 dishes, RGB + depth
python scripts/container_filter.py apply --data data --excluded exclude-labels/excluded.csv
```

The splits in `splits/` are already part of the repository (`scripts/make_splits.py` recreates them).

## Trained weights

The weights (about 180 MB each) are too large for the repository and Canvas. Download them here:
**https://github.com/phlppsr/NutritionScore/releases/tag/v1.0**

| Model | File |
|---|---|
| B1, seed 42 (baseline) | [`b1_seed42_best.pt`](https://github.com/phlppsr/NutritionScore/releases/download/v1.0/b1_seed42_best.pt) |
| M3-R, seed 42 (final model) | [`m3r_seed42_best.pt`](https://github.com/phlppsr/NutritionScore/releases/download/v1.0/m3r_seed42_best.pt) |

Put both files into the folder `weights/`. The matching configs are already in `results/<model>/seed42/config.yaml`.

## Demo (presentation)

`demo/demo.ipynb` is our presentation: a short introduction (problem, related work, approach, setup), the trained
models running live on test dishes (human masks and automatic SAM masks), the results and the conclusions.
The helper code is in `demo/demo_utils.py`. It runs on the CPU (a few seconds per dish).

Needed: the data (see *Data*), the two weight files in `weights/` (see *Trained weights*) and Jupyter:

```bash
pip install notebook matplotlib
cd demo
jupyter notebook demo.ipynb          # then: Kernel -> Restart & Run All
```

## Running

All commands are run from the repository root.

**Evaluate the trained weights** (writes `eval_per_dish.csv` and `metrics.json` into the run folder). The evaluation
expects a run folder with `config.yaml` and `best.pt`, so copy them there first:

```bash
mkdir -p outputs/m3r/seed42
cp results/m3r/seed42/config.yaml outputs/m3r/seed42/
cp weights/m3r_seed42_best.pt outputs/m3r/seed42/best.pt
python -m src.evaluate --run outputs/m3r/seed42                              # human masks
python -m src.evaluate --run outputs/m3r/seed42 --mask-dir features/sam      # automatic SAM masks
python -m src.evaluate --run outputs/b1/seed42
```

**Train a model** (all settings are in the config; the output goes to `outputs/<model>/seed<seed>/`):

```bash
python -m src.train --config configs/m3r.yaml --seed 42
python -m src.train --config configs/m3r.yaml --overfit 8 --epochs 100      # quick check: overfit 8 dishes
```

**M4 / M4-GT** need the height features. They are already in `features/`; to recompute them:

```bash
python -m src.data.depth                    # Depth Anything V2 -> data/depth_da2/
python -m src.data.heights --source da2     # -> features/heights_da2.csv  (M4)
python -m src.data.heights --source rs      # -> features/heights_rs.csv   (M4-GT, RealSense depth)
```

**SAM masks** (already in `features/sam/`; to recompute them):

```bash
python -m scripts.sam_masks --split test --source sam --checkpoint sam_vit_h_4b8939.pth --out features/sam
```

**Result tables and figures:**

```bash
python -m scripts.aggregate_results --outputs results      # -> results/aggregate/ (tables + paired bootstrap)
python -m analysis.oracle                                  # error of true grams x nutrient table
python analysis/qualitative_examples.py                    # report/figures/qualitative.pdf
```

**Tests** (matching of the SAM masks):

```bash
python -m unittest tests.test_sam_masks
```

## Report

The LaTeX source is in `report/` (IEEE conference template). Compile `report/main.tex` with pdflatex and bibtex, or
upload the folder to Overleaf.

## References

- Thames et al., *Nutrition5k: Towards Automatic Nutritional Understanding of Generic Food*, CVPR 2021
- Hand et al., *Effect of segmentation granularity on nutrient prediction from real-world food images*, Frontiers in Nutrition, 2026
- Yang et al., *Depth Anything V2*, NeurIPS 2024
- Kirillov et al., *Segment Anything*, ICCV 2023

The full list is in the report.

## License

Code: MIT. The datasets keep their own licenses (CC BY 4.0).
