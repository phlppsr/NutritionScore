# NutritionScore

Ingredient-level nutrition estimation from overhead food images (Nutrition5k) using **mask pooling** and **explicit portion estimation**.

Final project for **CAP 5410 – Advanced Computer Vision**, Florida Polytechnic University (Fall 2026). Project type: Extension.

## Idea

Hand et al. (2026) estimate nutrients per ingredient from cropped ingredient images, but this performs worse than plain whole-image regression: crops lose context and scale, and per-ingredient errors add up.

We make two changes:

- **Contribution A – Mask Pooling:** Instead of cropping, extract ingredient features by masked average pooling on the feature map of the *whole* image (plus a global context vector).
- **Contribution B – Explicit portion estimation:** Predict **grams per ingredient** from geometry features (mask area, relative height from monocular depth) and convert to nutrients via a per-gram lookup table.

## Experiments

| ID | Description |
|---|---|
| B1 | Direct regression on the whole image (baseline) |
| B1-s | B1 with scale-preserving augmentation |
| B2 | Ingredient crops (baseline) |
| M1 / M1-ng | Mask pooling with / without global context vector |
| M2 | M1 + grams output + nutrient table |
| M3 | M2 + mask area |
| M4 / M4-GT | M3 + estimated / ground-truth height |
| Oracle | True grams × table (lower error bound of the table) |

All ground-truth masks come from Hand et al. Results (3 seeds, mean ± std, paired bootstrap) will be added here.

## Results

_TODO: add tables once experiments are finished._

## Repository structure

```
configs/    YAML config per experiment
scripts/    data download, depth precomputation, splits, result aggregation
src/        data loading, models, losses, metrics, training, evaluation
analysis/   depth validation, oracle analysis
tests/      sanity checks
```

## Setup

```bash
git clone <repo-url>
cd NutritionScore
python -m venv .venv
source .venv/bin/activate        # Linux / macOS
.venv\Scripts\Activate.ps1       # Windows PowerShell
pip install -r requirements.txt
```

## Data

Data is **not** included in this repository.

1. **Nutrition5k** (CC BY 4.0): metadata, splits and `realsense_overhead` images from the Google Cloud bucket `nutrition5k_dataset` (see `scripts/download_data.py`; requires `git` and `gsutil`).
2. **Ingredient masks** (CC BY 4.0): from the repository of Hand et al., https://github.com/liamhand/ingredient-level-nutrition-regression

Place everything under `data/` (git-ignored).

## Reproduce

_TODO: fill in once the pipeline exists._

```bash
python scripts/download_data.py --out data
python scripts/make_splits.py
python scripts/precompute_depth.py
python src/train.py --config configs/m1.yaml --seed 42
python src/evaluate.py --config configs/m1.yaml --seed 42
python scripts/aggregate_results.py
```

Every run writes `config.yaml`, the git hash, a training log, the best checkpoint and metrics to `outputs/{exp_id}/seed{s}/`.

## References

- Thames et al., *Nutrition5k*, CVPR 2021
- Hand et al., *Effect of segmentation granularity on nutrient prediction from real-world food images*, Frontiers in Nutrition, 2026
- Zhao et al., Frontiers in Nutrition, 2024
- Yang et al., *Depth Anything V2*, 2024

## Authors

_TODO: add team members._

## License

Code: MIT. Datasets keep their own licenses (CC BY 4.0).
