# Results of all trained runs (test split, 154 dishes)

Unpacked from the Kaggle result zips (`outputs/*_results.zip`), one folder per run: `results/<exp_id>/seed<seed>/`
- `config.yaml`        exact config of the run
- `train_log.csv`      loss per epoch
- `metrics.json`       PMAE / MAE per nutrient, mean PMAE, errors by number of masks
- `eval_per_dish.csv`  prediction and ground truth per test dish

**No model weights (`best.pt`) in here.** They are ~180 MB each (over the GitHub file limit) and only exist on Kaggle
(output of the commit versions). Evaluations that need the weights run on Kaggle.

Tables + paired bootstrap for all runs:

    python -m scripts.aggregate_results --outputs results      # -> results/aggregate/summary.md
