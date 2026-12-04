"""Evaluation metrics (numpy only, no torch): MAE, PMAE, mean PMAE.

Convention: pred and gt are arrays of shape [N, 5], N = number of dishes,
columns always in this order: mass, calories, fat, carb, protein.
"""

import numpy as np

NUTRIENT_NAMES = ["mass", "calories", "fat", "carb", "protein"]


def mae_per_nutrient(pred, gt):
    """Mean absolute error per nutrient. pred, gt: [N, 5] -> returns [5]."""
    abs_err = np.abs(pred - gt)
    mae = abs_err.mean(axis=0)
    return mae


def pmae_per_nutrient(pred, gt):
    """Percentage MAE per nutrient, in percent: MAE / mean(gt) * 100. -> [5]"""
    mae = mae_per_nutrient(pred, gt)
    mean_gt = gt.mean(axis=0)
    return mae / mean_gt * 100


def mean_pmae(pred, gt):
    """Mean of the 5 PMAE values -> single float."""
    pmae = pmae_per_nutrient(pred, gt)
    return pmae.mean()


def compute_metrics(pred, gt):
    """All metrics in one dict (written to metrics.json): mae_<nutrient>, pmae_<nutrient>, mean_pmae.
    Every value is a Python float, because numpy float32 breaks json.dump."""
    mae = mae_per_nutrient(pred, gt)
    pmae = pmae_per_nutrient(pred, gt)
    avg_pmae = mean_pmae(pred, gt)

    metrics = {}
    for i, name in enumerate(NUTRIENT_NAMES):
        metrics["mae_" + name] = float(mae[i])
        metrics["pmae_" + name] = float(pmae[i])
    metrics["mean_pmae"] = float(avg_pmae)

    return metrics



if __name__ == "__main__":
    import json

    gt = np.array([[100, 50], [80, 40], [120, 60]], dtype=np.float32)
    pred = np.array([[90, 55], [88, 30], [118, 62]], dtype=np.float32)

    print("mae:  ", mae_per_nutrient(pred, gt))
    print("pmae: ", pmae_per_nutrient(pred, gt))
    print("mean: ", mean_pmae(pred, gt))


    gt5 = np.array([[300, 400, 20, 40, 30],
                    [150, 200, 10, 20, 15],
                    [450, 600, 30, 60, 45]], dtype=np.float32)
    pred5 = gt5 * 1.1

    metrics = compute_metrics(pred5, gt5)
    print(json.dumps(metrics, indent=2))

    print("perfect:", compute_metrics(gt5, gt5)["mean_pmae"])
