"""Evaluation of a trained run: best.pt -> eval_per_dish.csv + metrics.json

Usage (from the repo root):
    python -m src.evaluate --run outputs/b1/seed42                  # test split (the 154 eval dishes)
    python -m src.evaluate --run outputs/b1/seed42 --split val      # quick sanity check on val

The run folder must contain config.yaml and best.pt (written by train.py).
The two result files are written into the same folder.
"""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import NutritionDataset, collate_fn
from src.metrics import compute_metrics, mean_pmae, NUTRIENT_NAMES
from src.models.nutrition_net import build_model

ROOT = Path(__file__).resolve().parents[1]   # src -> repo root

# (name, lowest, highest number of ingredient masks) as in Hand et al.
COMPLEXITY_BINS = [("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-6", 5, 6), ("7+", 7, 1000)]


def predict_dish(model_name, model, batch):
    """The 5 dish values for every dish in the batch -> [B, 5]."""
    if model_name == "b1":
        return model(batch["image"])
    if model_name == "b2":
        pred_ingr = model.forward_crops(batch["crops"], batch["mask_valid"])    # [B, K_max, 5]
        pred_ingr = pred_ingr * batch["mask_valid"].unsqueeze(-1)               # padding -> 0
        return pred_ingr.sum(dim=1)     # dish = sum over ALL masks (also those without own GT, as Hand et al.)
    if model_name == "m1" or model_name == "m2":
        pred_ingr = model(batch["image"], batch["masks"], batch["mask_class"], batch["mask_valid"],
                          area_frac=batch["area_frac"], height=batch.get("height"))
        residual = 0
        if isinstance(pred_ingr, tuple):                # M3-R: + residual head (the part the masks do not show)
            pred_ingr, residual = pred_ingr
        pred_ingr = pred_ingr * batch["mask_valid"].unsqueeze(-1)
        return pred_ingr.sum(dim=1) + residual          # same dish sum as B2


def predict_all(model, loader, cfg, device, use_amp):
    """Runs the model over the whole loader.
    Returns pred [N, 5], gt [N, 5] (numpy), the dish ids and the number of masks per dish."""
    model.eval()

    all_pred = []
    all_gt = []
    all_ids = []
    all_num_ingr = []
    all_num_pred = []

    with torch.no_grad():
        for batch in loader:
            batch["image"] = batch["image"].to(device)
            batch["mask_valid"] = batch["mask_valid"].to(device)
            batch["masks"] = batch["masks"].to(device)
            batch["mask_class"] = batch["mask_class"].to(device)
            batch["area_frac"] = batch["area_frac"].to(device)
            if "height" in batch:
                batch["height"] = batch["height"].to(device)
            if "crops" in batch:
                batch["crops"] = batch["crops"].to(device)

            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = predict_dish(cfg["model"], model, batch)

            all_pred.append(pred.float().cpu().numpy())
            all_gt.append(batch["y_dish"].numpy())
            all_ids.extend(batch["dish_id"])
            detected = batch["mask_valid"].sum(dim=1).cpu().numpy()
            if "num_gt_masks" in batch:
                all_num_ingr.append(batch["num_gt_masks"].numpy())
                all_num_pred.append(detected)
            else:
                all_num_ingr.append(detected)

    pred = np.concatenate(all_pred)
    gt = np.concatenate(all_gt)
    num_ingr = np.concatenate(all_num_ingr)
    return pred, gt, all_ids, num_ingr, np.concatenate(all_num_pred) if all_num_pred else None


def metrics_by_complexity(pred, gt, num_ingr):
    """Mean PMAE for the dishes with 1, 2, 3-4, 5-6, 7+ ingredient masks."""
    result = {}
    for name, low, high in COMPLEXITY_BINS:
        in_bin = (num_ingr >= low) & (num_ingr <= high)
        n = int(in_bin.sum())
        if n == 0:
            result[name] = {"n": 0}
        else:
            result[name] = {"n": n, "mean_pmae": float(mean_pmae(pred[in_bin], gt[in_bin]))}
    return result


def write_per_dish_csv(path, dish_ids, num_ingr, pred, gt, num_pred_masks=None):
    """One row per dish: id, number of masks, 5 predictions, 5 ground truth values."""
    header = ["dish_id", "num_ingr"]
    if num_pred_masks is not None:
        header.append("num_pred_masks")
    for name in NUTRIENT_NAMES:
        header.append("pred_" + name)
    for name in NUTRIENT_NAMES:
        header.append("gt_" + name)

    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(dish_ids)):
            row = [dish_ids[i], int(num_ingr[i])]
            if num_pred_masks is not None:
                row.append(int(num_pred_masks[i]))
            writer.writerow(row + pred[i].tolist() + gt[i].tolist())


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained run")
    parser.add_argument("--run", required=True, help="run folder, e.g. outputs/b1/seed42")
    parser.add_argument("--split", default="test", help="test (default) or val")
    parser.add_argument("--mask-dir", type=Path, help="folder of alternate ingredient label PNGs")
    args = parser.parse_args()

    run_dir = ROOT / args.run
    with open(run_dir / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    out_dir = run_dir
    if args.mask_dir is not None:
        if cfg["model"] in ("b1", "b2"):
            parser.error("--mask-dir requires a mask-pooling model")
        out_dir = run_dir.parent.with_name(f"{run_dir.parent.name}_{args.mask_dir.resolve().name}") / run_dir.name

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["amp"] and device.type == "cuda"
    print("device:", device, "| split:", args.split)

    # data: no augmentation, the order does not matter
    dataset = NutritionDataset(ROOT / cfg["data_root"], ROOT / "splits", args.split,
                               ROOT / "configs", image_size=cfg["image_size"], augment=False,
                               preproc=cfg["preproc"], with_crops=cfg["model"] == "b2",
                               height_source=cfg.get("height_source"), pred_mask_dir=args.mask_dir)
    loader = DataLoader(dataset, batch_size=cfg["batch_size"], shuffle=False,
                        num_workers=cfg["num_workers"], collate_fn=collate_fn)

    # model: the weights come from best.pt, so no ImageNet download is needed
    model = build_model(cfg, pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    model = model.to(device)

    pred, gt, dish_ids, num_ingr, num_pred = predict_all(model, loader, cfg, device, use_amp)

    metrics = compute_metrics(pred, gt)
    metrics["split"] = args.split
    metrics["n_dishes"] = len(dish_ids)
    metrics["by_num_ingr"] = metrics_by_complexity(pred, gt, num_ingr)

    # the test split gets the plain file names, every other split gets a suffix
    suffix = ""
    if args.split != "test":
        suffix = "_" + args.split

    if out_dir != run_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / "config.yaml", out_dir / "config.yaml")
    write_per_dish_csv(out_dir / ("eval_per_dish" + suffix + ".csv"), dish_ids, num_ingr, pred, gt, num_pred)
    with open(out_dir / ("metrics" + suffix + ".json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"{len(dish_ids)} dishes | mean PMAE {metrics['mean_pmae']:.2f} %")
    for name in NUTRIENT_NAMES:
        print(f"  {name:9s} PMAE {metrics['pmae_' + name]:6.2f} %   MAE {metrics['mae_' + name]:7.2f}")
    print("by number of masks:", metrics["by_num_ingr"])
    print("saved to", out_dir)


if __name__ == "__main__":
    main()
