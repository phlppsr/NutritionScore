"""Loss functions (torch): normalized MAE on dish level and on ingredient level."""

import torch

EPS = 1e-8


def normalized_mae(pred, gt, valid):
    """Normalized MAE as in Hand et al.
    pred, gt: [M, 5], valid: [M] bool (False = ignore this row) -> scalar tensor."""

    abs_err = (pred - gt).abs()
    abs_err = abs_err * valid.unsqueeze(-1)
    err_per_nutrient = abs_err.sum(dim=0)
    gt = gt * valid.unsqueeze(-1)
    gt_per_nutrient = gt.sum(dim=0)
    normed_mae = err_per_nutrient / (gt_per_nutrient + EPS)
    return normed_mae.sum()
    

def dish_loss(pred_dish, y_dish):
    """B1: pred_dish, y_dish: [B, 5]. Every dish counts."""
    batches = pred_dish.shape[0]
    valid = torch.ones(batches, dtype=bool, device=pred_dish.device)
    return normalized_mae(pred_dish, y_dish, valid)


def sum_per_class(pred_ingr, cls_index, mask_valid, num_slots):
    """Adds the predictions of all masks of the same class together.
    pred_ingr [B, K, 5], cls_index [B, K], mask_valid [B, K] -> [B, num_slots, 5]"""

    pred_ingr = pred_ingr * mask_valid.unsqueeze(-1)

    batches = pred_ingr.shape[0]
    per_dish = [] 
    for b in range(batches): 
        zeros = torch.zeros(num_slots, 5, device=pred_ingr.device, dtype=pred_ingr.dtype)
        summed = zeros.index_add(0, cls_index[b], pred_ingr[b]) 
        per_dish.append(summed)

    return torch.stack(per_dish)


def ingredient_loss(pred_ingr, batch):
    """B2/M1: pred_ingr [B, K, 5], batch = output of collate_fn -> scalar tensor."""
    num_slots = batch["y_cls"].shape[1]
    pred_cls = sum_per_class(pred_ingr, batch["cls_index"], batch["mask_valid"], num_slots)
    pred_cls_flat = pred_cls.reshape(-1, 5)
    gt_cls_flat = batch["y_cls"].reshape(-1, 5)
    cls_has_gt_flat = batch["cls_has_gt"].reshape(-1)
    return normalized_mae(pred_cls_flat, gt_cls_flat, cls_has_gt_flat)
    

if __name__ == "__main__":
    # run from the repo root:  python -m src.losses
    from pathlib import Path
    from src.data.dataset import NutritionDataset, collate_fn

    ROOT = Path(__file__).resolve().parents[1]   # src -> repo root
    ds = NutritionDataset(ROOT / "data", ROOT / "splits", "train", ROOT / "configs")
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(loader))

    y_dish = batch["y_dish"]
    print("dish_loss, pred = gt     :", dish_loss(y_dish, y_dish).item())        # expect 0.0
    print("dish_loss, pred = 2 * gt :", dish_loss(2 * y_dish, y_dish).item())    # expect 5.0

    y_ingr = batch["y_ingr"]                     # [B, K, 5]
    num_slots = batch["y_cls"].shape[1]
    ones = torch.ones(y_ingr.shape)
    summed = sum_per_class(ones, batch["cls_index"], batch["mask_valid"], num_slots)
    print("masks per dish via sum_per_class:", summed[:, :, 0].sum(dim=1).tolist())
    print("masks per dish via mask_valid   :", batch["mask_valid"].sum(dim=1).tolist())
    print("summed slot 0..C-1 of dish 0, nutrient 0:", summed[0, :, 0].tolist())

    print("ingredient_loss, pred = y_ingr     :", ingredient_loss(y_ingr, batch).item())      # expect ~0.0
    print("ingredient_loss, pred = 2 * y_ingr :", ingredient_loss(2 * y_ingr, batch).item())  # expect ~5.0
