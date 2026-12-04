"""Loss functions: normalized MAE on dish and ingredient level (B1, B2, M1), gram loss (M2-M4), residual loss (M3-R)."""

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



def gram_loss(pred_ingr, batch):
    """M2: L1 on log(1 + grams) per class slot. pred_ingr [B, K, 5] (column 0 = predicted grams).
    Same class-sum supervision as ingredient_loss: grams of all masks of one class are added first.
    Slots without ground truth (cls_has_gt == False) are ignored. -> scalar tensor."""
    num_slots = batch["y_cls"].shape[1]
    pred_cls = sum_per_class(pred_ingr, batch["cls_index"], batch["mask_valid"], num_slots)   # [B, C, 5]

    pred_grams = pred_cls[:, :, 0]                       # [B, C]
    gt_grams = batch["y_cls"][:, :, 0]                   # [B, C]
    abs_err = (torch.log1p(pred_grams) - torch.log1p(gt_grams)).abs()

    valid = batch["cls_has_gt"]
    abs_err = abs_err * valid
    return abs_err.sum() / (valid.sum() + EPS)


def dish_sum_loss(pred_ingr, batch):
    """M2: normalized MAE of the dish values (= sum over all masks of the dish) against y_dish.
    This part also covers masks without own ground truth and what the masks do not show. -> scalar tensor."""
    pred_ingr = pred_ingr * batch["mask_valid"].unsqueeze(-1)
    pred_dish = pred_ingr.sum(dim=1)                     # [B, 5]
    return dish_loss(pred_dish, batch["y_dish"])


def m2_loss(pred_ingr, batch, w_gram=1.0, w_dish=1.0):
    """M2 total loss = w_gram * gram_loss + w_dish * dish_sum_loss."""
    return w_gram * gram_loss(pred_ingr, batch) + w_dish * dish_sum_loss(pred_ingr, batch)


def residual_dish_loss(pred_ingr, residual, batch):
    """M3-R: dish value = sum over the masks (DETACHED) + residual [B, 5], normalized MAE against y_dish.
    detach(): this loss does not change the per-mask grams (that inflated them in M2); it only trains the residual head."""
    visible = (pred_ingr * batch["mask_valid"].unsqueeze(-1)).sum(dim=1).detach()   # [B, 5]
    return dish_loss(visible + residual, batch["y_dish"])


def m3r_loss(pred, batch, w_gram=1.0, w_dish=1.0):
    """pred = (pred_ingr [B, K, 5], residual [B, 5]). Total = w_gram * gram_loss + w_dish * residual_dish_loss."""
    pred_ingr, residual = pred
    return w_gram * gram_loss(pred_ingr, batch) + w_dish * residual_dish_loss(pred_ingr, residual, batch)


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

    # ---- M2 ----
    # pred = the true per-mask values: the grams are exactly right, so gram_loss must be 0
    print("gram_loss, pred = y_ingr      :", gram_loss(y_ingr, batch).item())            # expect ~0.0
    print("dish_sum_loss, pred = y_ingr  :", dish_sum_loss(y_ingr, batch).item())        # small but not 0 (masks do not cover the whole dish)
    print("gram_loss, pred = 2 * y_ingr  :", gram_loss(2 * y_ingr, batch).item())        # clearly above 0 (about log 2 = 0.69 for large grams)
    print("m2_loss (1, 1)                :", m2_loss(y_ingr, batch).item())
