"""Loss functions (torch): normalized MAE on dish level and on ingredient level."""

import torch

EPS = 1e-8


def normalized_mae(pred, gt, valid):
    """Normalized MAE as in Hand et al.
    pred, gt: [M, 5], valid: [M] bool (False = ignore this row) -> scalar tensor."""
    # 1. abs error per row and nutrient                       -> [M, 5]
    # 2. set the rows with valid == False to 0
    #    (valid is [M], the error is [M, 5] -> valid.unsqueeze(-1) -> [M, 1])
    # 3. error sum per nutrient (dim=0)                       -> [5]
    # 4. gt sum per nutrient, same masking as in step 2       -> [5]
    # 5. divide (+ EPS in the denominator), then sum over the 5 nutrients
    pass


def dish_loss(pred_dish, y_dish):
    """B1: pred_dish, y_dish: [B, 5]. Every dish counts."""
    # 1. valid = torch.ones(B, dtype=torch.bool)
    # 2. return normalized_mae(...)
    pass


def sum_per_class(pred_ingr, cls_index, mask_valid, num_slots):
    """Adds the predictions of all masks of the same class together.
    pred_ingr [B, K, 5], cls_index [B, K], mask_valid [B, K] -> [B, num_slots, 5]"""
    # 1. set the padding predictions to 0 (mask_valid -> [B, K, 1])
    # 2. loop over the dishes b: per dish
    #    torch.zeros(num_slots, 5).index_add(0, cls_index[b], pred_ingr[b])
    #    -> list of [num_slots, 5]
    # 3. torch.stack the list                                 -> [B, num_slots, 5]
    #    (the zeros must be on the same device/dtype as pred_ingr:
    #     torch.zeros(..., device=pred_ingr.device, dtype=pred_ingr.dtype))
    pass


def ingredient_loss(pred_ingr, batch):
    """B2/M1: pred_ingr [B, K, 5], batch = output of collate_fn -> scalar tensor."""
    # 1. num_slots = batch["y_cls"].shape[1]
    # 2. pred_cls = sum_per_class(...)                        -> [B, C, 5]
    # 3. flatten: pred_cls, y_cls -> [B*C, 5] (reshape(-1, 5)), cls_has_gt -> [B*C]
    # 4. return normalized_mae(...)
    pass