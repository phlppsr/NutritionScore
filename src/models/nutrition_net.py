"""The networks of all models (backbone + head):
    NutritionNet    B1 (whole image -> 5 dish values) and B2 (one cutout per ingredient)
    MaskPoolingNet  M1 (mask pooling on the whole-image feature map -> 5 values per ingredient)
    GramNet         M2-M4 (grams per ingredient x nutrient table, optional area, residual head, height)
"""

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.backbone import Backbone
from src.models.heads import BaselineHead, MaskPoolingHead, ResidualHead
from src.data.nutrient_table import build_nutrient_table
from src.data.geometry import area_stats, log_area, height_stats, log_height

ROOT = Path(__file__).resolve().parents[2]   # models -> src -> repo root

# the network predicts log(1 + grams); capped so that expm1 cannot overflow (e ** 8 is about 3000 g)
MAX_LOG_GRAMS = 8.0


class NutritionNet(nn.Module):
    def __init__(self, output_stride=32, pretrained=True):
        super().__init__()
        self.backbone = Backbone(output_stride=output_stride, pretrained=pretrained)
        self.head = BaselineHead(in_channels=self.backbone.out_channels)

    def forward(self, image):
        """image: [B, 3, 384, 384] -> [B, 5] (mass, calories, fat, carb, protein)"""
        feats = self.backbone(image) # [B, 2048, 12, 12]
        return self.head(feats) # [B, 5]

    def forward_crops(self, crops, mask_valid):
        """B2: the same network, but applied to one cutout per ingredient.
        crops [B, K_max, 3, 384, 384], mask_valid [B, K_max] -> [B, K_max, 5] (padding slots = 0)"""
        b = mask_valid.shape[0]
        k = mask_valid.shape[1]

        real_crops = crops[mask_valid]                  # only the real cutouts: [N, 3, 384, 384]
        pred = self.forward(real_crops)                 # [N, 5]

        out = torch.zeros(b, k, pred.shape[1], device=pred.device, dtype=pred.dtype)
        out[mask_valid] = pred                          # put every prediction back to its (dish, mask) slot
        return out


class MaskPoolingNet(nn.Module):
    """M1: the whole image runs ONCE through the backbone, then every mask pools its own part
    of the feature map (see MaskPoolingHead)."""

    def __init__(self, output_stride=16, pretrained=True, use_global=True):
        super().__init__()
        self.backbone = Backbone(output_stride=output_stride, pretrained=pretrained)
        self.head = MaskPoolingHead(in_channels=self.backbone.out_channels, use_global=use_global)

    def forward(self, image, masks, mask_class, mask_valid, area_frac=None, height=None):
        """image [B, 3, 384, 384], masks [B, K, 480, 480] bool, mask_class [B, K], mask_valid [B, K]
        -> [B, K, 5] (one prediction per mask, padding slots = 0). area_frac and height are not used by M1."""
        feats = self.backbone(image)                 # [B, 2048, 24, 24] (stride 16)
        return self.head(feats, masks, mask_class, mask_valid)

class GramNet(nn.Module):
    """M2: like M1, but the network predicts only the GRAMS of every ingredient (1 value per mask).
    The nutrients come from the fixed table (nutrient per gram, train split only):
        nutrients_k = grams_k * table[class_k]       -> [B, K, 5], column 0 = grams (table column 0 is 1)
    The dish value is the sum over the masks (done outside, like B2 and M1)."""

    def __init__(self, table, output_stride=16, pretrained=True, use_global=True, area_stats=None,
                 use_residual=False, height_stats=None):
        super().__init__()
        self.backbone = Backbone(output_stride=output_stride, pretrained=pretrained)

        self.use_residual = use_residual
        if use_residual:
            self.residual_head = ResidualHead(in_channels=self.backbone.out_channels)

        self.use_area = area_stats is not None
        extra_dim = 0
        if self.use_area:
            extra_dim = 1
            self.register_buffer("area_mean", torch.tensor(float(area_stats[0])))
            self.register_buffer("area_std", torch.tensor(float(area_stats[1])))

        # M4 / M4-GT: 2 height features per mask (h_mean, h_p90), log + standardized with train statistics
        self.use_height = height_stats is not None
        if self.use_height:
            extra_dim = extra_dim + 2
            self.register_buffer("height_mean", torch.tensor(height_stats[0], dtype=torch.float32))   # [2]
            self.register_buffer("height_std", torch.tensor(height_stats[1], dtype=torch.float32))    # [2]

        self.head = MaskPoolingHead(in_channels=self.backbone.out_channels, use_global=use_global,
                                    num_outputs=1, extra_dim=extra_dim)
        # fixed, not trained, but saved in best.pt together with the weights
        self.register_buffer("table", torch.as_tensor(table, dtype=torch.float32))   # [40, 5]

    def forward(self, image, masks, mask_class, mask_valid, area_frac=None, height=None):
        """height [B, K, 2] (raw h_mean, h_p90) only for M4. -> [B, K, 5] nutrients per mask (padding slots = 0).
        With use_residual: -> ([B, K, 5], residual [B, 5]); dish = sum over the masks + residual."""
        feats = self.backbone(image)                                   # [B, 2048, 24, 24]

        extras = []                                                    # extra numbers per mask for the MLP
        if self.use_area:
            z = (log_area(area_frac.float()) - self.area_mean) / self.area_std
            extras.append(z.unsqueeze(-1))                             # [B, K, 1]
        if self.use_height:
            z = (log_height(height.float()) - self.height_mean) / self.height_std   # [B, K, 2], per column
            extras.append(z)
        extra = torch.cat(extras, dim=-1) if extras else None          # [B, K, 1 + 2] for M4
        raw = self.head(feats, masks, mask_class, mask_valid, extra)   # [B, K, 1]

        log_grams = F.softplus(raw.float()).clamp(max=MAX_LOG_GRAMS)   # log(1 + grams) >= 0
        grams = torch.expm1(log_grams)                                 # [B, K, 1]

        nutrients = grams * self.table[mask_class]                     # [B, K, 1] * [B, K, 5]
        nutrients = nutrients * mask_valid.unsqueeze(-1)               # padding -> exactly 0
        if self.use_residual:
            return nutrients, self.residual_head(feats)                # residual [B, 5]
        return nutrients


def build_model(cfg, pretrained):
    """Picks the network that belongs to cfg["model"]
    (b1, b2 -> NutritionNet, m1 -> MaskPoolingNet, m2 -> GramNet; use_area: true makes it M3)."""
    if cfg["model"] == "m1":
        return MaskPoolingNet(output_stride=cfg["output_stride"], pretrained=pretrained,
                              use_global=cfg.get("use_global", True))
    if cfg["model"] == "m2":
        data_root = ROOT / cfg["data_root"]
        table, _ = build_nutrient_table(data_root, ROOT / "splits", ROOT / "configs")
        stats = None
        if cfg.get("use_area", False):
            stats = area_stats(data_root, ROOT / "splits")
        h_stats = None
        if cfg.get("height_source") is not None:                       # "da2" -> M4, "rs" -> M4-GT
            h_stats = height_stats(cfg["height_source"], ROOT / "splits")
        return GramNet(table, output_stride=cfg["output_stride"], pretrained=pretrained,
                       use_global=cfg.get("use_global", True), area_stats=stats,
                       use_residual=cfg.get("use_residual", False), height_stats=h_stats)
    return NutritionNet(output_stride=cfg["output_stride"], pretrained=pretrained)


if __name__ == "__main__":
    # run from the repo root:  python -m src.models.nutrition_net
    from pathlib import Path
    from src.data.dataset import NutritionDataset, collate_fn
    from src.losses import dish_loss

    model = NutritionNet(pretrained=False)

    # 1. shape check with random input
    x = torch.randn(2, 3, 384, 384)
    print("output:", tuple(model(x).shape)) # expect (2, 5)

    # 1b. B2: cutouts of 2 dishes (2 and 1 real masks, the rest is padding)
    crops = torch.randn(2, 3, 3, 384, 384)
    mask_valid = torch.tensor([[True, True, False], [True, False, False]])
    out = model.forward_crops(crops, mask_valid)
    print("B2 output:", tuple(out.shape))                         # expect (2, 3, 5)
    print("padding slots are exactly 0:", bool((out[~mask_valid] == 0).all()))   # expect True

    # 2. one real batch: image -> model -> loss -> backward
    ROOT = Path(__file__).resolve().parents[2]
    ds = NutritionDataset(ROOT / "data", ROOT / "splits", "train", ROOT / "configs")
    loader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(loader))

    pred = model(batch["image"])
    loss = dish_loss(pred, batch["y_dish"])
    print("loss:", loss.item()) # expect roughly 5.0 (untrained)

    loss.backward()
    grad = model.head.fc3.weight.grad
    print("gradient reached the last layer:", grad is not None and grad.abs().sum().item() > 0)
    grad_bb = model.backbone.body[0].weight.grad
    print("gradient reached the first conv:", grad_bb is not None and grad_bb.abs().sum().item() > 0)

    # 3. M2 (GramNet) with a dummy table of ones: every nutrient of a mask then equals its grams
    gram_net = GramNet(torch.ones(40, 5), output_stride=32, pretrained=False)
    masks = torch.zeros(1, 2, 480, 480, dtype=torch.bool)
    masks[0, 0, 100:200, 100:200] = True
    out = gram_net(torch.randn(1, 3, 384, 384), masks, torch.tensor([[30, 0]]), torch.tensor([[True, False]]))
    print("M2 output:", tuple(out.shape))                                          # expect (1, 2, 5)
    print("padding slot is exactly 0:", bool((out[0, 1] == 0).all()))               # expect True
    print("5 values of mask 0 are equal (table of ones):", bool(torch.allclose(out[0, 0], out[0, 0, 0].expand(5))))   # expect True
    print("grams of mask 0 > 0:", bool(out[0, 0, 0] > 0))                           # expect True

    # 4. M3: GramNet with the area feature (the MLP gets one more input number)
    net_m2 = GramNet(torch.ones(40, 5), output_stride=32, pretrained=False)
    net_m3 = GramNet(torch.ones(40, 5), output_stride=32, pretrained=False, area_stats=(-3.0, 1.0))
    print("MLP input size M2 / M3:", net_m2.head.fc1.in_features, net_m3.head.fc1.in_features)   # expect 4128 / 4129
    masks = torch.zeros(1, 2, 480, 480, dtype=torch.bool)
    masks[0, 0, 100:200, 100:200] = True
    area = torch.tensor([[0.043, 0.0]])
    out = net_m3(torch.randn(1, 3, 384, 384), masks, torch.tensor([[30, 0]]), torch.tensor([[True, False]]), area_frac=area)
    print("M3 output:", tuple(out.shape))                                          # expect (1, 2, 5)
    print("padding slot is exactly 0:", bool((out[0, 1] == 0).all()))               # expect True

    # 5. residual head: output is a tuple, residual >= 0, dish loss reaches ONLY the residual head
    from src.losses import residual_dish_loss
    net_r = GramNet(torch.ones(40, 5), output_stride=32, pretrained=False, area_stats=(-3.0, 1.0), use_residual=True)
    mask_valid = torch.tensor([[True, False]])
    nutrients, residual = net_r(torch.randn(1, 3, 384, 384), masks, torch.tensor([[30, 0]]), mask_valid, area_frac=area)
    print("residual shape:", tuple(residual.shape), "| all >= 0:", bool((residual >= 0).all()))   # expect (1, 5) | True
    fake = {"mask_valid": mask_valid, "y_dish": torch.full((1, 5), 100.0)}
    residual_dish_loss(nutrients, residual, fake).backward()
    print("dish loss reaches residual head:", net_r.residual_head.fc2.weight.grad is not None)    # expect True
    print("dish loss reaches mask head    :", net_r.head.fc3.weight.grad is not None)             # expect False

    # 6. M4: area + 2 height features -> MLP input 4128 + 3, output like M3-R
    net_m4 = GramNet(torch.ones(40, 5), output_stride=32, pretrained=False, area_stats=(-3.0, 1.0),
                     use_residual=True, height_stats=([-2.7, -2.4], [1.2, 1.1]))
    print("MLP input size M4:", net_m4.head.fc1.in_features)                       # expect 4131
    height = torch.tensor([[[0.07, 0.11], [0.0, 0.0]]])                            # mask 0 real, mask 1 padding
    nutrients, residual = net_m4(torch.randn(1, 3, 384, 384), masks, torch.tensor([[30, 0]]), mask_valid,
                                 area_frac=area, height=height)
    print("M4 output:", tuple(nutrients.shape), tuple(residual.shape))            # expect (1, 2, 5) (1, 5)
    print("padding slot is exactly 0:", bool((nutrients[0, 1] == 0).all()))        # expect True
