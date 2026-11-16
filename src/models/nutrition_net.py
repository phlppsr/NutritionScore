"""Full model: backbone + head. B1 (whole image -> 5 dish values) and B2 (one cutout per ingredient)."""

import torch
import torch.nn as nn

from src.models.backbone import Backbone
from src.models.heads import BaselineHead, MaskPoolingHead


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

    def forward(self, image, masks, mask_class, mask_valid):
        """image [B, 3, 384, 384], masks [B, K, 480, 480] bool, mask_class [B, K], mask_valid [B, K]
        -> [B, K, 5] (one prediction per mask, padding slots = 0)"""
        feats = self.backbone(image)                 # [B, 2048, 24, 24] (stride 16)
        return self.head(feats, masks, mask_class, mask_valid)


def build_model(cfg, pretrained):
    """Picks the network that belongs to cfg["model"] (b1, b2 -> NutritionNet, m1 -> MaskPoolingNet)."""
    if cfg["model"] == "m1":
        return MaskPoolingNet(output_stride=cfg["output_stride"], pretrained=pretrained,
                              use_global=cfg.get("use_global", True))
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
