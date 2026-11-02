"""Full model: backbone + head. Now only B1 (whole image -> 5 dish values)."""

import torch
import torch.nn as nn

from src.models.backbone import Backbone
from src.models.heads import BaselineHead


class NutritionNet(nn.Module):
    def __init__(self, output_stride=32, pretrained=True):
        super().__init__()
        self.backbone = Backbone(output_stride=output_stride, pretrained=pretrained)
        self.head = BaselineHead(in_channels=self.backbone.out_channels)

    def forward(self, image):
        """image: [B, 3, 384, 384] -> [B, 5] (mass, calories, fat, carb, protein)"""
        feats = self.backbone(image) # [B, 2048, 12, 12]
        return self.head(feats) # [B, 5]


if __name__ == "__main__":
    # run from the repo root:  python -m src.models.nutrition_net
    from pathlib import Path
    from src.data.dataset import NutritionDataset, collate_fn
    from src.losses import dish_loss

    model = NutritionNet(pretrained=False)

    # 1. shape check with random input
    x = torch.randn(2, 3, 384, 384)
    print("output:", tuple(model(x).shape)) # expect (2, 5)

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
