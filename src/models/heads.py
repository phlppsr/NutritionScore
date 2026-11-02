"""Heads on top of the backbone feature map.

Now: SE block + baseline head (B1). Later: mask pooling module, gram head (M1-M4).
"""

import torch
import torch.nn as nn


class SEBlock(nn.Module):
    """Squeeze-and-Excitation: learns one weight (0..1) per channel and scales the channels. Channel Attention"""

    def __init__(self, channels, reduction=16):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1) # [B, C, H, W] -> [B, C, 1, 1]
        self.fc1 = nn.Linear(channels, channels // reduction) # 2048 -> 128
        self.fc2 = nn.Linear(channels // reduction, channels) # 128 -> 2048 -> lears to see what is important (like autoencoder)

    def forward(self, x):
        """x: [B, C, H, W] -> [B, C, H, W] (same shape, channels re-weighted)"""
        b = x.shape[0]
        c = x.shape[1]

        # We squeeze the input so it learns to give attention to important parts of the input!
        squeezed = self.pool(x).reshape(b, c) 
        hidden = torch.relu(self.fc1(squeezed))
        weights = torch.sigmoid(self.fc2(hidden))
        weights = weights.reshape(b, c, 1, 1) 

        return x * weights


class BaselineHead(nn.Module):
    """B1 head: SE -> global average pooling -> FC 2048 -> 1024 -> 256 -> 5."""

    def __init__(self, in_channels=2048, num_outputs=5, dropout=0.2):
        super().__init__()
        self.se = SEBlock(in_channels)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(in_channels, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc3 = nn.Linear(256, num_outputs)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feats):
        """feats: [B, 2048, H, W] -> [B, 5] (mass, calories, fat, carb, protein)"""
        x = self.se(feats) # [B, 2048, H, W]
        x = self.pool(x).reshape(x.shape[0], -1) # [B, 2048]
        x = self.dropout(torch.relu(self.fc1(x))) # [B, 1024]
        x = self.dropout(torch.relu(self.fc2(x))) # [B, 256]
        return self.fc3(x) # [B, 5]


if __name__ == "__main__":
    # run from the repo root:  python -m src.models.heads
    feats = torch.randn(2, 2048, 12, 12)

    se = SEBlock(2048)
    print("SE out:", tuple(se(feats).shape)) # expect (2, 2048, 12, 12)

    head = BaselineHead()
    print("head out:", tuple(head(feats).shape)) # expect (2, 5)

    n_params = sum(p.numel() for p in head.parameters())
    print("head parameters:", n_params) # expect 2888325
