"""Heads on top of the backbone feature map.

SEBlock and BaselineHead (B1, B2), mask pooling and MaskPoolingHead (M1-M4), ResidualHead (M3-R).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SEBlock(nn.Module):
    """Squeeze-and-Excitation (channel attention): learns one weight (0..1) per channel and scales the channels."""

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


def masks_to_weights(masks, grid_size):
    """Brings the masks to the resolution of the feature map.
    masks [B, K, 480, 480] (bool) -> weights [B, K, grid, grid] (float, 0..1).
    Every weight = share of mask pixels inside its cell (480 -> 24: one cell = 20 x 20 pixels)."""
    b, k, height, width = masks.shape
    kernel = height // grid_size # 480 // 24 = 20

    flat = masks.reshape(b * k, 1, height, width).float()
    weights = F.avg_pool2d(flat, kernel_size=kernel) # [B*K, 1, grid, grid]
    return weights.reshape(b, k, grid_size, grid_size)


def masked_average_pool(feats, weights, eps=1e-6, min_total=0.25):
    """One feature vector per mask: weighted mean of the feature map inside the mask.
    feats [B, C, H, W], weights [B, K, H, W] -> [B, K, C].
    f_k = sum(feats * w_k) / (sum(w_k) + eps)
    Tiny masks (sum of weights < min_total, i.e. less than a quarter of a cell) use the single cell
    with the largest mask share instead (also covers masks that were cut away by the crop)."""
    b, c, h, w = feats.shape
    k = weights.shape[1]

    # weighted mean
    numerator = torch.einsum("bkhw,bchw->bkc", weights, feats)       # [B, K, C]
    total = weights.sum(dim=(2, 3))                                  # [B, K]
    pooled = numerator / (total.unsqueeze(-1) + eps)                 # [B, K, C]

    # fallback for tiny masks: feature vector of the cell with the largest weight
    flat_weights = weights.reshape(b, k, h * w)
    best_cell = flat_weights.argmax(dim=2)                           # [B, K]
    flat_feats = feats.reshape(b, c, h * w)                          # [B, C, H*W]
    index = best_cell.unsqueeze(1).expand(b, c, k)                   # [B, C, K]
    fallback = torch.gather(flat_feats, 2, index).permute(0, 2, 1)   # [B, K, C]

    tiny = (total < min_total).unsqueeze(-1)                         # [B, K, 1]
    return torch.where(tiny, fallback.to(pooled.dtype), pooled)


class MaskPoolingHead(nn.Module):
    """M1 head: SE -> masked average pooling per mask (+ global vector + class embedding) -> MLP.
    Input per mask: [f_k (2048), g (2048), class embedding (32)] = 4128 numbers.
    MLP 4128 -> 1024 -> 256 -> 5, one prediction per mask.
    use_global=False drops g (ablation M1-ng)."""

    def __init__(self, in_channels=2048, num_classes=40, emb_dim=32, dropout=0.2, use_global=True,
                 num_outputs=5, extra_dim=0):
        super().__init__()
        self.use_global = use_global
        self.se = SEBlock(in_channels)
        self.embedding = nn.Embedding(num_classes, emb_dim)

        in_dim = in_channels + emb_dim
        if use_global:
            in_dim = in_dim + in_channels
        in_dim = in_dim + extra_dim                  # extra scalar features per mask (M3: area)

        self.fc1 = nn.Linear(in_dim, 1024)
        self.fc2 = nn.Linear(1024, 256)
        self.fc3 = nn.Linear(256, num_outputs)
        self.dropout = nn.Dropout(dropout)

    def forward(self, feats, masks, mask_class, mask_valid, extra=None):
        """feats [B, 2048, H, W], extra [B, K, extra_dim] or None, masks [B, K, 480, 480] bool, mask_class [B, K], mask_valid [B, K]
        -> [B, K, 5] (padding slots = 0)"""
        k = masks.shape[1]
        feats = self.se(feats)                                        # [B, 2048, H, W]

        weights = masks_to_weights(masks, feats.shape[-1])            # [B, K, H, W]
        parts = [masked_average_pool(feats, weights)]                 # f_k: [B, K, 2048]

        if self.use_global:
            g = feats.mean(dim=(2, 3))                                # [B, 2048]
            g = g.unsqueeze(1).expand(-1, k, -1)                      # same vector for every mask
            parts.append(g.to(parts[0].dtype))

        parts.append(self.embedding(mask_class).to(parts[0].dtype))   # [B, K, 32]
        if extra is not None:
            parts.append(extra.to(parts[0].dtype))                    # [B, K, extra_dim]

        x = torch.cat(parts, dim=2)                                   # [B, K, 4128]
        x = self.dropout(torch.relu(self.fc1(x)))                     # [B, K, 1024]
        x = self.dropout(torch.relu(self.fc2(x)))                     # [B, K, 256]
        out = self.fc3(x)                                             # [B, K, 5]
        return out * mask_valid.unsqueeze(-1)                         # padding -> exactly 0


class ResidualHead(nn.Module):
    """Predicts the part of the dish that the masks do not show (sauce, oil, hidden food) as 5 dish values.
    Input: global vector g = mean of the feature map [B, 2048]. MLP 2048 -> 256 -> 5.
    Output like the grams of GramNet: expm1(softplus(raw)), so it is >= 0 and starts close to 0."""

    def __init__(self, in_channels=2048, dropout=0.2, num_outputs=5, max_log=8.0):
        super().__init__()
        self.max_log = max_log
        self.fc1 = nn.Linear(in_channels, 256)
        self.fc2 = nn.Linear(256, num_outputs)
        self.dropout = nn.Dropout(dropout)
        nn.init.constant_(self.fc2.bias, -3.0)       # softplus(-3) = 0.05 -> residual starts near 0

    def forward(self, feats):
        """feats [B, 2048, H, W] -> [B, 5] (>= 0)"""
        g = feats.mean(dim=(2, 3))                                    # [B, 2048]
        x = self.dropout(torch.relu(self.fc1(g)))                     # [B, 256]
        raw = self.fc2(x).float()                                     # [B, 5]
        return torch.expm1(F.softplus(raw).clamp(max=self.max_log))


if __name__ == "__main__":
    # run from the repo root:  python -m src.models.heads
    feats = torch.randn(2, 2048, 12, 12)

    se = SEBlock(2048)
    print("SE out:", tuple(se(feats).shape)) # expect (2, 2048, 12, 12)

    head = BaselineHead()
    print("head out:", tuple(head(feats).shape)) # expect (2, 5)

    n_params = sum(p.numel() for p in head.parameters())
    print("head parameters:", n_params) # expect 2888325

    # ---- M1: mask pooling ----
    # one mask that fills exactly one 20 x 20 cell (cell row 3, column 5 of the 24 x 24 grid)
    masks = torch.zeros(1, 2, 480, 480, dtype=torch.bool)
    masks[0, 0, 60:80, 100:120] = True
    weights = masks_to_weights(masks, 24)
    print("weights:", tuple(weights.shape))                          # expect (1, 2, 24, 24)
    print("cell (3, 5) of mask 0:", weights[0, 0, 3, 5].item())      # expect 1.0
    print("sum of weights, mask 0 / mask 1:", weights[0, 0].sum().item(), weights[0, 1].sum().item())   # expect 1.0 / 0.0

    feats = torch.randn(1, 2048, 24, 24)
    pooled = masked_average_pool(feats, weights)
    print("pooled:", tuple(pooled.shape))                            # expect (1, 2, 2048)
    print("pooled mask 0 == that cell:", torch.allclose(pooled[0, 0], feats[0, :, 3, 5], atol=1e-4))   # expect True

    m1_head = MaskPoolingHead()
    mask_class = torch.tensor([[30, 0]])
    mask_valid = torch.tensor([[True, False]])
    out = m1_head(feats, masks, mask_class, mask_valid)
    print("M1 head out:", tuple(out.shape))                          # expect (1, 2, 5)
    print("padding slot is exactly 0:", bool((out[0, 1] == 0).all()))   # expect True
