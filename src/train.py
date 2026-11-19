"""Training loop (B1 for now). Works on CPU and GPU, the device is picked automatically.

Usage (from the repo root):
    python -m src.train --config configs/b1.yaml
    python -m src.train --config configs/b1.yaml --max-batches 3 --epochs 1      # timing
    python -m src.train --config configs/b1.yaml --overfit 8 --epochs 100        # overfit test

Output: outputs/<exp_id>/seed<seed>/ with config.yaml, train_log.csv, best.pt
"""

import argparse
import csv
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from src.data.dataset import NutritionDataset, collate_fn
from src.losses import dish_loss, ingredient_loss, m2_loss, m3r_loss
from src.models.nutrition_net import build_model

ROOT = Path(__file__).resolve().parents[1] 


def set_seed(seed):
    """Same seed -> same shuffling, same augmentation, same random init of the head."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def make_loaders(cfg, device):
    """Builds the train and val DataLoader."""
    data_root = ROOT / cfg["data_root"]
    split_dir = ROOT / "splits"
    vocab_dir = ROOT / "configs"

    with_crops = cfg["model"] == "b2" # B2 needs one cutout per mask

    train_ds = NutritionDataset(data_root, split_dir, "train", vocab_dir,
                                image_size=cfg["image_size"], augment=True,
                                preproc=cfg["preproc"], with_crops=with_crops,
                                height_source=cfg.get("height_source"))
    val_ds = NutritionDataset(data_root, split_dir, "val", vocab_dir,
                              image_size=cfg["image_size"], augment=False,
                              preproc=cfg["preproc"], with_crops=with_crops,
                              height_source=cfg.get("height_source"))

    # overfit test: only the first n train dishes, no augmentation, val = the same dishes
    if cfg["overfit_n"] is not None:
        train_ds.ids = train_ds.ids[:cfg["overfit_n"]]
        train_ds.augment = False
        val_ds.ids = train_ds.ids

    pin_memory = device.type == "cuda" 

    train_loader = DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,
                              num_workers=cfg["num_workers"], pin_memory=pin_memory,
                              collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=cfg["batch_size"], shuffle=False,
                            num_workers=cfg["num_workers"], pin_memory=pin_memory,
                            collate_fn=collate_fn)
    return train_loader, val_loader


def to_device(batch, device):
    """Moves all tensors of a batch to the device (the dish_id strings stay where they are)."""
    moved = {}
    for key in batch:
        value = batch[key]
        if torch.is_tensor(value):
            moved[key] = value.to(device)
        else:
            moved[key] = value
    return moved


def predict(model_name, model, batch):
    """Raw output of the model: B1 -> [B, 5] dish values, B2, M1 and M2 -> [B, K_max, 5] values per mask."""
    if model_name == "b1":
        return model(batch["image"])
    if model_name == "b2":
        return model.forward_crops(batch["crops"], batch["mask_valid"])
    if model_name == "m1" or model_name == "m2":
        return model(batch["image"], batch["masks"], batch["mask_class"], batch["mask_valid"],
                     area_frac=batch["area_frac"], height=batch.get("height"))


def compute_loss(cfg, pred, batch):
    """Picks the loss that belongs to the model."""
    model_name = cfg["model"]
    if model_name == "b1":
        return dish_loss(pred, batch["y_dish"])
    if model_name == "b2" or model_name == "m1":
        return ingredient_loss(pred, batch)
    if model_name == "m2":
        if isinstance(pred, tuple):          # with residual head: (pred_ingr, residual)
            return m3r_loss(pred, batch, w_gram=cfg.get("w_gram", 1.0), w_dish=cfg.get("w_dish", 1.0))
        return m2_loss(pred, batch, w_gram=cfg.get("w_gram", 1.0), w_dish=cfg.get("w_dish", 1.0))


def run_epoch(model, loader, cfg, device, optimizer=None, scaler=None, use_amp=False):
    """One pass over the loader. With an optimizer it trains, without it only evaluates.
    Returns (mean loss over the batches, number of batches)."""
    training = optimizer is not None
    if training:
        model.train() # dropout on, batchnorm uses batch statistics
    else:
        model.eval() # dropout off, batchnorm uses its running statistics

    total_loss = 0.0
    n_batches = 0

    for batch in loader:
        if cfg["max_batches"] is not None and n_batches >= cfg["max_batches"]:
            break

        batch = to_device(batch, device)

        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=use_amp):
                pred = predict(cfg["model"], model, batch)
            if isinstance(pred, tuple):
                pred = tuple(p.float() for p in pred)
            else:
                pred = pred.float()
            loss = compute_loss(cfg, pred, batch)

        if training:
            optimizer.zero_grad()
            scaler.scale(loss).backward()  
            scaler.step(optimizer)
            scaler.update()

        total_loss += loss.item()
        n_batches += 1

    return total_loss / n_batches, n_batches


def main():
    parser = argparse.ArgumentParser(description="Train a model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--overfit", type=int, default=None, help="train on the first n dishes only")
    parser.add_argument("--max-batches", type=int, default=None, help="batches per epoch (timing)")
    args = parser.parse_args()

    with open(ROOT / args.config) as f:
        cfg = yaml.safe_load(f)

    # command line overrides the config
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.overfit is not None:
        cfg["overfit_n"] = args.overfit
        cfg["exp_id"] = cfg["exp_id"] + "_overfit"
    if args.max_batches is not None:
        cfg["max_batches"] = args.max_batches
        cfg["exp_id"] = cfg["exp_id"] + "_timing"

    set_seed(cfg["seed"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = cfg["amp"] and device.type == "cuda"
    print("device:", device, "| mixed precision:", use_amp)

    # output folder + the config used for this run
    out_dir = ROOT / "outputs" / cfg["exp_id"] / ("seed" + str(cfg["seed"]))
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)

    train_loader, val_loader = make_loaders(cfg, device)
    print("train dishes:", len(train_loader.dataset), "| val dishes:", len(val_loader.dataset))

    model = build_model(cfg, pretrained=cfg["pretrained"])
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=cfg["lr_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val = float("inf")
    epochs_without_improvement = 0

    with open(out_dir / "train_log.csv", "w", newline="") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "seconds"])

        for epoch in range(1, cfg["epochs"] + 1):
            start = time.time()

            train_loss, n_train_batches = run_epoch(model, train_loader, cfg, device,
                                                    optimizer, scaler, use_amp)
            train_seconds = time.time() - start
            val_loss, _ = run_epoch(model, val_loader, cfg, device, use_amp=use_amp)

            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()
            seconds = time.time() - start

            writer.writerow([epoch, train_loss, val_loss, lr, seconds])
            log_file.flush()    # so the file is up to date even if you stop the run

            # estimate for a full train epoch (useful when max_batches is set)
            est_full_epoch = train_seconds / n_train_batches * len(train_loader)
            print(f"epoch {epoch:3d} | train {train_loss:.4f} | val {val_loss:.4f} | "
                  f"{seconds:.0f}s (full train epoch ~{est_full_epoch:.0f}s)")

            if val_loss < best_val:
                best_val = val_loss
                epochs_without_improvement = 0
                torch.save(model.state_dict(), out_dir / "best.pt")
            else:
                epochs_without_improvement += 1

            if cfg["patience"] is not None and epochs_without_improvement >= cfg["patience"]:
                print("early stopping: no val improvement for", cfg["patience"], "epochs")
                break

    print("best val loss:", best_val, "| saved to", out_dir / "best.pt")


if __name__ == "__main__":
    main()
