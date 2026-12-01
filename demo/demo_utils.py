"""Helper functions for the demo notebook (demo/demo.ipynb).

The demo uses two trained models (seed 42). The weights are in weights/<model>_seed42_best.pt
(download: see README), the configs in results/<model>/seed42/config.yaml:
    M3-R  final model: grams per ingredient x nutrient table + residual head
    B1    baseline: the five dish values directly from the whole image
"""
import random
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml
from IPython.display import display
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]          # demo/ -> repo root
sys.path.insert(0, str(ROOT))
from src.data.crop import CROP_X0, CROP_X1
from src.data.dataset import NutritionDataset
from src.data.masks import load_class_vocab
from src.models.nutrition_net import build_model

NUTRIENTS = ["Mass (g)", "Calories (kcal)", "Fat (g)", "Carbs (g)", "Protein (g)"]   # order of the model outputs
COLORS = ["red", "deepskyblue", "gold", "limegreen", "magenta", "darkorange", "cyan", "white"]


def load_model(name):
    """Loads the config and the weights of one model (seed 42) on the CPU."""
    with open(ROOT / "results" / name / "seed42" / "config.yaml") as f:
        cfg = yaml.safe_load(f)
    model = build_model(cfg, pretrained=False)
    weights = ROOT / "weights" / f"{name}_seed42_best.pt"
    model.load_state_dict(torch.load(weights, map_location="cpu"))
    model.eval()
    return model


class Demo:
    def __init__(self):
        print("Loading the models and the test dishes ...")
        self.m3r = load_model("m3r")
        self.b1 = load_model("b1")

        # the 154 test dishes, prepared the way each model was trained
        def test_set(**kwargs):
            return NutritionDataset(ROOT / "data", ROOT / "splits", "test", ROOT / "configs", **kwargs)
        self.data = {
            "human": test_set(preproc="crop"),                                     # M3-R, human masks
            "sam": test_set(preproc="crop", pred_mask_dir=ROOT / "features" / "sam"),  # M3-R, SAM masks
            "b1": test_set(preproc="hand"),                                         # B1, no masks
        }
        self.dish_ids = self.data["human"].ids
        vocab = load_class_vocab(ROOT / "configs")
        self.class_names = {index: name for name, index in vocab.items()}
        print(f"Ready: {len(self.dish_ids)} test dishes.")

    def random_dish(self):
        """A random test dish id."""
        return random.choice(self.dish_ids)

    @torch.no_grad()
    def predict(self, dish_id, masks="human"):
        """Runs M3-R (with human or SAM masks) and B1 on one test dish."""
        index = self.dish_ids.index(dish_id)
        item = self.data[masks][index]

        # M3-R: a batch of one dish
        mask_valid = torch.ones(len(item["mask_class"]), dtype=torch.bool)
        if masks == "sam" and item["num_pred_masks"] == 0:
            mask_valid[:] = False                       # SAM found no ingredient: only the residual is left
        per_ingredient, residual = self.m3r(item["image"].unsqueeze(0), item["masks"].unsqueeze(0),
                                            item["mask_class"].unsqueeze(0), mask_valid.unsqueeze(0),
                                            area_frac=item["area_frac"].unsqueeze(0))
        per_ingredient = per_ingredient[0] * mask_valid.unsqueeze(-1)     # [K, 5], column 0 = grams
        residual = residual[0]                                            # [5]

        # B1: the whole image
        b1_dish = self.b1(self.data["b1"][index]["image"].unsqueeze(0))[0]

        return {
            "item": item,
            "valid": mask_valid.numpy(),
            "per_ingredient": per_ingredient.numpy(),
            "residual": residual.numpy(),
            "m3r_dish": (per_ingredient.sum(dim=0) + residual).numpy(),
            "b1_dish": b1_dish.numpy(),
            "true_dish": item["y_dish"].numpy(),
        }

    def show(self, dish_id, masks="human"):
        """Image with masks, the grams of every ingredient, and the dish values of B1 and M3-R."""
        result = self.predict(dish_id, masks)
        item = result["item"]
        names = [self.class_names[int(c)] for c in item["mask_class"]]
        valid = result["valid"]

        if masks == "sam":
            print(f"{dish_id}: SAM found {item['num_pred_masks']} of {item['num_gt_masks']} ingredients")
        else:
            print(f"{dish_id}: {len(names)} ingredients (human masks)")

        # 1. image (same 480 x 480 crop as the model) with the masks on top
        rgb = np.array(Image.open(ROOT / "data" / "nutrition5k" / "imagery" / "realsense_overhead"
                                  / dish_id / "rgb.png").convert("RGB"))[:, CROP_X0:CROP_X1]
        overlay = rgb.astype(float)
        for k, mask in enumerate(item["masks"].numpy()):
            if valid[k]:
                color = np.array(plt.matplotlib.colors.to_rgb(COLORS[k % len(COLORS)])) * 255
                overlay[mask] = 0.5 * overlay[mask] + 0.5 * color
        fig, axes = plt.subplots(1, 2, figsize=(10, 5))
        axes[0].imshow(rgb)
        axes[0].set_title("Image")
        axes[1].imshow(overlay.astype(np.uint8))
        axes[1].set_title("Ingredient masks (" + masks + ")")
        for ax in axes:
            ax.axis("off")
        handles = [plt.Line2D([], [], marker="s", linestyle="", markersize=10,
                              color=COLORS[k % len(COLORS)], label=names[k])
                   for k in range(len(names)) if valid[k]]
        if handles:
            axes[1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1, 1))
        plt.tight_layout()
        plt.show()

        # 2. every ingredient: grams and calories, predicted (M3-R) and true
        rows = []
        for k in range(len(names)):
            if not valid[k]:
                continue
            true = item["y_ingr"][k].numpy()
            has_true = bool(item["ingr_has_gt"][k])
            rows.append({
                "Ingredient": names[k],
                "Grams (M3-R)": round(float(result["per_ingredient"][k, 0])),
                "Grams (true)": round(float(true[0])) if has_true else "-",
                "Calories (M3-R)": round(float(result["per_ingredient"][k, 1])),
                "Calories (true)": round(float(true[1])) if has_true else "-",
            })
        rows.append({"Ingredient": "residual (oil, sauce, ...)", "Grams (M3-R)": round(float(result["residual"][0])),
                     "Grams (true)": "", "Calories (M3-R)": round(float(result["residual"][1])),
                     "Calories (true)": ""})
        print("Per ingredient (M3-R):")
        display(pd.DataFrame(rows).set_index("Ingredient"))

        # 3. the whole dish
        dish = pd.DataFrame({"True": result["true_dish"], "B1 (whole image)": result["b1_dish"],
                             "M3-R (ours)": result["m3r_dish"]}, index=NUTRIENTS).round(0).astype(int)
        print("Whole dish:")
        display(dish)

    def show_results(self):
        """Mean PMAE of the main models and the error by number of ingredients (from results/aggregate)."""
        summary = pd.read_csv(ROOT / "results" / "aggregate" / "summary.csv").set_index("exp")
        models = {"b1": "B1 whole image", "b2": "B2 cutouts", "m1": "M1 mask pooling", "m3": "M3 grams + area",
                  "m3r": "M3-R final model", "m4": "M4 + height (est.)", "m4gt": "M4-GT + height (measured)",
                  "m3r_sam": "M3-R with SAM masks"}
        table = summary.loc[list(models), ["n_seeds", "mean_pmae", "std_pmae"]]
        table.index = list(models.values())
        table.columns = ["Seeds", "Mean PMAE (%)", "Std"]
        display(table.round(1))

        complexity = pd.read_csv(ROOT / "results" / "aggregate" / "complexity.csv").set_index("exp")
        bins = ["1", "2", "3-4", "5-6", "7+"]
        plt.figure(figsize=(6, 3.5))
        for exp, label in [("b1", "B1 whole image"), ("m3r", "M3-R (ours)")]:
            plt.plot(bins, complexity.loc[exp, bins], marker="o", label=label)
        plt.xlabel("Number of ingredients in the dish")
        plt.ylabel("Mean PMAE (%)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.show()
