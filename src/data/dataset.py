"""PyTorch Dataset for NutritionScore: one item = one dish (image, masks, ground truth)."""

from pathlib import Path

import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms.functional as F

from src.data.nutrition5k import load_split_ids, load_dish_targets
from src.data.masks import (
    load_ingredient_table,
    load_class_vocab,
    get_dish_ingredients,
    load_mask,
    split_mask,
    build_dish_targets,
)

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# strength of the color jitter: every factor is drawn from [1 - JITTER, 1 + JITTER]
JITTER = 0.2


class NutritionDataset(Dataset):
    """One item per dish. Returns a dict of tensors (see __getitem__)."""

    def __init__(self, data_root, split_dir, split_name, vocab_dir, image_size=384, augment=False):
        """Loads everything that is needed once (cheap), but no images yet."""
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.augment = augment
        self.ids = load_split_ids(split_dir, split_name)
        self.ingredient_table = load_ingredient_table(data_root)
        self.vocab = load_class_vocab(vocab_dir)
        self.dish_targets = load_dish_targets(data_root)


    def __len__(self):
        """Number of dishes in this split."""
        return len(self.ids)


    def _load_image(self, dish_id):
        """Loads rgb.png and returns a float tensor [3, image_size, image_size], values 0..1
        (not normalized yet, the color jitter needs the 0..1 range)."""

        file_path = self.data_root / "nutrition5k" / "imagery" / "realsense_overhead" / dish_id / "rgb.png"
        img = Image.open(file_path).convert("RGB")
        arr = np.array(img)
        tensor = torch.from_numpy(arr).permute(2, 0, 1) # H, W, C -> C, H, W
        tensor = tensor.float() / 255.0
        tensor = F.resize(tensor, [self.image_size, self.image_size], antialias=True)
        return tensor


    def _augment(self, image, masks):
        """Random flips (image and masks together) and color jitter (image only, values 0..1).
        Returns image, masks."""
        # 1. coin flip for a horizontal flip -> if True: flip image and masks along the last dim
        if random.random() < 0.5:
            image = image.flip(-1)
            masks = masks.flip(-1)
        # 2. coin flip for a vertical flip   -> if True: flip image and masks along the second last dim
        if random.random() < 0.5:
            image = image.flip(-2)
            masks = masks.flip(-2)
        # 3. color jitter on the image only: brightness, contrast, saturation
        image = F.adjust_brightness(image, random.uniform(1 - JITTER, 1 + JITTER))
        image = F.adjust_contrast(image, random.uniform(1 - JITTER, 1 + JITTER))
        image = F.adjust_saturation(image, random.uniform(1 - JITTER, 1 + JITTER))
        # 4. return image, masks
        return image, masks


    def __getitem__(self, index):
        """Returns one dish as a dict:
        image        [3, 384, 384]  float32
        masks        [K, 480, 640]  bool
        mask_class   [K]            int64
        ingr_has_gt  [K]            bool
        cls_index    [K]            int64
        y_ingr       [K, 5]         float32
        y_cls        [C, 5]         float32
        cls_has_gt   [C]            bool
        y_dish       [5]            float32
        dish_id      str """

        dish_id = self.ids[index]
        ingredients = get_dish_ingredients(self.ingredient_table, dish_id)
        label_values = ingredients["label_value"].tolist()
        mask = load_mask(self.data_root, dish_id)
        single_masks = split_mask(mask, label_values)
        targets = build_dish_targets(ingredients, self.vocab)
        image = self._load_image(dish_id)
        y_dish = self.dish_targets[dish_id]

        single_masks = torch.from_numpy(single_masks)
        y_dish = torch.from_numpy(y_dish.copy())

        if self.augment:
            image, single_masks = self._augment(image, single_masks)

        # normalize the image (after the jitter, which needs the 0..1 range)
        image = F.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        return {
            "image": image,
            "masks": single_masks,
            "mask_class": torch.from_numpy(targets["mask_class"]),
            "ingr_has_gt": torch.from_numpy(targets["ingr_has_gt"]),
            "cls_index": torch.from_numpy(targets["cls_index"]),
            "y_ingr": torch.from_numpy(targets["y_ingr"]),
            "y_cls": torch.from_numpy(targets["y_cls"]),
            "cls_has_gt": torch.from_numpy(targets["cls_has_gt"]),
            "y_dish": y_dish,
            "dish_id": dish_id,
        }


def collate_fn(batch):
    """Pads a list of dishes to K_max / C_max and stacks them to a batch."""



if __name__ == '__main__':
    # run from the repo root:  python -m src.data.dataset
    ROOT = Path(__file__).resolve().parents[2]
    ds = NutritionDataset(ROOT / "data", ROOT / "splits", "train", ROOT / "configs")
    print("train dishes:", len(ds))

    item = ds[0]
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            print(key, tuple(value.shape), value.dtype)
        else:
            print(key, value)
