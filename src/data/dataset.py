"""PyTorch Dataset for NutritionScore: one item = one dish (image, masks, ground truth)."""

from pathlib import Path

import random
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F

from src.data.crop import crop_left_strip
from src.data.geometry import load_heights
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
    """One item per dish. Returns a dict of tensors (see __getitem__).

    preproc = "crop": cut the left 25 % away (480 x 480), scale evenly to image_size.
                      Image, masks (and later depth) are cut the same way. Used by B1-s, M1-M4.
    preproc = "hand": preprocessing of Hand et al. (B1, B2). The augmentation is part of it:
                      train = horizontal flip + RandomResizedCrop, eval = Resize + CenterCrop.
                      The masks are NOT cut to fit the image in this mode -> only for models that
                      do not use masks (B1).

    with_crops = True (only together with preproc "hand", used by B2): every dish also returns one
                      cutout per mask (the image with everything outside the mask painted black,
                      exactly like the cutouts of Hand et al.), each one preprocessed on its own.
    """

    def __init__(self, data_root, split_dir, split_name, vocab_dir, image_size=384, augment=False,
                 preproc="crop", with_crops=False, height_source=None, pred_mask_dir=None):
        """Loads everything that is needed once (cheap), but no images yet."""
        self.data_root = Path(data_root)
        self.image_size = image_size
        self.augment = augment
        self.preproc = preproc
        self.with_crops = with_crops
        self.pred_mask_dir = Path(pred_mask_dir) if pred_mask_dir is not None else None
        if self.pred_mask_dir is not None and (height_source is not None or with_crops):
            raise ValueError("Alternate masks are incompatible with cutouts and hand-mask heights")

        # preprocessing "hand" (Hand et al., nutrient_regression.py): geometry only,
        # the conversion to a tensor happens in _load_image
        self.hand_train_tf = T.Compose([
            T.RandomHorizontalFlip(p=0.5),
            T.RandomResizedCrop(image_size, scale=(0.8, 1.0), ratio=(0.9, 1.1)),
        ])
        self.hand_eval_tf = T.Compose([
            T.Resize(image_size),
            T.CenterCrop(image_size),
        ])
        self.ids = load_split_ids(split_dir, split_name)
        self.ingredient_table = load_ingredient_table(data_root)
        self.vocab = load_class_vocab(vocab_dir)
        self.dish_targets = load_dish_targets(data_root)

        # M4 / M4-GT: precomputed heights per mask ("da2" or "rs"), None = no heights (all other models)
        self.heights = None
        if height_source is not None:
            self.heights = load_heights(height_source)


    def __len__(self):
        """Number of dishes in this split."""
        return len(self.ids)


    def _read_rgb(self, dish_id):
        """Loads rgb.png as a PIL image (640 x 480)."""
        file_path = self.data_root / "nutrition5k" / "imagery" / "realsense_overhead" / dish_id / "rgb.png"
        return Image.open(file_path).convert("RGB")


    def _prepare(self, img):
        """PIL image (640 x 480) -> float tensor [3, image_size, image_size], values 0..1
        (not normalized yet, the color jitter needs the 0..1 range).
        Used for the whole image and, in B2, for every cutout (random parts are drawn anew per call)."""

        # "hand": Hand's geometry (random in train, fixed in eval) on the PIL image
        if self.preproc == "hand":
            if self.augment:
                img = self.hand_train_tf(img)
            else:
                img = self.hand_eval_tf(img)

        arr = np.array(img)
        tensor = torch.from_numpy(arr).permute(2, 0, 1) # H, W, C -> C, H, W
        tensor = tensor.float() / 255.0

        # "crop": cut the left strip (-> 480 x 480), then scale evenly (no distortion)
        if self.preproc == "crop":
            tensor = crop_left_strip(tensor)
            tensor = F.resize(tensor, [self.image_size, self.image_size], antialias=True)
        return tensor


    def _load_image(self, dish_id):
        """The whole image of a dish as a float tensor [3, image_size, image_size], values 0..1."""
        return self._prepare(self._read_rgb(dish_id))


    def _make_crops(self, dish_id, full_masks):
        """One cutout per mask (B2): the image with everything outside the mask black,
        preprocessed like the whole image, then normalized.
        full_masks: [K, 480, 640] bool, NOT cropped. Returns [K, 3, image_size, image_size]."""
        rgb = np.array(self._read_rgb(dish_id))                  # [480, 640, 3] uint8
        crops = []
        for k in range(full_masks.shape[0]):
            cutout = rgb * full_masks[k][:, :, None]             # outside the mask -> 0 (black)
            tensor = self._prepare(Image.fromarray(cutout))
            crops.append(F.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD))
        return torch.stack(crops)


    def _augment(self, image, masks):
        """Random flips (image and masks together) and color jitter (image only, values 0..1).
        Returns image, masks."""
        # 1. coin flip for a horizontal flip -> if True: flip image and masks along the last dim
        if random.random() < 0.5:
            image = image.flip(-1)
            masks = masks.flip(-1)
        # 2. coin flip for a vertical flip -> if True: flip image and masks along the second last dim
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
        masks        [K, 480, 480]  bool   (crop; in hand mode [K, 480, 640] and not aligned to the image)
        mask_class   [K]            int64
        ingr_has_gt  [K]            bool
        cls_index    [K]            int64
        y_ingr       [K, 5]         float32
        y_cls        [C, 5]         float32
        cls_has_gt   [C]            bool
        height       [K, 2]         float32  only with height_source (h_mean, h_p90 per mask, raw)
        area_frac    [K]            float32  (mask pixels / pixels of the image the masks live in)
        y_dish       [5]            float32
        dish_id      str
        crops        [K, 3, 384, 384] float32   only with with_crops=True (B2) """

        dish_id = self.ids[index]
        ingredients = get_dish_ingredients(self.ingredient_table, dish_id)
        num_gt_masks = len(ingredients)
        if self.pred_mask_dir is None:
            mask = load_mask(self.data_root, dish_id)
        else:
            with Image.open(self.pred_mask_dir / f"{dish_id}.png") as png:
                mask = np.array(png)
            labels = set(np.unique(mask)) - {0}
            if mask.shape != (480, 640) or not labels.issubset(ingredients.label_value):
                raise ValueError(f"Invalid ingredient label map for {dish_id}")
            detected = ingredients[ingredients.label_value.isin(labels)]
            # An invalid slot preserves tensor dimensions for residual-only inference.
            ingredients = detected if len(detected) else ingredients.iloc[:1]
        label_values = ingredients["label_value"].tolist()
        single_masks = split_mask(mask, label_values)
        full_masks = single_masks                           # [K, 480, 640], needed for the cutouts
        if self.preproc == "crop":
            single_masks = crop_left_strip(single_masks)    # [K, 480, 640] -> [K, 480, 480]
        targets = build_dish_targets(ingredients, self.vocab)
        image = self._load_image(dish_id)
        y_dish = self.dish_targets[dish_id]

        single_masks = torch.from_numpy(single_masks)
        y_dish = torch.from_numpy(y_dish.copy())

        # share of the image covered by every mask (flips do not change it)
        mask_pixels = single_masks.sum(dim=(1, 2)).float()
        area_frac = mask_pixels / (single_masks.shape[1] * single_masks.shape[2])

        # "hand" has its augmentation already inside _load_image
        if self.augment and self.preproc == "crop":
            image, single_masks = self._augment(image, single_masks)

        # normalize the image (after the jitter, which needs the 0..1 range)
        image = F.normalize(image, IMAGENET_MEAN, IMAGENET_STD)

        item = {
            "image": image,
            "masks": single_masks,
            "mask_class": torch.from_numpy(targets["mask_class"]),
            "ingr_has_gt": torch.from_numpy(targets["ingr_has_gt"]),
            "cls_index": torch.from_numpy(targets["cls_index"]),
            "y_ingr": torch.from_numpy(targets["y_ingr"]),
            "y_cls": torch.from_numpy(targets["y_cls"]),
            "cls_has_gt": torch.from_numpy(targets["cls_has_gt"]),
            "y_dish": y_dish,
            "area_frac": area_frac,
            "dish_id": dish_id,
        }
        if self.pred_mask_dir is not None:
            item["num_gt_masks"] = num_gt_masks
            item["num_pred_masks"] = len(detected)
        if self.with_crops:
            item["crops"] = self._make_crops(dish_id, full_masks)
        if self.heights is not None:
            rows = [self.heights[(dish_id, value)] for value in label_values]   # K arrays [2], mask order
            item["height"] = torch.from_numpy(np.stack(rows))                    # [K, 2]
        return item


def collate_fn(batch):
    """Pads a list of dishes to K_max / C_max and stacks them to a batch.

    Returns a dict:
    image        [B, 3, 384, 384]        float32
    masks        [B, K_max, 480, 480]    bool      (padding = False)
    mask_valid   [B, K_max]              bool      (True = real mask, False = padding)
    mask_class   [B, K_max]              int64     (padding = 0)
    ingr_has_gt  [B, K_max]              bool      (padding = False)
    cls_index    [B, K_max]              int64     (padding = 0)
    y_ingr       [B, K_max, 5]           float32   (padding = 0)
    y_cls        [B, C_max, 5]           float32   (padding = 0)
    cls_has_gt   [B, C_max]              bool      (padding = False)
    area_frac    [B, K_max]              float32   (padding = 0)
    height       [B, K_max, 2]           float32   only if the items have heights (M4), padding = 0
    y_dish       [B, 5]                  float32
    dish_id      list of B strings
    crops        [B, K_max, 3, 384, 384] float32   only if the items have crops (B2), padding = 0

    Careful later: the padding of cls_index is 0, so multiply the predictions with
    mask_valid BEFORE they are summed up per class slot, otherwise the padding is added to slot 0.
    """
    batch_size = len(batch)

    # K_max = most masks of a dish in this batch, C_max = most class slots
    k_max = 0
    c_max = 0
    for item in batch:
        if item["masks"].shape[0] > k_max:
            k_max = item["masks"].shape[0]
        if item["y_cls"].shape[0] > c_max:
            c_max = item["y_cls"].shape[0]

    # sizes that are the same for all dishes (taken from the first one)
    height = batch[0]["masks"].shape[1]
    width = batch[0]["masks"].shape[2]
    num_targets = batch[0]["y_ingr"].shape[1]

    # tensors that always have the same shape: just stack them
    images = []
    y_dish = []
    dish_ids = []
    for item in batch:
        images.append(item["image"])
        y_dish.append(item["y_dish"])
        dish_ids.append(item["dish_id"])
    images = torch.stack(images)
    y_dish = torch.stack(y_dish)

    # padded tensors in their final shape (zeros / False), the real values are copied in below
    masks = torch.zeros(batch_size, k_max, height, width, dtype=torch.bool)
    mask_valid = torch.zeros(batch_size, k_max, dtype=torch.bool)
    mask_class = torch.zeros(batch_size, k_max, dtype=torch.long)
    ingr_has_gt = torch.zeros(batch_size, k_max, dtype=torch.bool)
    cls_index = torch.zeros(batch_size, k_max, dtype=torch.long)
    y_ingr = torch.zeros(batch_size, k_max, num_targets, dtype=torch.float32)
    y_cls = torch.zeros(batch_size, c_max, num_targets, dtype=torch.float32)
    cls_has_gt = torch.zeros(batch_size, c_max, dtype=torch.bool)
    area_frac = torch.zeros(batch_size, k_max, dtype=torch.float32)

    # copy the real entries of every dish into the first k (masks) / c (slots) positions
    for i, item in enumerate(batch):
        k = item["masks"].shape[0]
        c = item["y_cls"].shape[0]

        masks[i, :k] = item["masks"]
        mask_valid[i, :item.get("num_pred_masks", k)] = True
        mask_class[i, :k] = item["mask_class"]
        ingr_has_gt[i, :k] = item["ingr_has_gt"]
        cls_index[i, :k] = item["cls_index"]
        y_ingr[i, :k] = item["y_ingr"]
        area_frac[i, :k] = item["area_frac"]

        y_cls[i, :c] = item["y_cls"]
        cls_has_gt[i, :c] = item["cls_has_gt"]

    # B2: the cutouts, padded to K_max like the masks (the padding is never used by the model)
    crops = None
    if "crops" in batch[0]:
        crop_size = batch[0]["crops"].shape[-1]
        crops = torch.zeros(batch_size, k_max, 3, crop_size, crop_size, dtype=torch.float32)
        for i, item in enumerate(batch):
            k = item["crops"].shape[0]
            crops[i, :k] = item["crops"]

    # M4: the heights, padded to K_max like area_frac (same pattern as the crops above)
    height = None
    if "height" in batch[0]:
        height = torch.zeros(batch_size, k_max, 2, dtype=torch.float32)
        for i, item in enumerate(batch):
            k = item["height"].shape[0]
            height[i, :k] = item["height"]

    result = {
        "image": images,
        "masks": masks,
        "mask_valid": mask_valid,
        "mask_class": mask_class,
        "ingr_has_gt": ingr_has_gt,
        "cls_index": cls_index,
        "y_ingr": y_ingr,
        "y_cls": y_cls,
        "cls_has_gt": cls_has_gt,
        "y_dish": y_dish,
        "area_frac": area_frac,
        "dish_id": dish_ids,
    }
    if "num_gt_masks" in batch[0]:
        for key in ("num_gt_masks", "num_pred_masks"):
            result[key] = torch.tensor([item[key] for item in batch])
    if crops is not None:
        result["crops"] = crops
    if height is not None:
        result["height"] = height
    return result


if __name__ == '__main__':
    # run from the repo root:  python -m src.data.dataset
    ROOT = Path(__file__).resolve().parents[2]
    ds = NutritionDataset(ROOT / "data", ROOT / "splits", "train", ROOT / "configs")
    print("train dishes:", len(ds))

    item = ds[0] # --> ds.__getitem__(0)
    for key, value in item.items():
        if isinstance(value, torch.Tensor):
            print(key, tuple(value.shape), value.dtype)
        else:
            print(key, value)

    testloader = torch.utils.data.DataLoader(ds, batch_size=4, shuffle=True, collate_fn=collate_fn)
    batch = next(iter(testloader))
    print("--- batch ---")
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            print(key, tuple(value.shape), value.dtype)
        else:
            print(key, value)
    print("real masks per dish:", batch["mask_valid"].sum(dim=1).tolist())

    ds_hand = NutritionDataset(ROOT / "data", ROOT / "splits", "train", ROOT / "configs", preproc="hand")
    item_hand = ds_hand[0]
    print("--- hand mode ---")
    print("image", tuple(item_hand["image"].shape), "masks", tuple(item_hand["masks"].shape))

    ds_b2 = NutritionDataset(ROOT / "data", ROOT / "splits", "train", ROOT / "configs",
                             preproc="hand", with_crops=True)
    print("--- B2 (with crops) ---")
    print("crops of dish 0:", tuple(ds_b2[0]["crops"].shape))
    b2_loader = torch.utils.data.DataLoader(ds_b2, batch_size=4, shuffle=True, collate_fn=collate_fn)
    b2_batch = next(iter(b2_loader))
    print("batch crops:", tuple(b2_batch["crops"].shape), "| real masks per dish:",
          b2_batch["mask_valid"].sum(dim=1).tolist())
