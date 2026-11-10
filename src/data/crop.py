"""The fixed crop of the preprocessing "crop".

The left 25 % of every Nutrition5k image (x = 0..160 of 640) is background only.
We cut it away: 480 x 640 -> 480 x 480 (a square, so it can be scaled evenly).

No torch in here on purpose: the same function works for torch tensors and numpy arrays,
so image, masks and (later) depth are cut with exactly the same numbers.
"""

CROP_X0 = 160
CROP_X1 = 640


def crop_left_strip(x):
    """Cuts the last axis (the width) to x = CROP_X0..CROP_X1.
    Works for the image [3, H, W], the masks [K, H, W] and the depth [H, W]."""
    return x[..., CROP_X0:CROP_X1]
