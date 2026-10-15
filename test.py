import numpy as np
from PIL import Image

m = np.array(Image.open("data/hand_annotations/data/masks/dish_1566934455.png"))
print(m.shape, m.dtype, np.unique(m))
