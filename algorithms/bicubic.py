import cv2
import numpy as np
import cupy as cp
import time
from config import *


def bicubic(image_path):  # Лучше передавать путь, а не сам объект
    # image_cpu=cv2.imread(image_path)
    height, width = image_path.shape[:2]


    start_time = time.time()
    final_color = np.zeros((TARGET_HEIGHT, TARGET_WIDTH , 3), dtype=np.float32)

    scale_x = TARGET_WIDTH / width
    scale_y = TARGET_HEIGHT / height

    yy, xx = np.indices((TARGET_HEIGHT, TARGET_WIDTH))
    xx_exact = xx / scale_x
    yy_exact = yy / scale_y

    xx_left = np.floor(xx_exact).astype(int)
    yy_top = np.floor(yy_exact).astype(int)

    dxx =  xx_exact - xx_left
    dyy =  yy_exact - yy_top
    a=-0.5
    for i in range(-1,3):
        yy_indx = np.clip(yy_top - 1 + i, 0, height - 1)
        dist_yy = np.abs(i - dyy)
        Wyy = weight_function(dist_yy, a)
        for j in range(-1, 3):

            xx_indx = np.clip(xx_left - 1 + j, 0, width - 1)
            dist_xx = np.abs(j - dxx)
            Wxx = weight_function(dist_xx, a)


            weight_2d = (Wxx * Wyy)[..., np.newaxis]


            final_color += image_path[yy_indx, xx_indx] * weight_2d
    new_image = np.clip(final_color, 0, 255).astype(np.uint8)
    print(f"Матричный расчет занял: {time.time() - start_time:.4f} секунд")
    return new_image



def weight_function(x, a=-0.5):
    x = np.abs(x)
    weights = np.zeros_like(x, dtype=np.float64)
    mask1 = x <= 1
    mask2 = (x > 1) & (x < 2)

    x1 = x[mask1]
    weights[mask1] = (a + 2) * (x1 ** 3) - (a + 3) * (x1 ** 2) + 1

    x2 = x[mask2]
    weights[mask2] = a * (x2**3) - 5 * a * (x2**2) + 8 * a * x2 - 4 * a
    return weights