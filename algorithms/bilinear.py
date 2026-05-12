import cv2
import numpy as np
from config import *


def bilinear_a(image):

    height, width = image.shape[:2]

    scale_x = TARGET_WIDTH / width
    scale_y = TARGET_HEIGHT / height

    new_image = np.zeros(( TARGET_HEIGHT, TARGET_WIDTH, 3), np.uint8)
    
    for y_new in range(TARGET_HEIGHT):
        for x_new in range(TARGET_WIDTH):
            x_exact = x_new / scale_x
            y_exact = y_new / scale_y

            x_left = int(x_exact)
            x_right = min(x_left + 1, width - 1)

            y_top = int(y_exact)
            y_bottom = min(y_top + 1, height - 1)

            TL = image[y_top][x_left]
            TR = image[y_top][x_right]
            BL = image[y_bottom][x_left]
            BR = image[y_bottom][x_right]

            dx = x_exact - x_left
            dy = y_exact - y_top

            top_mix = TL * (1-dx) + TR * dx
            bottom_mix = BL * (1-dx) + BR * dx

            final_color = top_mix*(1-dy)+bottom_mix*dy

            new_image[y_new, x_new] = final_color
    return new_image
