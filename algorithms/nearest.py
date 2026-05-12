import numpy as np
from config import *


def nearest(image):
    height, width = image.shape[:2]

    scale_x = TARGET_WIDTH / width
    scale_y = TARGET_HEIGHT / height

    # Создаем пустой черный холст нужного размера
    new_image = np.zeros((TARGET_HEIGHT, TARGET_WIDTH, 3), np.uint8)

    for y_new in range(TARGET_HEIGHT):
        for x_new in range(TARGET_WIDTH):
            # Находим координаты в старом изображении
            x_old = min(int(x_new / scale_x), width - 1)
            y_old = min(int(y_new / scale_y), height - 1)

            # Копируем пиксель
            new_image[y_new, x_new] = image[y_old, x_old]

    return new_image



