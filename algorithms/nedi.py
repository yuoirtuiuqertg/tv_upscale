import numpy as np
import cv2


def edge_directed_upscale2x(image):
    """
    Упрощенный Edge-Directed Interpolation (адаптивный алгоритм).
    Увеличивает изображение ровно в 2 раза.
    """
    image = image.astype(np.float32)
    in_h, in_w, c = image.shape

    # Создаем холст в 2 раза больше
    out_h, out_w = in_h * 2, in_w * 2
    out_image = np.zeros((out_h, out_w, c), dtype=np.float32)

    # 1. Копируем исходные пиксели на четные позиции
    out_image[0::2, 0::2] = image

    # Чтобы корректно считать границы, немного расширим исходное изображение (padding)
    img_pad = np.pad(image, ((1, 1), (1, 1), (0, 0)), mode='edge')

    # ==========================================
    # ШАГ 1: Интерполяция диагональных пикселей (нечетные строки и столбцы)
    # ==========================================
    # Берем 4 диагональных соседа для каждого нового пикселя
    top_left = img_pad[0:-2, 0:-2]
    bottom_right = img_pad[2:, 2:]
    top_right = img_pad[0:-2, 2:]
    bottom_left = img_pad[2:, 0:-2]

    # Считаем градиенты (по яркости или просто сумме каналов).
    # Суммируем по цветовым каналам (axis=2), чтобы получить одно число для градиента
    grad1 = np.sum(np.abs(top_left - bottom_right), axis=2, keepdims=True)
    grad2 = np.sum(np.abs(top_right - bottom_left), axis=2, keepdims=True)

    # Добавляем небольшое значение, чтобы избежать деления на ноль
    epsilon = 1e-5
    weight1 = 1.0 / (grad1 + epsilon)
    weight2 = 1.0 / (grad2 + epsilon)

    # Нормализуем веса
    total_weight = weight1 + weight2
    w1_norm = weight1 / total_weight
    w2_norm = weight2 / total_weight

    # Вычисляем значения пикселей с учетом весов
    # Если grad1 маленький (значит w1 большой), мы берем больше от диагонали top_left <-> bottom_right
    diag_pixels = (top_left + bottom_right) / 2.0 * w1_norm + \
                  (top_right + bottom_left) / 2.0 * w2_norm

    out_image[1::2, 1::2] = diag_pixels

    # ==========================================
    # ШАГ 2: Интерполяция оставшихся пикселей (по горизонтали и вертикали)
    # ==========================================
    # Для простоты прототипа и скорости на этом этапе часто используют обычную
    # линейную интерполяцию между уже найденными соседями.

    # Горизонтальные пустые пиксели (четные строки, нечетные столбцы)
    left = out_image[0::2, 0:-2:2]
    right = out_image[0::2, 2::2]
    out_image[0::2, 1:-1:2] = (left + right) / 2.0
    # Крайний правый столбец
    out_image[0::2, -1] = out_image[0::2, -2]

    # Вертикальные пустые пиксели (нечетные строки, четные столбцы)
    top = out_image[0:-2:2, 0::2]
    bottom = out_image[2::2, 0::2]
    out_image[1:-1:2, 0::2] = (top + bottom) / 2.0
    # Крайняя нижняя строка
    out_image[-1, 0::2] = out_image[-2, 0::2]

    return np.clip(out_image, 0, 255).astype(np.uint8)