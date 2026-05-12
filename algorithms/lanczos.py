import numpy as np
import cv2


def lanczos_kernel(x, a=3):
    """
    Вычисляет весовые коэффициенты Ланцоша.
    """
    # Защита от деления на ноль при x = 0
    x = np.where(x == 0, 1e-10, np.abs(x))

    # Идеальный sinc
    sinc = np.sin(np.pi * x) / (np.pi * x)

    # Окно Ланцоша
    window = np.sin(np.pi * x / a) / (np.pi * x / a)

    # Итоговый вес
    weight = sinc * window

    # Обнуляем веса за пределами окна 'a'
    weight[np.abs(x) >= a] = 0

    # Возвращаем точную 1.0 для центрального пикселя
    weight[x == 1e-10] = 1.0

    return weight


def upscale_lanczos1d(image, scale_factor, a=3):
    """
    Одномерный проход фильтра Ланцоша (по горизонтали).
    """
    in_h, in_w, c = image.shape
    out_w = int(in_w * scale_factor)

    # Создаем пустой выходной массив
    out_image = np.zeros((in_h, out_w, c), dtype=np.float32)

    # Вычисляем координаты искомых пикселей в исходном изображении
    x_out = np.arange(out_w)
    x_in = (x_out + 0.5) / scale_factor - 0.5

    # Находим левые границы окна (от -a до +a)
    x_left = np.floor(x_in).astype(int)

    for i in range(-a + 1, a + 1):
        # Индексы соседей
        x_neighbor = x_left + i

        # Ограничение индексов (чтобы не выйти за края картинки)
        x_neighbor_clipped = np.clip(x_neighbor, 0, in_w - 1)

        # Расстояние от искомой точки до соседа
        distance = x_in - x_neighbor

        # Получаем веса Ланцоша для этого расстояния
        weights = lanczos_kernel(distance, a)

        # Умножаем значения пикселей на веса и суммируем
        # reshape нужен для корректного broadcasting с 3 цветовыми каналами
        for y in range(in_h):
            out_image[y, :, :] += image[y, x_neighbor_clipped, :] * weights.reshape(-1, 1)

    return out_image


def upscale_lanczos2d(image, scale_factor, a=3):
    """
    Полный 2D апскейл (Сепарабельный подход).
    """


    # 1. Растягиваем по горизонтали
    step1 = upscale_lanczos1d(image, scale_factor, a)

    # 2. Транспонируем, чтобы растянуть по вертикали тем же одномерным кодом
    step1_transposed = np.transpose(step1, (1, 0, 2))
    step2 = upscale_lanczos1d(step1_transposed, scale_factor, a)

    # 3. Транспонируем обратно
    out_image = np.transpose(step2, (1, 0, 2))

    # Нормализуем значения в пределы 0-255
    out_image = np.clip(out_image, 0, 255).astype(np.uint8)
    return out_image

# Пример использования:
# img = cv2.imread('input_480p.jpg')
# upscale_img = upscale_lanczos2d(img, scale_factor=4.5) # Апскейл до 4K
# cv2.imwrite('output_4k_lanczos.jpg', upscale_img)