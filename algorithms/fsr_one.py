import numpy as np
import cv2


def rcas_sharpen(image, sharpness=0.2):
    """
    Реализация алгоритма AMD RCAS (Robust Contrast-Adaptive Sharpening).
    sharpness: параметр резкости (от 0.0 до ~0.5). Чем больше, тем острее.
    """
    image = image.astype(np.float32)

    # 1. Получаем соседние пиксели (форма креста)
    # Используем сдвиг массивов (np.roll) - это работает в 100 раз быстрее циклов
    # 0 N 0
    # W C E
    # 0 S 0
    C = image
    N = np.roll(image, 1, axis=0)
    S = np.roll(image, -1, axis=0)
    W = np.roll(image, 1, axis=1)
    E = np.roll(image, -1, axis=1)

    # 2. Находим локальный минимум и максимум для каждого пикселя
    # Сравниваем соседей, чтобы понять "размах" контраста в этой точке
    min_val = np.minimum(np.minimum(np.minimum(N, S), np.minimum(W, E)), C)
    max_val = np.maximum(np.maximum(np.maximum(N, S), np.maximum(W, E)), C)

    # Защита от деления на ноль (если пиксель абсолютно черный)
    max_val = np.maximum(max_val, 1e-5)

    # 3. Адаптивный лимит (Суть алгоритма RCAS)
    # Если мы слишком близко к черному (0) или белому (255), мы ограничиваем
    # силу эффекта, чтобы не выйти за пределы и не создать "вырвиглазные" артефакты
    limit = np.minimum(min_val, 255.0 - max_val)

    # 4. Вычисляем вес добавления резкости
    # В зонах высокого контраста limit маленький -> вес маленький (защита от ореолов)
    # В зонах текстур limit большой -> вес большой (усиливаем детали)
    w = (limit / max_val) * sharpness

    # 5. Применяем фильтр (собираем пиксель обратно)
    # Формула из спецификации AMD
    out_image = (C + w * (N + S + W + E)) / (1.0 + 4.0 * w)

    # Ограничиваем значения и возвращаем картинку
    return np.clip(out_image, 0, 255).astype(np.uint8)


def upscale_fsr1_mock(image, scale_factor=4.0):
    """
    Эмуляция пайплайна AMD FSR 1.0 (Увеличение + RCAS)
    """
    # ШАГ 1: EASU (Здесь используем Lanczos-4 из OpenCV для максимальной скорости прототипа)
    in_h, in_w = image.shape[:2]
    out_w = int(in_w * scale_factor)
    out_h = int(in_h * scale_factor)

    upscaled = cv2.resize(image, (out_w, out_h), interpolation=cv2.INTER_LANCZOS4)

    # ШАГ 2: RCAS (Наш адаптивный алгоритм резкости)
    # Параметр sharpness можно настраивать (обычно 0.1 - 0.3)
    final_image = rcas_sharpen(upscaled, sharpness=0.25)

    return final_image