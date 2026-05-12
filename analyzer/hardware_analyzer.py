import cv2
import time
import tracemalloc

import cv2
import time
import tracemalloc
import os
from datetime import datetime


def analyze_hardware_metrics(video_path, algo_name, upscale_method, num_frames=20):
    """
    Анализатор скорости и затрачиваемых ресурсов.
    Создает папку с отчетом и обработанным видео.
    """

    output_dir = "analyzer_base"
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Ошибка: Не удалось открыть видео {video_path}")
        return

    in_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    in_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS)

    print(f"\n[АНАЛИЗАТОР] Запуск тестирования: {algo_name}")
    print(f"Исходник: {in_w}x{in_h} | Лимит кадров: {num_frames}")

    # --- 1. ТЕСТОВЫЙ КАДР (Узнаем размер выходного видео) ---
    ret, first_frame = cap.read()
    if not ret:
        print("Ошибка: Видеофайл пуст.")
        return

    processed_first_frame = upscale_method(first_frame)
    out_h, out_w = processed_first_frame.shape[:2]
    resolution_str = f"{out_w}x{out_h}"

    # --- 2. СОЗДАНИЕ ДИРЕКТОРИЙ И ФАЙЛОВ ---
    # Формат: "AMD_FSR_1.0_2026-05-09_14-30-00"
    safe_algo_name = algo_name.replace(" ", "_").replace(".", "")
    current_time = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    folder_name = f"{safe_algo_name}_{current_time}"
    session_dir = os.path.join(output_dir, folder_name)

    os.makedirs(session_dir, exist_ok=True)

    # Пути для сохранения
    video_out_path = os.path.join(session_dir, f"video_{resolution_str}.mp4")
    report_out_path = os.path.join(session_dir, f"report_{resolution_str}.txt")

    # Создаем писателя для видео
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(video_out_path, fourcc, fps_in, (out_w, out_h))

    # Записываем первый кадр
    out_video.write(processed_first_frame)

    # --- 3. ГЛАВНЫЙ ЦИКЛ ЗАМЕРОВ ---
    latencies = []
    tracemalloc.start()

    frames_processed = 1  # Первый кадр уже обработали (но мы его не замеряли из-за холостого запуска)

    while frames_processed < num_frames:
        ret, frame = cap.read()
        if not ret:
            break

        start_t = time.perf_counter()
        processed_frame = upscale_method(frame)
        end_t = time.perf_counter()

        latencies.append((end_t - start_t) * 1000)  # в миллисекундах
        out_video.write(processed_frame)
        frames_processed += 1

        if frames_processed % 5 == 0:
            print(f"  Обработано {frames_processed}/{num_frames} кадров...")

    current_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    cap.release()
    out_video.release()

    # --- 4. АГРЕГАЦИЯ И СОХРАНЕНИЕ ОТЧЕТА ---
    if not latencies:
        print("Ошибка: Недостаточно кадров для анализа.")
        return

    avg_latency = sum(latencies) / len(latencies)
    fps_out = 1000.0 / avg_latency if avg_latency > 0 else 0
    peak_mem_mb = peak_mem / (1024 * 1024)

    report_text = (
        f"==================================================\n"
        f" ОТЧЕТ ПРОФИЛИРОВЩИКА: {algo_name}\n"
        f" Дата теста: {current_time}\n"
        f"==================================================\n"
        f"ПАРАМЕТРЫ ВИДЕО:\n"
        f" Исходное разрешение : {in_w}x{in_h}\n"
        f" Итоговое разрешение : {out_w}x{out_h}\n"
        f" Обработано кадров   : {frames_processed}\n\n"
        f"1. СКОРОСТЬ (Вычислительная сложность):\n"
        f" Затраты на 1 кадр : {avg_latency:.2f} мс\n"
        f" Частота кадров    : {fps_out:.2f} FPS\n\n"
        f"2. РЕСУРСЫ (Нагрузка на шину памяти):\n"
        f" Пиковое потребление RAM : {peak_mem_mb:.2f} Мегабайт\n"
        f"==================================================\n"
    )

    # Выводим в консоль
    print(report_text)

    # Сохраняем в текстовый файл
    with open(report_out_path, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(f"[УСПЕХ] Результаты сохранены в папку: {session_dir}")