import cv2
import time


def process_video_stream(input_path, output_path, upscale_method):

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"Ошибка: Не удалось открыть видео {input_path}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    ret, first_frame = cap.read()
    if not ret:
        print("Ошибка: Видеофайл пуст или поврежден.")
        cap.release()
        return

    print("Инициализация конвейера... Тестируем первый кадр.")
    # Прогоняем первый кадр через наш алгоритм
    processed_first_frame = upscale_method(first_frame)

    # Узнаем размеры после обработки (наш новый 4K)
    out_h, out_w = processed_first_frame.shape[:2]

    print(f"Исходное видео: {first_frame.shape[1]}x{first_frame.shape[0]} @ {fps} FPS")
    print(f"Новое видео: {out_w}x{out_h}")

    # Создаем писателя
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out_video = cv2.VideoWriter(output_path, fourcc, fps, (out_w, out_h))

    # Записываем уже обработанный первый кадр!
    out_video.write(processed_first_frame)
    frame_count = 1

    start_time = time.time()
    print(f"\nНачинаем обработку {total_frames} кадров...")

    # Главный цикл
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Отдаем кадр в переданную функцию-алгоритм
        processed_frame = upscale_method(frame)

        # Записываем результат
        out_video.write(processed_frame)

        frame_count += 1
        if frame_count % 10 == 0 or frame_count == total_frames:
            percent = (frame_count / total_frames) * 100
            print(f"Обработано: {frame_count}/{total_frames} кадров ({percent:.1f}%)")

    cap.release()
    out_video.release()
    print(f"Затрачено: {time.time() - start_time:.1f} сек. Сохранено в {output_path}")