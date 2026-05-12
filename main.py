import os

from algorithms.bicubic import bicubic
from algorithms.bicubic_gpu import bicubic_gpu
from algorithms.bicubic_vec import bicubic_vec
from algorithms.bilinear import bilinear_a
from algorithms.fsr_one import upscale_fsr1_mock
from algorithms.lanczos import upscale_lanczos2d
from algorithms.nearest import nearest
from algorithms.nedi import edge_directed_upscale2x
from analyzer.hardware_analyzer import analyze_hardware_metrics


# Импортируем анализатор

from config import OUTPUT_DIR  # Предполагаю, что он у тебя в config.py


def main():
    # Настраиваем пути
    INPUT_VIDEO = os.path.join("content/input_video", "test.mp4")

    # Создаем главную папку для отчетов, если ее нет
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("ПОДГОТОВКА СТЕНДА...")

    # --- 2. ОБОРАЧИВАЕМ АЛГОРИТМЫ В ЕДИНЫЙ ФОРМАТ ---
    # Анализатор ждет функцию, которая принимает только кадр (frame).
    # Используем lambda, чтобы зафиксировать параметры (например, масштаб 4x)

    algorithms_to_test = {
        "1_Nearest": lambda frame: nearest(frame),
        "2_Bilinear": lambda frame: bilinear_a(frame),
        "3_Bicubic_Base": lambda frame: bicubic(frame),
        "4_Bicubic_Vectorized": lambda frame: bicubic_vec(frame),
        "5_Bicubic_GPU": lambda frame: bicubic_gpu(frame),
        "6_NEDI_4x": lambda frame: edge_directed_upscale2x(edge_directed_upscale2x(frame)),
        "7_Lanczos_3": lambda frame: upscale_lanczos2d(frame, scale_factor=4.0),
        "8_AMD_FSR_1.0": lambda frame: upscale_fsr1_mock(frame, scale_factor=4.0)
    }

    # --- 3. ЗАПУСК ПАКЕТНОГО ТЕСТИРОВАНИЯ ---
    # Ограничиваем до 10 кадров на каждый алгоритм, чтобы тест не шел вечность
    TEST_FRAMES = 3


    print(f"Запускаем тестирование {len(algorithms_to_test)} алгоритмов...\n")

    for algo_name, algo_function in algorithms_to_test.items():
        try:
            analyze_hardware_metrics(
                video_path=INPUT_VIDEO,
                algo_name=algo_name,
                upscale_method=algo_function,
                num_frames=TEST_FRAMES
            )
        except Exception as e:
            # Если какой-то алгоритм упадет (например, из-за старого cv2.imread),
            # программа не остановится, а просто напишет ошибку и перейдет к следующему.
            print(f"\n[ОШИБКА] Алгоритм '{algo_name}' упал: {e}")
            print("-" * 50)

    print("\nБЕНЧМАРК ЗАВЕРШЕН! Все отчеты лежат в папке:", OUTPUT_DIR)


if __name__ == "__main__":
    main()