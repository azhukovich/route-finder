"""
benchmark.py - Простой бенчмарк алгоритма поиска пути.
"""

import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from generator import find_path_vision_cone


def generate_test_image(seed, width=1000, height=600):
    """Генерирует тестовую картинку с маршрутом."""
    rng = np.random.default_rng(seed)
    img = np.ones((height, width, 3), dtype=np.uint8) * 230

    # Извилистый маршрут
    points = []
    x = int(width * 0.1)
    y = int(height * 0.5)

    for _ in range(15):
        x += int(rng.integers(40, 80))
        y += int(rng.integers(-50, 50))
        y = max(50, min(height - 50, y))
        x = min(width - 50, x)
        points.append((x, y))

    # Рисуем маршрут
    pts = np.array(points, np.int32).reshape((-1, 1, 2))
    cv2.polylines(img, [pts], False, (139, 90, 43), 10)

    return img, points[0], points[-1], points


def compute_metrics(found_path, gt_points):
    """Считает метрики."""
    if found_path is None or len(found_path) < 2:
        return {"coverage": 0.0, "avg_error_px": 999.0, "success": False}

    gt_array = np.array(gt_points, dtype=float)
    gt_interp = np.linspace(gt_array[0], gt_array[-1], 100)

    distances = []
    for gt_pt in gt_interp:
        dists = np.sqrt(np.sum((found_path - gt_pt) ** 2, axis=1))
        distances.append(dists.min())

    distances = np.array(distances)
    coverage = float(np.mean(distances < 20))
    avg_error = float(np.mean(distances))
    success = coverage > 0.7 and avg_error < 30

    return {
        "coverage": round(coverage, 3),
        "avg_error_px": round(avg_error, 2),
        "success": success,
    }


def run_benchmark(num_images=100, save_path="benchmark_report.csv"):
    """Запускает бенчмарк."""
    print(f"🧪 Запуск бенчмарка на {num_images} картинках...")

    results = []
    total_start = time.time()

    for seed in range(num_images):
        img, start, end, gt_points = generate_test_image(seed)

        # Сохраняем временно
        tmp_dir = Path(tempfile.gettempdir())
        tmp_path = tmp_dir / f"test_{seed}.png"
        cv2.imwrite(tmp_path, img)

        t0 = time.time()
        try:
            path = find_path_vision_cone(tmp_path, start, end)
            elapsed = time.time() - t0

            metrics = compute_metrics(path, gt_points)
            metrics["seed"] = seed
            metrics["time_sec"] = round(elapsed, 3)
            results.append(metrics)

            status = "✅" if metrics["success"] else "⚠️ "
            print(
                f"{status} seed={seed:3d} | coverage={metrics['coverage'] * 100:5.1f}% | error={metrics['avg_error_px']:6.2f}px | time={elapsed:.3f}s"
            )

        except Exception as e:
            elapsed = time.time() - t0
            results.append(
                {
                    "seed": seed,
                    "coverage": 0.0,
                    "avg_error_px": 999.0,
                    "success": False,
                    "time_sec": round(elapsed, 3),
                    "error": str(e),
                }
            )
            print(f"❌ seed={seed}: {e}")

    total_time = time.time() - total_start

    # Сводка
    df = pd.DataFrame(results)
    print(f"\n{'=' * 60}")
    print(f"📊 РЕЗУЛЬТАТЫ")
    print(f"{'=' * 60}")
    print(f"Всего: {len(df)}")
    print(f"Успешность: {df['success'].mean() * 100:.1f}%")
    print(f"Покрытие (среднее): {df['coverage'].mean() * 100:.1f}%")
    print(f"Ошибка (средняя): {df['avg_error_px'].mean():.2f}px")
    print(f"Время (среднее): {df['time_sec'].mean():.3f}s")
    print(f"Общее время: {total_time:.1f}s")
    print(f"{'=' * 60}")

    # Сохраняем CSV
    df.to_csv(save_path, index=False)
    print(f"💾 Отчёт сохранён: {save_path}")

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=100)
    parser.add_argument("--save", default="benchmark_report.csv")
    args = parser.parse_args()

    run_benchmark(args.num, args.save)
