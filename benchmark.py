"""
benchmark.py - Простой бенчмарк алгоритма поиска пути.
"""

import json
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


def generate_html_report(df, output_path="benchmark_report.html"):
    """Генерирует HTML-отчёт из шаблона."""
    # Путь к шаблону (относительно этого файла)
    template_path = Path(__file__).parent / "res" / "templates" / "report.html"

    with open(template_path, "r", encoding="utf-8") as f:
        html = f.read()

    # Сводные метрики
    total = len(df)
    success_rate = df["success"].mean() * 100
    avg_coverage = df["coverage"].mean() * 100
    avg_error = df["avg_error_px"].mean()
    avg_time = df["time_sec"].mean()

    # Цветовые классы для метрик
    success_class = "good" if success_rate >= 80 else "bad"
    coverage_class = "good" if avg_coverage >= 80 else "warn"
    error_class = "good" if avg_error < 15 else "bad"

    # Данные для графиков (JSON-строки)
    coverage_labels = json.dumps([str(int(s)) for s in df["seed"]])
    coverage_values = json.dumps([round(c * 100, 1) for c in df["coverage"]])
    time_labels = json.dumps([str(int(s)) for s in df["seed"]])
    time_values = json.dumps([round(t, 3) for t in df["time_sec"]])

    # Таблица худших 20
    table_rows = ""
    for _, row in df.nlargest(20, "avg_error_px").iterrows():
        status_icon = "✅" if row["success"] else "❌"
        table_rows += f"""
        <tr>
            <td>{int(row["seed"])}</td>
            <td>{row["coverage"] * 100:.1f}%</td>
            <td>{row["avg_error_px"]:.2f}px</td>
            <td>{row["time_sec"]:.3f}s</td>
            <td>{status_icon}</td>
        </tr>"""

    # Заменяем плейсхолдеры
    replacements = {
        "{{TOTAL}}": str(total),
        "{{SUCCESS_RATE}}": f"{success_rate:.1f}",
        "{{SUCCESS_CLASS}}": success_class,
        "{{AVG_COVERAGE}}": f"{avg_coverage:.1f}",
        "{{COVERAGE_CLASS}}": coverage_class,
        "{{AVG_ERROR}}": f"{avg_error:.2f}",
        "{{ERROR_CLASS}}": error_class,
        "{{AVG_TIME}}": f"{avg_time:.3f}",
        "{{COVERAGE_LABELS}}": coverage_labels,
        "{{COVERAGE_VALUES}}": coverage_values,
        "{{TIME_LABELS}}": time_labels,
        "{{TIME_VALUES}}": time_values,
        "{{TABLE_ROWS}}": table_rows,
        "{{TIMESTAMP}}": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
    }

    for placeholder, value in replacements.items():
        html = html.replace(placeholder, value)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"💾 HTML-отчёт сохранён: {output_path}")
    return output_path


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
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Отчёт сохранён: {save_path}")

        # Генерируем HTML-отчёт
        html_path = save_path.replace(".csv", ".html")
        generate_html_report(df, html_path)

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--num", type=int, default=100)
    parser.add_argument("--save", default="benchmark_report.csv")
    args = parser.parse_args()

    run_benchmark(args.num, args.save)
