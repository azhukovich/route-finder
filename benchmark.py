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


def generate_html_report(df, output_path="benchmark_report.html"):
    """Генерирует красивый HTML-отчёт из DataFrame."""

    # Сводные метрики
    total = len(df)
    success_rate = df["success"].mean() * 100
    avg_coverage = df["coverage"].mean() * 100
    avg_error = df["avg_error_px"].mean()
    avg_time = df["time_sec"].mean()

    # Данные для графика покрытия по seed
    coverage_data = df[["seed", "coverage"]].to_dict("records")
    coverage_labels = [str(r["seed"]) for r in coverage_data]
    coverage_values = [round(r["coverage"] * 100, 1) for r in coverage_data]

    # Данные для графика времени
    time_data = df[["seed", "time_sec"]].to_dict("records")
    time_labels = [str(r["seed"]) for r in time_data]
    time_values = [round(r["time_sec"], 3) for r in time_data]

    # Таблица результатов (топ-20 по ошибке)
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

    html = f"""<!DOCTYPE html>
<html lang="ru">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>📊 Benchmark Report</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
<style>
  :root {{
    --bg: #0f172a;
    --bg-card: #1e293b;
    --text: #e2e8f0;
    --text-muted: #94a3b8;
    --accent: #38bdf8;
    --accent-2: #a78bfa;
    --success: #22c55e;
    --danger: #ef4444;
    --warning: #eab308;
    --border: #334155;
  }}
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{
    font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.6;
    padding: 2rem 1rem;
  }}
  .container {{ max-width: 1200px; margin: 0 auto; }}
  header {{
    text-align: center;
    padding: 2rem 0;
    border-bottom: 1px solid var(--border);
    margin-bottom: 2rem;
  }}
  header h1 {{
    font-size: 2.5rem;
    background: linear-gradient(135deg, var(--accent), var(--accent-2));
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 0.5rem;
  }}
  header p {{ color: var(--text-muted); }}
  
  .metrics {{
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
    gap: 1rem;
    margin-bottom: 2rem;
  }}
  .metric-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    text-align: center;
    transition: transform 0.2s;
  }}
  .metric-card:hover {{ transform: translateY(-2px); }}
  .metric-label {{
    color: var(--text-muted);
    font-size: 0.9rem;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 0.5rem;
  }}
  .metric-value {{
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--accent);
  }}
  .metric-value.good {{ color: var(--success); }}
  .metric-value.bad {{ color: var(--danger); }}
  .metric-value.warn {{ color: var(--warning); }}
  
  .charts {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 1.5rem;
    margin-bottom: 2rem;
  }}
  .chart-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
  }}
  .chart-card h3 {{
    color: var(--accent);
    margin-bottom: 1rem;
    font-size: 1.1rem;
  }}
  
  .table-section {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.5rem;
    overflow-x: auto;
  }}
  .table-section h3 {{
    color: var(--accent-2);
    margin-bottom: 1rem;
  }}
  table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.9rem;
  }}
  th, td {{
    padding: 0.7rem 1rem;
    text-align: left;
    border-bottom: 1px solid var(--border);
  }}
  th {{
    background: var(--bg);
    color: var(--accent);
    text-transform: uppercase;
    font-size: 0.8rem;
    letter-spacing: 1px;
  }}
  tr:hover td {{ background: rgba(56, 189, 248, 0.05); }}
  
  footer {{
    text-align: center;
    color: var(--text-muted);
    padding: 2rem 0 1rem;
    margin-top: 2rem;
    border-top: 1px solid var(--border);
    font-size: 0.9rem;
  }}
  
  @media (max-width: 768px) {{
    .charts {{ grid-template-columns: 1fr; }}
    header h1 {{ font-size: 1.8rem; }}
  }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>📊 Benchmark Report</h1>
    <p>Алгоритм: Vision Cone · {total} тестовых картинок</p>
  </header>
  
  <div class="metrics">
    <div class="metric-card">
      <div class="metric-label">Успешность</div>
      <div class="metric-value {"good" if success_rate >= 80 else "bad"}">{success_rate:.1f}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Покрытие</div>
      <div class="metric-value {"good" if avg_coverage >= 80 else "warn"}">{avg_coverage:.1f}%</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Средняя ошибка</div>
      <div class="metric-value {"good" if avg_error < 15 else "bad"}">{avg_error:.2f}px</div>
    </div>
    <div class="metric-card">
      <div class="metric-label">Время/картинку</div>
      <div class="metric-value">{avg_time:.3f}s</div>
    </div>
  </div>
  
  <div class="charts">
    <div class="chart-card">
      <h3>🎯 Покрытие по тестам (%)</h3>
      <canvas id="coverageChart"></canvas>
    </div>
    <div class="chart-card">
      <h3>⚡ Время выполнения (сек)</h3>
      <canvas id="timeChart"></canvas>
    </div>
  </div>
  
  <div class="table-section">
    <h3>📋 Худшие 20 результатов (по ошибке)</h3>
    <table>
      <thead>
        <tr>
          <th>Seed</th>
          <th>Покрытие</th>
          <th>Ошибка</th>
          <th>Время</th>
          <th>Статус</th>
        </tr>
      </thead>
      <tbody>
        {table_rows}
      </tbody>
    </table>
  </div>
  
  <footer>
    <p>Сгенерировано {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")} · Vision Cone Algorithm</p>
  </footer>
</div>

<script>
  const ctx1 = document.getElementById('coverageChart').getContext('2d');
  new Chart(ctx1, {{
    type: 'bar',
    data: {{
      labels: {coverage_labels},
      datasets: [{{
        label: 'Покрытие (%)',
        data: {coverage_values},
        backgroundColor: 'rgba(56, 189, 248, 0.6)',
        borderColor: '#38bdf8',
        borderWidth: 1,
        borderRadius: 4,
      }}]
    }},
    options: {{
      responsive: true,
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        y: {{ beginAtZero: true, max: 100, grid: {{ color: '#334155' }} }},
        x: {{ grid: {{ display: false }} }}
      }}
    }}
  }});
  
  const ctx2 = document.getElementById('timeChart').getContext('2d');
  new Chart(ctx2, {{
    type: 'line',
    data: {{
      labels: {time_labels},
      datasets: [{{
        label: 'Время (с)',
        data: {time_values},
        borderColor: '#a78bfa',
        backgroundColor: 'rgba(167, 139, 250, 0.1)',
        fill: true,
        tension: 0.3,
        pointRadius: 2,
      }}]
    }},
    options: {{
      responsive: true,
      plugins: {{ legend: {{ display: false }} }},
      scales: {{
        y: {{ beginAtZero: true, grid: {{ color: '#334155' }} }},
        x: {{ grid: {{ display: false }} }}
      }}
    }}
  }});
</script>
</body>
</html>"""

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
