import json

"""
test_pipeline.py - Скрипт для тестирования и пакетной генерации видео.
Запускается из командной строки, без Streamlit.
"""

from generator import batch_generate

# Конфигурация всех маршрутов для генерации
CONFIGS = [
    {
        "name": "Минск → Москва",
        "image": "images/background1.png",
        "start": (525, 851),
        "end": (2199, 693),
        "output": "results/minsk_moscow.mp4",
        "distance_km": 700,
        "time_min": 540,
        "n_frames": 100,
    },
    {
        "name": "Париж → Берлин",
        "image": "images/background2.png",
        "start": (300, 600),
        "end": (1800, 500),
        "output": "results/paris_berlin.mp4",
        "distance_km": 1050,
        "time_min": 480,
        "n_frames": 120,
    },
]

with open("images/bckg_info.json", encoding="utf-8") as fin:
    CONFIGS = json.load(fin)

for cfg in CONFIGS:
    cfg["start"] = tuple(cfg["start"])
    cfg["end"] = tuple(cfg["end"])

# fin = open("images/bckg_info.txt")
# for i, line in enumerate(fin):
#     print(line)
#     image_read, start_read, end_read = fin.readline
#     CONFIGS[i]["image"] = image_read
#     CONFIGS[i]["start"] = start_read
#     CONFIGS[i]["end"] = end_read


if __name__ == "__main__":
    print("🚂 Запуск пакетной генерации видео...")
    results = batch_generate(CONFIGS, results_dir="results")

    print("\n" + "=" * 60)
    print("📊 Итоговая статистика:")
    print("=" * 60)

    total_time = sum(r.get("total_time_sec", 0) for r in results if "error" not in r)
    success_count = sum(1 for r in results if "error" not in r)
    error_count = sum(1 for r in results if "error" in r)

    print(f"✅ Успешно: {success_count}")
    print(f"❌ Ошибок: {error_count}")
    print(f"⏱️ Общее время: {total_time:.1f} сек ({total_time / 60:.1f} мин)")
