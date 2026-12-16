"""
generator.py - Логика генерации анимации маршрута.
Можно импортировать и использовать вне Streamlit.
"""

import json
import os
import tempfile
import time

import cv2
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FFMpegWriter, FuncAnimation
from skimage.graph import route_through_array
from skimage.morphology import binary_closing, disk, skeletonize

# Путь к ffmpeg (можно переопределить при импорте)
FFMPEG_PATH = r"d:\_ff\bin\ffmpeg.exe"
mpl.rcParams["animation.ffmpeg_path"] = FFMPEG_PATH


def find_path_vision_cone(
    image_path, start_point, end_point, cone_length=50, cone_width=30, step_size=5
):
    """
    Алгоритм "человек идёт по тропинке".

    Args:
        image_path: путь к картинке
        start_point: (x, y) начальная точка
        end_point: (x, y) конечная точка
        cone_length: длина конуса зрения (пиксели вперёд)
        cone_width: ширина конуса (пиксели вбок)
        step_size: размер шага (пиксели за раз)
    """

    img = cv2.imread(image_path)
    img_hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, w = img.shape[:2]

    # Маска маршрута
    lower = np.array([10, 50, 20])
    upper = np.array([25, 200, 100])
    mask = cv2.inRange(img_hsv, lower, upper)

    # Начинаем со старта
    current = np.array(start_point, dtype=float)

    # Начальное направление: от старта к финишу
    direction = np.array(end_point) - np.array(start_point)
    direction = direction / np.linalg.norm(direction)

    path = [current.copy()]
    max_steps = 1000

    for step in range(max_steps):
        # Проверяем, достигли ли финиша
        if np.linalg.norm(current - np.array(end_point)) < step_size:
            path.append(np.array(end_point, dtype=float))
            break

        # 1. Строим конус (треугольник) впереди
        # Вершина конуса — текущая позиция
        # Основание — на расстоянии cone_length в направлении direction
        tip = current
        base_center = current + direction * cone_length

        # Два угла основания (перпендикулярно направлению)
        perpendicular = np.array([-direction[1], direction[0]])
        base_left = base_center - perpendicular * cone_width / 2
        base_right = base_center + perpendicular * cone_width / 2

        # 2. Создаём маску конуса
        cone_mask = np.zeros((h, w), dtype=np.uint8)
        triangle = np.array(
            [
                [int(tip[0]), int(tip[1])],
                [int(base_left[0]), int(base_left[1])],
                [int(base_right[0]), int(base_right[1])],
            ],
            np.int32,
        )
        cv2.fillPoly(cone_mask, [triangle], 255)

        # 3. Ищем маршрут внутри конуса
        route_in_cone = cv2.bitwise_and(mask, cone_mask)

        # 4. Находим центр масс маршрута в конусе
        moments = cv2.moments(route_in_cone)
        if moments["m00"] > 0:
            # Есть маршрут в конусе — идём к его центру
            center_x = moments["m10"] / moments["m00"]
            center_y = moments["m01"] / moments["m00"]
            target = np.array([center_x, center_y])
        else:
            # Нет маршрута в конусе — идём прямо (разрыв)
            target = base_center

        # 5. Двигаемся к цели
        move_direction = target - current
        move_direction = move_direction / np.linalg.norm(move_direction)
        current = current + move_direction * step_size

        # 6. Плавно поворачиваемся к новому направлению
        direction = direction * 0.7 + move_direction * 0.3  # сглаживание
        direction = direction / np.linalg.norm(direction)

        path.append(current.copy())

    return np.array(path, dtype=np.float32)


def generate_video(
    image_path,
    start_point,
    end_point,
    output_path,
    total_distance_km=700,
    total_time_min=540,
    n_frames=100,
    figsize=(16, 9),
    fps=12,
    bitrate=2000,
):
    """
    Генерирует видео анимации поезда.

    Args:
        image_path: путь к картинке
        start_point: (x, y) начальной точки
        end_point: (x, y) конечной точки
        output_path: путь для сохранения MP4
        total_distance_km: общее расстояние в км
        total_time_min: общее время в минутах
        n_frames: количество кадров
        figsize: размер фигуры (width, height)
        fps: кадров в секунду
        bitrate: битрейт видео

    Returns:
        dict с метаданными генерации
    """
    start_total = time.time()

    # Шаг 1: поиск пути
    start_skeleton = time.time()
    train_path, img_rgb, cost_map, skeleton = find_path_on_map(
        image_path, start_point, end_point
    )
    skeleton_time = time.time() - start_skeleton

    # Шаг 2: создание сцены
    fig, ax = plt.subplots(figsize=figsize)
    ax.imshow(img_rgb)
    ax.axis("off")

    dist_text = ax.text(
        0.02,
        0.95,
        "РАССТОЯНИЕ: 0 км",
        transform=ax.transAxes,
        fontsize=16,
        color="#5C3A21",
        fontfamily="monospace",
        fontweight="bold",
        ha="left",
        va="top",
        zorder=100,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#F5DEB3",
            edgecolor="#5C3A21",
            alpha=0.9,
        ),
    )

    time_text = ax.text(
        0.98,
        0.95,
        "ВРЕМЯ В ПУТИ: 00:00",
        transform=ax.transAxes,
        fontsize=16,
        color="#5C3A21",
        fontfamily="monospace",
        fontweight="bold",
        ha="right",
        va="top",
        zorder=100,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#F5DEB3",
            edgecolor="#5C3A21",
            alpha=0.9,
        ),
    )

    # Шаг 3: анимация
    frame_indices = np.linspace(0, len(train_path) - 1, n_frames).astype(int)
    train_marker = None

    def animate(i):
        nonlocal train_marker
        if train_marker is not None:
            train_marker.remove()

        progress = i / (n_frames - 1)
        current_dist = int(progress * total_distance_km)
        dist_text.set_text(f"РАССТОЯНИЕ: {current_dist} км")

        current_time_min = int(progress * total_time_min)
        hours = current_time_min // 60
        mins = current_time_min % 60
        time_text.set_text(f"ВРЕМЯ В ПУТИ: {hours:02d}:{mins:02d}")

        idx = frame_indices[i]
        x, y = train_path[idx]

        if idx < len(train_path) - 1:
            dx = train_path[idx + 1, 0] - x
            dy = train_path[idx + 1, 1] - y
            angle = np.degrees(np.arctan2(-dy, dx))
        else:
            angle = 0

        train_marker = ax.text(
            x,
            y,
            "🚂",
            fontsize=45,
            ha="center",
            va="center",
            rotation=angle,
            rotation_mode="anchor",
            zorder=50,
        )
        return train_marker, dist_text, time_text

    anim = FuncAnimation(fig, animate, frames=n_frames, interval=80, blit=False)

    # Шаг 4: рендеринг
    start_video = time.time()
    writer = FFMpegWriter(fps=fps, bitrate=bitrate, extra_args=["-pix_fmt", "yuv420p"])

    try:
        anim.save(output_path, writer=writer)
        video_time = time.time() - start_video

        file_size_mb = os.path.getsize(output_path) / (1024 * 1024)
        total_time = time.time() - start_total

        metadata = {
            "image": image_path,
            "start_point": start_point,
            "end_point": end_point,
            "output": output_path,
            "n_frames": n_frames,
            "path_points": len(train_path),
            "skeleton_time_sec": round(skeleton_time, 2),
            "video_time_sec": round(video_time, 2),
            "total_time_sec": round(total_time, 2),
            "file_size_mb": round(file_size_mb, 2),
        }

        return metadata

    except Exception as e:
        raise RuntimeError(f"Ошибка рендеринга: {e}")
    finally:
        plt.close(fig)


def batch_generate(configs, results_dir="results"):
    """
    Пакетная генерация видео для нескольких картинок.

    Args:
        configs: список словарей с параметрами для каждого видео
        results_dir: папка для сохранения результатов

    Returns:
        список метаданных всех генераций
    """
    os.makedirs(results_dir, exist_ok=True)
    all_metadata = []

    for i, config in enumerate(configs, 1):
        print(f"\n{'=' * 60}")
        print(f"Генерация {i}/{len(configs)}: {config.get('name', 'Без имени')}")
        print(f"{'=' * 60}")

        try:
            metadata = generate_video(
                image_path=config["image"],
                start_point=config["start"],
                end_point=config["end"],
                output_path=config["output"],
                total_distance_km=config.get("distance_km", 700),
                total_time_min=config.get("time_min", 540),
                n_frames=config.get("n_frames", 100),
            )
            metadata["name"] = config.get("name", f"video_{i}")
            all_metadata.append(metadata)

            print(
                f"✅ Успешно: {metadata['total_time_sec']} сек, {metadata['file_size_mb']} МБ"
            )

        except Exception as e:
            print(f"❌ Ошибка: {e}")
            all_metadata.append(
                {"name": config.get("name", f"video_{i}"), "error": str(e)}
            )

    # Сохраняем метаданные в JSON
    metadata_path = os.path.join(results_dir, "metadata.json")
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(all_metadata, f, ensure_ascii=False, indent=2)

    print(f"\n📊 Метаданные сохранены: {metadata_path}")
    return all_metadata


if __name__ == "__main__":
    # Пример использования
    configs = [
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
        # Добавьте другие маршруты...
    ]

    batch_generate(configs)
