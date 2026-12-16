"""
train.py - Простой интерфейс отладки маршрута.
Все параметры алгоритма — дефолтные.
"""

import json
import os
import time

import cv2
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from generator import find_path_vision_cone, generate_video
from PIL import Image

st.set_page_config(layout="wide", page_title="🔍 Отладка маршрута")

# ==========================================
# НАСТРОЙКИ
# ==========================================
IMAGES_DIR = "images"
RESULTS_DIR = "results"
CONFIGS_FILE = "images/bckg_info.json"  # ✅ Вынесли в константу

st.title("🔍 Отладка алгоритма Vision Cone")
st.caption("Поиск пути по карте с дефолтными параметрами")

# ==========================================
# ВЫБОР КАРТИНКИ
# ==========================================
if os.path.exists(IMAGES_DIR):
    available_images = [
        f
        for f in os.listdir(IMAGES_DIR)
        if f.lower().endswith((".png", ".jpg", ".jpeg"))
    ]
else:
    available_images = []
    st.error(f"❌ Папка '{IMAGES_DIR}' не найдена!")
    st.stop()

selected_image = st.selectbox("📷 Картинка маршрута", available_images, index=0)
image_path = os.path.join(IMAGES_DIR, selected_image)

# ==========================================
# ЗАГРУЗКА КОНФИГОВ ИЗ JSON
# ==========================================
if os.path.exists(CONFIGS_FILE):
    with open(CONFIGS_FILE, encoding="utf-8") as fin:
        CONFIGS = json.load(fin)

    # ✅ Приводим списки к кортежам
    for cfg in CONFIGS:
        cfg["start"] = tuple(cfg["start"])
        cfg["end"] = tuple(cfg["end"])
else:
    CONFIGS = []
    st.warning(
        f"⚠️ Файл конфигурации '{CONFIGS_FILE}' не найден. Координаты будут дефолтными."
    )


# ==========================================
# ПОИСК КОНФИГА ДЛЯ ВЫБРАННОЙ КАРТИНКИ
# ==========================================
def find_config_for_image(image_name, configs):
    """Находит конфиг по имени файла картинки."""
    for cfg in configs:
        # Сравниваем только имя файла, без пути
        cfg_image = os.path.basename(cfg.get("image", ""))
        if cfg_image == image_name:
            return cfg
    return None


current_config = find_config_for_image(selected_image, CONFIGS)

# ==========================================
# ИНИЦИАЛИЗАЦИЯ КООРДИНАТ
# ==========================================
img_pil = Image.open(image_path)
img_w, img_h = img_pil.size

# ✅ Сначала инициализируем session_state
if "coords" not in st.session_state:
    st.session_state.coords = {}

if "last_image" not in st.session_state:
    st.session_state.last_image = None

# ✅ Сбрасываем координаты при смене картинки
if st.session_state.last_image != selected_image:
    if current_config:
        # Берём координаты из конфига
        st.session_state.coords["start"] = current_config["start"]
        st.session_state.coords["end"] = current_config["end"]
        st.success(
            f"✅ Загружены координаты из конфига: {current_config.get('name', selected_image)}"
        )
    else:
        # Дефолтные значения если конфига нет
        st.session_state.coords["start"] = (int(img_w * 0.15), int(img_h * 0.5))
        st.session_state.coords["end"] = (int(img_w * 0.85), int(img_h * 0.5))
        st.warning(
            f"⚠️ Конфиг для '{selected_image}' не найден. Использованы дефолтные координаты."
        )

    st.session_state.last_image = selected_image


# ==========================================
# ПОЛЯ ВВОДА КООРДИНАТ
# ==========================================
def clamp(value, max_val):
    return max(0, min(int(value), max_val))


cur_start = st.session_state.coords["start"]
cur_end = st.session_state.coords["end"]

col1, col2, col3, col4 = st.columns(4)
with col1:
    start_x = st.number_input("Старт X", 0, img_w, clamp(cur_start[0], img_w))
with col2:
    start_y = st.number_input("Старт Y", 0, img_h, clamp(cur_start[1], img_h))
with col3:
    end_x = st.number_input("Финиш X", 0, img_w, clamp(cur_end[0], img_w))
with col4:
    end_y = st.number_input("Финиш Y", 0, img_h, clamp(cur_end[1], img_h))

# ✅ Создаём переменные start_point и end_point
start_point = (int(start_x), int(start_y))
end_point = (int(end_x), int(end_y))

# Сохраняем в сессию
st.session_state.coords["start"] = start_point
st.session_state.coords["end"] = end_point

st.caption(f"📐 Размер картинки: {img_w}×{img_h} px")


# ==========================================
# ПОИСК ПУТИ
# ==========================================
@st.cache_data(show_spinner="🔍 Ищем путь...")
def cached_find_path(img_path, start, end):
    t0 = time.time()
    path = find_path_vision_cone(img_path, start, end)
    elapsed = time.time() - t0
    return path, elapsed


try:
    path, elapsed = cached_find_path(image_path, start_point, end_point)
except Exception as e:
    st.error(f"❌ Ошибка поиска пути: {e}")
    st.stop()

# Статистика
col1, col2 = st.columns(2)
col1.metric("Точек пути", len(path))
col2.metric("Время поиска", f"{elapsed:.2f} сек")

# ==========================================
# ВИЗУАЛИЗАЦИЯ
# ==========================================

st.subheader("📊 Результаты")

# Загружаем картинку для отображения

img_cv = cv2.imread(image_path)
img_rgb = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)

fig1, ax1 = plt.subplots(figsize=(16, 9))
ax1.imshow(img_rgb)
ax1.plot(path[:, 0], path[:, 1], "r-", linewidth=3, label="Путь Vision Cone")
ax1.plot(*start_point, "go", markersize=18, label="Старт")
ax1.plot(*end_point, "b^", markersize=18, label="Финиш")
ax1.set_title(f"Путь Vision Cone: {len(path)} точек, {elapsed:.3f} сек")
ax1.legend(loc="upper right", fontsize=12)
ax1.axis("off")
plt.tight_layout()
st.pyplot(fig1)
plt.close(fig1)

# ==========================================
# ГЕНЕРАЦИЯ ВИДЕО
# ==========================================
st.markdown("---")
st.subheader("🎬 Генерация видео")

if st.button("🎬 Сгенерировать видео", type="primary"):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    base_name = os.path.splitext(selected_image)[0]
    output_path = os.path.join(RESULTS_DIR, f"{base_name}_video.mp4")

    with st.spinner("⏳ Рендеринг... ~50 секунд"):
        try:
            metadata = generate_video(
                image_path=image_path,
                start_point=start_point,
                end_point=end_point,
                output_path=output_path,
            )
            st.success(
                f"✅ Видео готово за {metadata['total_time_sec']} сек "
                f"({metadata['file_size_mb']} МБ)"
            )
            st.video(output_path)

            with open(output_path, "rb") as f:
                st.download_button(
                    "⬇️ Скачать MP4",
                    f.read(),
                    file_name=os.path.basename(output_path),
                    mime="video/mp4",
                )
        except Exception as e:
            st.error(f"❌ Ошибка: {e}")

# ==========================================
# КОНФИГ ДЛЯ test_pipeline.py
# ==========================================
st.markdown("---")
st.subheader("💾 Конфигурация для test_pipeline.py")

base_name = os.path.splitext(selected_image)[0]
config = {
    "name": base_name,
    "image": image_path,
    "start": list(start_point),
    "end": list(end_point),
    "output": f"results/{base_name}_video.mp4",
    "distance_km": 700,
    "time_min": 540,
    "n_frames": 100,
}
st.code(
    f"CONFIG = {json.dumps(config, ensure_ascii=False, indent=4)}", language="python"
)
