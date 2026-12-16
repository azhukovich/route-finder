import os

import streamlit as st
from PIL import Image
from streamlit_image_coordinates import streamlit_image_coordinates

# ✅ Расширяем страницу на всю ширину
st.set_page_config(layout="wide", page_title="Разметка маршрута")

# Настройки отображения
DISPLAY_WIDTH = 1200  # Ширина картинки в браузере (подберите под свой экран)

if not os.path.exists("background.png"):
    st.error("❌ Файл 'background.png' не найден!")
    st.stop()

st.title("📍 Разметка маршрута")
st.caption(
    f"Кликните по железной дороге. Картинка отображается в размере {DISPLAY_WIDTH}px, "
    "но координаты сохраняются в оригинальном разрешении!"
)

# Загружаем оригинал для получения реальных размеров
original = Image.open("background.png")
orig_w, orig_h = original.size

# ✅ Пересчитываем ширину так, чтобы сохранить пропорции
display_height = int(orig_h * (DISPLAY_WIDTH / orig_w))
resized = original.resize((DISPLAY_WIDTH, display_height), Image.LANCZOS)

# Коэффициент для пересчёта координат обратно в оригинал
scale_x = orig_w / DISPLAY_WIDTH
scale_y = orig_h / display_height

# Инициализация
if "marked_points" not in st.session_state:
    st.session_state.marked_points = []

# Показываем уменьшенную картинку
clicked = streamlit_image_coordinates(resized, key="map_clicker", width=DISPLAY_WIDTH)

if clicked is not None:
    # ✅ Пересчёт координат из отображаемого размера в оригинальный
    x = int(clicked["x"] * scale_x)
    y = int(clicked["y"] * scale_y)

    # Защита от дубликатов
    if not any(
        abs(p[0] - x) < 10 and abs(p[1] - y) < 10
        for p in st.session_state.marked_points
    ):
        st.session_state.marked_points.append((x, y))
        st.success(f"✅ Точка #{len(st.session_state.marked_points)}: ({x}, {y})")
        st.rerun()

# Отображаем список
if st.session_state.marked_points:
    st.subheader("📋 Точки маршрута (в оригинальных координатах):")
    for i, point in enumerate(st.session_state.marked_points, 1):
        st.write(f"{i}. {point}")

    st.code(f"ROUTE_KEYPOINTS = {st.session_state.marked_points}", language="python")
    st.info("Скопируйте этот список в основной скрипт `train.py`")

# Кнопки
col1, col2 = st.columns(2)
with col1:
    if st.button("↩️ Отменить последнюю"):
        if st.session_state.marked_points:
            st.session_state.marked_points.pop()
            st.rerun()

with col2:
    if st.button("🗑️ Очистить все"):
        st.session_state.marked_points = []
        st.rerun()
