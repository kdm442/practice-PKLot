from pathlib import Path

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageOps

from src.vehicle_layout import assign_vehicles, complete_layout, detect_vehicles, load_detector, recover_occupied_spaces
from src.painted_rows import marked_spaces
from src.parking_model import network, predict
from src.space_detector import SpaceDetector, find_spaces

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "examples/parking"
WEIGHTS = ROOT / "reports/experiments/spaces.pt"
COLORS = ["#087847", "#b92432"]


@st.cache_resource
def load_model():
    model = SpaceDetector()
    model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
    return model.eval()


def read_upload(file):
    if file.size > 10 * 1024 * 1024:
        raise ValueError("Выберите файл размером до 10 МБ.")
    with Image.open(file) as image:
        if image.format not in {"JPEG", "PNG"}:
            raise ValueError("Поддерживаются только JPEG и PNG.")
        if min(image.size) < 32:
            raise ValueError("Для поиска мест нужна фотография размером не менее 32 пикселей по каждой стороне.")
        if image.width * image.height > 16_000_000:
            raise ValueError("Разрешение слишком велико. Уменьшите снимок до 16 мегапикселей.")
        return ImageOps.exif_transpose(image).convert("RGB")


@st.cache_resource
def vehicle_detector():
    return load_detector(ROOT / "reports/experiments/vehicles.pth")


@st.cache_resource
def occupancy_classifier():
    model = network()
    model.load_state_dict(torch.load(ROOT / "reports/experiments/cnn.pt", map_location="cpu", weights_only=True))
    return model.eval()


def analyze_parking(image):
    boxes = marked_spaces(image)
    regular_layout = bool(boxes)
    if boxes:
        labels = predict(occupancy_classifier(), [image.crop(box) for box in boxes])
        probabilities = [score if label else 1-score for label, score in labels]
    else:
        boxes, probabilities = find_spaces(load_model(), image)
    cars = detect_vehicles(vehicle_detector(), image)
    boxes, probabilities = complete_layout(boxes, probabilities, cars, image.size)
    if not regular_layout:
        boxes, probabilities = recover_occupied_spaces(boxes, probabilities, cars, image.size)
    matches = assign_vehicles(boxes, cars)
    results = [(int(matched or probability >= .5), None)
               for (matched, _), probability in zip(matches, probabilities)]
    return boxes, results


def display_analysis(image, analysis):
    boxes, results = analysis
    if boxes:
        show_result(image, boxes, results)
    else:
        st.warning("На фотографии не удалось уверенно выделить парковочные места.")
        st.image(image)


def show_result(image, boxes, results):
    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    for number, (box, (label, _)) in enumerate(zip(boxes, results), 1):
        color = COLORS[label]
        x, y = box[:2]
        draw.rectangle(box, outline=color, width=2)
        text = str(number)
        draw.rectangle(draw.textbbox((x, y), text), fill=color)
        draw.text((x, y), text, fill="white")
    occupied = sum(label for label, _ in results)
    total, free, busy = st.columns(3)
    total.metric("Всего мест", len(boxes))
    free.metric("Свободно", len(boxes) - occupied)
    busy.metric("Занято", occupied)
    st.image(frame, caption="Зелёный — свободно, красный — занято. Цифры обозначают места.")


def toggle_demo():
    st.session_state.show_demo = not st.session_state.get("show_demo", False)


def clear_result():
    st.session_state.pop("photo_result", None)


def main():
    st.set_page_config(page_title="Проверка парковки")
    st.html('<style>[data-testid="stAppDeployButton"] { display: none; }</style>')
    st.title("Проверка парковки")
    demo, single = st.tabs(["Пример парковки", "Проверить свою парковку"])
    with demo:
        st.write("Автоматический поиск мест на снимке PKLot.")
        demo_label = "Скрыть пример парковки" if st.session_state.get("show_demo") else "Показать пример парковки"
        st.button(demo_label, key="toggle_demo", on_click=toggle_demo)
        if st.session_state.get("show_demo"):
            try:
                with Image.open(DEMO / "parking.jpg") as source:
                    frame = source.convert("RGB")
                if "automatic_demo_result" not in st.session_state:
                    st.session_state.automatic_demo_result = analyze_parking(frame)
                display_analysis(frame, st.session_state.automatic_demo_result)
            except (OSError, ValueError, KeyError, RuntimeError):
                st.error("Не удалось обработать пример. Проверьте фото примера и файлы моделей.")
    with single:
        file = st.file_uploader("Загрузите фото парковки, до 10 МБ", type=["jpg", "jpeg", "png"], on_change=clear_result)
        image = None
        if file is not None:
            try:
                image = read_upload(file)
            except ValueError as exc:
                st.error(str(exc))
            except (OSError, SyntaxError, Image.DecompressionBombError):
                st.error("Не удалось прочитать изображение. Выберите исправный JPEG или PNG.")
        process = st.button("Обработать фото", disabled=image is None, type="primary")
        if image is None:
            return
        if process:
            clear_result()
            try:
                with st.spinner("Ищем парковочные места и машины…"):
                    st.session_state.photo_result = analyze_parking(image)
            except (OSError, ValueError, KeyError, RuntimeError) as exc:
                st.error(f"Ошибка загрузки или выполнения модели: {exc}")
                return
        if "photo_result" in st.session_state:
            display_analysis(image, st.session_state.photo_result)
        else:
            st.image(image, caption="Загруженная парковка")


if __name__ == "__main__":
    main()
