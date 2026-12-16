from pathlib import Path
from pickle import UnpicklingError

import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont, ImageOps

from src.vehicle_layout import VEHICLE_TYPES, assign_vehicles, count_vehicles, detect_vehicles, load_detector
from src.painted_rows import marked_spaces
from src.parking_model import network, predict
from src.space_detector import SpaceDetector, find_spaces

ROOT = Path(__file__).resolve().parent
DEMO = ROOT / "examples/parking"
WEIGHTS = ROOT / "reports/experiments/spaces.pt"
COLORS = ["#087847", "#b92432"]
VEHICLE_COLORS = {3: "#1055a2", 4: "#8644ac", 6: "#a45100", 8: "#086e77"}
MODEL_ERRORS = (OSError, ValueError, KeyError, RuntimeError, EOFError, UnpicklingError)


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
    if boxes:
        labels = predict(occupancy_classifier(), [image.crop(box) for box in boxes])
        probabilities = [score if label else 1-score for label, score in labels]
    else:
        boxes, probabilities = find_spaces(load_model(), image)
    # Транспорт на проезде не должен создавать новые парковочные места.
    cars, types = detect_vehicles(vehicle_detector(), image, return_labels=True)
    matches = assign_vehicles(boxes, cars)
    occupied = [int(matched or probability >= .5)
                for (matched, _), probability in zip(matches, probabilities)]
    return boxes, occupied, cars, types


def annotated_image(image, boxes, labels, vehicles=False):
    frame = image.copy()
    draw = ImageDraw.Draw(frame)
    scale = max(1, max(image.size) / 800)
    font = ImageFont.load_default(size=round(11 * scale))
    for number, (box, label) in enumerate(zip(boxes, labels), 1):
        color = VEHICLE_COLORS[label] if vehicles else COLORS[label]
        x, y, right, bottom = map(round, box)
        draw.rectangle((x, y, right, bottom), outline=color, width=round(2 * scale))
        text = str(number)
        draw.rectangle(draw.textbbox((x, y), text, font=font), fill=color)
        draw.text((x, y), text, fill="white", font=font)
    return frame


def display_analysis(image, analysis, key):
    boxes, labels, cars, types = analysis
    if boxes:
        occupied = sum(labels)
        total, free, busy = st.columns(3)
        total.metric("Всего мест", len(boxes))
        free.metric("Свободно", len(boxes) - occupied)
        busy.metric("Занято", occupied)
    else:
        st.warning("На фотографии не удалось уверенно выделить парковочные места.")

    counts = count_vehicles(types)
    st.markdown(f"**Транспорт на всём снимке · {sum(counts.values())}**")
    for column, (category, name) in zip(st.columns(4), VEHICLE_TYPES.items()):
        column.metric("Легковые" if category == 3 else name, counts[category])
    st.caption("Транспорт на проездах также входит в подсчёт. Число машин и занятых мест может различаться.")
    vehicles = not boxes
    if boxes and len(cars):
        vehicles = st.radio("Разметка на фото", ["Места", "Транспорт"], horizontal=True,
                            key=key, label_visibility="collapsed") == "Транспорт"
    if vehicles:
        if len(cars):
            st.image(annotated_image(image, cars, types, vehicles=True))
            st.markdown(" &nbsp; ".join(
                f'<span style="color:{VEHICLE_COLORS[i]}">■</span> {name}'
                for i, name in VEHICLE_TYPES.items() if counts[i]), unsafe_allow_html=True)
        else:
            st.image(image)
    else:
        st.image(annotated_image(image, boxes, labels),
                 caption="Зелёный — свободно, красный — занято. Цифры обозначают места.")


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
        st.write("Поиск парковочных мест и подсчёт транспорта на снимке PKLot.")
        demo_label = "Скрыть пример парковки" if st.session_state.get("show_demo") else "Показать пример парковки"
        st.button(demo_label, key="toggle_demo", on_click=toggle_demo)
        if st.session_state.get("show_demo"):
            try:
                with Image.open(DEMO / "parking.jpg") as source:
                    frame = source.convert("RGB")
                if "automatic_demo_result" not in st.session_state:
                    st.session_state.automatic_demo_result = analyze_parking(frame)
                display_analysis(frame, st.session_state.automatic_demo_result, "demo_view")
            except MODEL_ERRORS:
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
            except MODEL_ERRORS:
                st.error("Не удалось обработать фото. Проверьте файлы моделей и попробуйте ещё раз.")
                return
        if "photo_result" in st.session_state:
            display_analysis(image, st.session_state.photo_result, "photo_view")
        else:
            st.image(image, caption="Загруженная парковка")


if __name__ == "__main__":
    main()
