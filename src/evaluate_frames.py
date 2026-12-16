"""Проверка всего приложения на двух случайных кадрах каждого тестового дня."""
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app import DEMO, analyze_parking, annotated_image, load_model, occupancy_classifier, vehicle_detector
from src.vehicle_layout import count_vehicles


def test_frames():
    frames = pd.read_csv(ROOT / "reports/data_audit/frames_by_day.csv")
    test = frames[frames.split == "test"]
    assert set(test.date).isdisjoint(frames[frames.split != "test"].date)
    sample = test.groupby("date").sample(n=2, random_state=42).copy()
    demo = (DEMO / "parking.jpg").read_bytes()
    if any((ROOT / path).read_bytes() == demo for path in sample.image_path):
        raise ValueError("В выборку попал демонстрационный кадр")
    return sample


def annotations(frames):
    result = {}
    for source, group in frames.groupby("source_split"):
        data = json.loads((ROOT / "data/pklot" / source / "_annotations.coco.json").read_text())
        selected = {i: [] for i in group.image_id}
        categories = {c["id"]: c["name"] for c in data["categories"]}
        for obj in data["annotations"]:
            i = obj["image_id"]
            if i in selected and categories[obj["category_id"]] in ("space-empty", "space-occupied"):
                x, y, w, h = obj["bbox"]
                selected[i].append([x, y, x + w, y + h])
        for row in group.itertuples():
            assert len(selected[row.image_id]) == row.empty + row.occupied
            result[row.image_path] = selected[row.image_id]
    return result


def matched_count(actual, predicted):
    if not actual or not predicted:
        return 0
    iou = box_iou(torch.tensor(actual, dtype=torch.float32),
                  torch.tensor(predicted, dtype=torch.float32)).numpy()
    # Максимальное число пар с IoU >= 0,5. Каждая рамка участвует только один раз.
    valid = iou >= .5
    rows, cols = linear_sum_assignment(valid, maximize=True)
    return int(valid[rows, cols].sum())


def main():
    frames = test_frames()
    truth = annotations(frames)
    load_model()
    vehicle_detector()
    occupancy_classifier()
    with Image.open(DEMO / "parking.jpg") as source:
        analyze_parking(source.convert("RGB"))
    rows = []
    for frame in frames.itertuples():
        start = perf_counter()
        with Image.open(ROOT / frame.image_path) as source:
            image = ImageOps.exif_transpose(source).convert("RGB")
        boxes, labels, cars, types = analyze_parking(image)
        if boxes:
            annotated_image(image, boxes, labels)
        elif len(cars):
            annotated_image(image, cars, types, vehicles=True)
        counts = count_vehicles(types)
        elapsed = perf_counter() - start
        rows.append(dict(image_path=frame.image_path, date=frame.date,
                         actual=frame.empty + frame.occupied, predicted=len(boxes),
                         occupied=frame.occupied, predicted_occupied=sum(labels),
                         matched=matched_count(truth[frame.image_path], boxes),
                         car=counts[3], motorcycle=counts[4], bus=counts[6], truck=counts[8],
                         seconds=round(elapsed, 4)))
        print(f"{len(rows)}/{len(frames)}  {frame.date}  {len(boxes)} мест  {elapsed:.2f} с", flush=True)
    df = pd.DataFrame(rows)
    error = df.predicted - df.actual
    busy_error = df.predicted_occupied - df.occupied
    metrics = dict(frames=len(df), days=df.date.nunique(), seed=42, threads=torch.get_num_threads(),
                   total_mae=error.abs().mean(), occupied_mae=busy_error.abs().mean(),
                   free_mae=(error-busy_error).abs().mean(), overestimated=int((error > 0).sum()),
                   underestimated=int((error < 0).sum()), exact=int((error == 0).sum()),
                   localization_f1=2 * df.matched.sum() / (df.actual.sum() + df.predicted.sum()),
                   mean_seconds=df.seconds.mean(), median_seconds=df.seconds.median(),
                   min_seconds=df.seconds.min(), max_seconds=df.seconds.max())
    output = ROOT / "reports/final"
    output.mkdir(exist_ok=True, parents=True)
    df.to_csv(output / "frames.csv", index=False)
    serialized = json.dumps(metrics, ensure_ascii=False, indent=2)
    (output / "frames.json").write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()
