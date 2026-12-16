"""Итоговая оценка сохранённых моделей на фрагментах тестовых дней PKLot."""
import hashlib
import json
import platform

import joblib
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

if __package__:
    from .baseline import MODEL, ROOT, load_split
    from .parking_model import network
else:
    from baseline import MODEL, ROOT, load_split
    from parking_model import network


def metrics(rows, predicted):
    p, r, f, _ = precision_recall_fscore_support(
        rows.label, predicted, average="binary", pos_label=1, zero_division=0)
    return {
        "accuracy": accuracy_score(rows.label, predicted),
        "precision": p, "recall": r, "f1": f,
        "confusion_matrix": confusion_matrix(rows.label, predicted, labels=[0, 1]).tolist(),
        "false_free": rows.loc[(rows.label == 1) & (predicted == 0), "crop_path"].head(2).tolist(),
        "false_busy": rows.loc[(rows.label == 0) & (predicted == 1), "crop_path"].head(2).tolist(),
    }


def main():
    seen = set()
    hashes = {}
    reference = json.loads((MODEL.parent / "results.json").read_text())
    for name in ("train", "valid", "test"):
        path = ROOT / f"data/splits/{name}.csv"
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        if name != "test" and hashes[name] != reference["split_sha256"][name]:
            raise ValueError(f"Изменилась выборка {name}")
        dates = set(pd.read_csv(path, usecols=["date"]).date)
        if seen & dates:
            raise ValueError("Дни съёмки повторяются в разных выборках")
        seen.update(dates)

    bundle = joblib.load(MODEL)
    rows, features = load_split("test", bundle["preprocessing"])
    out = ROOT / "reports/experiments"
    model = network()
    model.load_state_dict(torch.load(out / "cnn.pt", map_location="cpu", weights_only=True))
    model.eval()
    with torch.inference_mode():
        batches = torch.from_numpy(features.reshape(-1, 1, 32, 32)).split(128)
        predictions = torch.cat([model(x).argmax(1) for x in batches]).numpy()
    baseline = bundle["model"].predict(features)
    demo = (ROOT / "examples/parking/parking.jpg").read_bytes()
    demo_hash = hashlib.sha256(demo).hexdigest()
    audit = pd.read_csv(ROOT / "reports/data_audit/source_images_audit.csv")
    demo_sources = audit.loc[audit.file_hash == demo_hash, "path"]
    if demo_sources.empty:
        raise ValueError("Не удалось установить источник демонстрационного кадра")
    mask = ~rows.source_image.isin(demo_sources).to_numpy()
    report = {
        "split": "test", "samples": len(rows), "days": int(rows.date.nunique()),
        "split_sha256": hashes, "positive_label": 1, "matrix_order": ["free", "occupied"],
        "python": platform.python_version(), "torch": torch.__version__, "device": "cpu",
        "baseline": metrics(rows, baseline),
        "cnn": metrics(rows, predictions),
        "without_demo": {
            "samples": int(mask.sum()),
            "baseline": metrics(rows[mask], baseline[mask]),
            "cnn": metrics(rows[mask], predictions[mask]),
        },
    }
    text = json.dumps(report, indent=2, ensure_ascii=False)
    (out / "test_occupancy.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
