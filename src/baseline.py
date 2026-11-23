"""Обучение и применение классификатора одного парковочного места."""
import argparse
import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports/baseline"
MODEL = OUT / "model.joblib"


def features(path, config):
    with Image.open(path) as image:
        gray = image.convert(config["mode"]).resize(
            tuple(config["size"]), Image.Resampling[config["resize_filter"]])
        return np.asarray(gray, dtype=np.float32).ravel() / config["divisor"]


def load_split(name, config):
    rows = pd.read_csv(ROOT / f"data/splits/{name}.csv")
    X = np.stack([features(ROOT / path, config) for path in rows.crop_path])
    return rows, X


def predict_image(path):
    bundle = joblib.load(MODEL)
    vector = features(path, bundle["preprocessing"])
    label = int(bundle["model"].predict(vector[None, :])[0])
    return {"label": label, "status": ["свободно", "занято"][label]}


def train():
    config = dict(mode="L", size=[32, 32], resize_filter="BILINEAR", divisor=255)
    train_rows, train_x = load_split("train", config)
    valid_rows, valid_x = load_split("valid", config)
    assert set(train_rows.date).isdisjoint(valid_rows.date)
    model = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000, random_state=42)
    model.fit(train_x, train_rows.label)
    predictions = model.predict(valid_x)
    precision, recall, f1, _ = precision_recall_fscore_support(
        valid_rows.label, predictions, average="binary", pos_label=1)
    metrics = dict(accuracy=accuracy_score(valid_rows.label, predictions),
                   precision=precision, recall=recall, f1=f1,
                   confusion_matrix=confusion_matrix(valid_rows.label, predictions, labels=[0, 1]).tolist())
    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(model=model, preprocessing=config), MODEL)
    valid_rows.assign(prediction=predictions).to_csv(OUT / "predictions.csv", index=False)
    metadata = dict(preprocessing=config, parameters=model.get_params(),
                    sklearn_version=sklearn.__version__, train=len(train_rows), valid=len(valid_rows),
                    split_sha256={s: hashlib.sha256((ROOT / f"data/splits/{s}.csv").read_bytes()).hexdigest()
                                 for s in ("train", "valid")}, metrics=metrics)
    (OUT / "results.json").write_text(json.dumps(metadata, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--train", action="store_true")
    group.add_argument("--image", type=Path)
    args = parser.parse_args()
    print(json.dumps(train() if args.train else predict_image(args.image), ensure_ascii=False, indent=2))
