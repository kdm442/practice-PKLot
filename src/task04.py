"""Сравнение моделей занятости парковочных мест на фиксированной валидации."""
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.base import clone
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from baseline import MODEL, ROOT, load_split

OUT = ROOT / "reports/experiments"


def normalize(x):
    low = x.min(axis=1, keepdims=True)
    return (x - low) / np.maximum(x.max(axis=1, keepdims=True) - low, 1e-6)


def network():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 8 * 8, 2),
    )


def run():
    OUT.mkdir(exist_ok=True, parents=True)
    reference = json.loads((MODEL.parent / 'results.json').read_text())
    for name in ('train', 'valid'):
        path = ROOT / f'data/splits/{name}.csv'
        assert hashlib.sha256(path.read_bytes()).hexdigest() == reference['split_sha256'][name]
    bundle = joblib.load(MODEL)
    train, x = load_split('train', bundle['preprocessing'])
    valid, v = load_split('valid', bundle['preprocessing'])
    y = valid.label
    baseline = bundle['model']
    p = baseline.predict_proba(v)[:, 1]
    answers = {'Базовая модель': (p >= .5).astype(int)}
    saved = pd.read_csv(MODEL.parent / 'predictions.csv')
    assert saved.crop_path.equals(valid.crop_path)
    np.testing.assert_array_equal(saved.prediction, answers['Базовая модель'])
    brightness = pd.qcut(v.mean(axis=1), 4, labels=['Q1', 'Q2', 'Q3', 'Q4'])
    audit = valid.assign(group=brightness, FN=(y == 1) & (p < .5), FP=(y == 0) & (p >= .5))
    audit.groupby('group', observed=True).agg(occupied=('label', 'sum'), total=('label', 'size'),
                                              FN=('FN', 'sum'), FP=('FP', 'sum')).to_csv(OUT / 'errors.csv')
    answers['Порог 0,40'] = (p >= .4).astype(int)
    contrast = clone(baseline).fit(normalize(x), train.label)
    answers['Нормализация контраста'] = contrast.predict(normalize(v))
    torch.manual_seed(42)
    torch.set_num_threads(2)
    model = network()
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    images = torch.from_numpy(x.reshape(-1, 1, 32, 32))
    labels = torch.tensor(train.label.to_numpy(), dtype=torch.long)
    for epoch in range(6):
        for index in torch.randperm(len(train)).split(128):
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(model(images[index]), labels[index])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        batches = torch.from_numpy(v.reshape(-1, 1, 32, 32)).split(128)
        answers['CNN'] = torch.cat([model(batch).argmax(1) for batch in batches]).numpy()
    torch.save(model.state_dict(), OUT / 'cnn.pt')
    rows = []
    for name, pred in answers.items():
        precision, recall, f1, _ = precision_recall_fscore_support(y, pred, average='binary')
        tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
        rows.append(dict(variant=name, accuracy=accuracy_score(y, pred), precision=precision,
                         recall=recall, F1=f1, FN=fn, FP=fp))
    descriptions = [
        ("Исходный уровень", "Логистическая регрессия по пикселям, порог 0,50", "Точка отсчёта"),
        ("Снижение порога сократит пропуски", "Порог 0,40 у сохранённой модели", "F1 вырос, но ложных тревог стало больше"),
        ("Растяжение контраста улучшит F1", "Min–max отдельно для каждого изображения при обучении и оценке", "F1 снизился, оба типа ошибок участились"),
        ("Пространственные признаки улучшат F1", "Два свёрточных слоя, Adam, 6 эпох", "Лучший F1, меньше ошибок обоих типов"),
    ]
    for row, (hypothesis, change, conclusion) in zip(rows, descriptions):
        row.update(hypothesis=hypothesis, change=change, conclusion=conclusion)
    pd.DataFrame(rows).to_csv(OUT / 'metrics.csv', index=False)


if __name__ == '__main__':
    run()
