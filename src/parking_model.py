import torch
from torch import nn
import numpy as np
from PIL import Image


def network():
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(16 * 8 * 8, 2),
    )


def predict(model, images):
    samples = [
        np.asarray(image.convert("L").resize((32, 32), Image.Resampling.BILINEAR),
                   dtype=np.float32) / 255
        for image in images
    ]
    batch = torch.from_numpy(np.stack(samples)).unsqueeze(1)
    with torch.inference_mode():
        scores, labels = model(batch).softmax(dim=1).max(dim=1)
    return list(zip(labels.tolist(), scores.tolist()))
