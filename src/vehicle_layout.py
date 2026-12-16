"""Detect vehicles and match them one-to-one with independently located spaces."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor


VEHICLE_TYPES = {3: "Легковые автомобили", 4: "Мотоциклы", 6: "Автобусы", 8: "Грузовики"}


def count_vehicles(labels):
    """Count detections of each COCO vehicle class, including absent classes."""
    labels = np.asarray(labels)
    return {category: int(np.count_nonzero(labels == category)) for category in VEHICLE_TYPES}


def load_detector(weights):
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def detect_vehicles(model, image, *, return_labels=False):
    """Return full-frame boxes and optionally their aligned COCO category IDs."""
    frame = image.copy()
    frame.thumbnail((1400, 1400))
    windows = [(0, 0, *frame.size)]
    for tile_size in (144, 240):
        width = min(tile_size, frame.width)
        height = min(tile_size, frame.height)
        nx = int(np.ceil((frame.width-width)/(width*.72))) + 1
        ny = int(np.ceil((frame.height-height)/(height*.72))) + 1
        for y in np.linspace(0, frame.height-height, ny, dtype=int):
            for x in np.linspace(0, frame.width-width, nx, dtype=int):
                windows.append((x, y, x+width, y+height))
    categories = torch.tensor(list(VEHICLE_TYPES))
    boxes, scores, labels = [], [], []
    for start in range(0, len(windows), 4):
        tiles = windows[start:start+4]
        tensors = [to_tensor(frame.crop(tile)) for tile in tiles]
        for flipped in (False, True):
            outputs = model([tensor.flip(-1) for tensor in tensors] if flipped else tensors)
            for (x,y,right,_), out in zip(tiles, outputs):
                keep = torch.isin(out["labels"], categories) & (out["scores"] >= .22)
                local = out["boxes"][keep]
                if flipped:
                    local[:, [0,2]] = (right-x) - local[:, [2,0]]
                boxes.append(local + torch.tensor([x,y,x,y]))
                scores.append(out["scores"][keep])
                labels.append(out["labels"][keep])
    boxes, scores = torch.cat(boxes), torch.cat(scores)
    # A vehicle may receive different classes across overlapping or flipped tiles.
    selected = nms(boxes, scores, .35)
    boxes = boxes[selected].numpy() * np.array([image.width/frame.width, image.height/frame.height]*2)
    if return_labels:
        return boxes, torch.cat(labels)[selected].numpy()
    return boxes


def assign_vehicles(spaces, vehicles):
    occupied = set()
    if len(vehicles) and len(spaces):
        slots = np.asarray(spaces)
        valid = np.flatnonzero(np.all(slots[:, 2:] > slots[:, :2], axis=1))
        slots = slots[valid]
        centers = (slots[:, :2]+slots[:, 2:])/2
        cars = (vehicles[:, :2]+vehicles[:, 2:])/2
        delta = (centers[:,None]-cars)/(slots[:,None,2:]-slots[:,None,:2])
        distance = np.linalg.norm(delta, axis=2)
        distance[np.max(np.abs(delta), axis=2) > .58] = 100
        rows, cols = linear_sum_assignment(distance)
        occupied.update(valid[i] for i,j in zip(rows,cols) if distance[i,j] < 1)
    return [(int(i in occupied), None) for i in range(len(spaces))]
