"""Estimate parking rows from vehicle detections on unfamiliar camera views."""
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from torchvision.models.detection import ssdlite320_mobilenet_v3_large
from torchvision.ops import nms
from torchvision.transforms.functional import to_tensor


def load_detector(weights):
    model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    return model.eval()


@torch.inference_mode()
def detect_vehicles(model, image):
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
    boxes, scores = [], []
    for start in range(0, len(windows), 4):
        tiles = windows[start:start+4]
        tensors = [to_tensor(frame.crop(tile)) for tile in tiles]
        for flipped in (False, True):
            outputs = model([tensor.flip(-1) for tensor in tensors] if flipped else tensors)
            for (x,y,right,_), out in zip(tiles, outputs):
                keep = torch.isin(out["labels"], torch.tensor([3,4,6,8])) & (out["scores"] >= .22)
                local = out["boxes"][keep]
                if flipped:
                    local[:, [0,2]] = (right-x) - local[:, [2,0]]
                boxes.append(local + torch.tensor([x,y,x,y]))
                scores.append(out["scores"][keep])
    boxes, scores = torch.cat(boxes), torch.cat(scores)
    boxes = boxes[nms(boxes, scores, .35)].numpy()
    return boxes * np.array([image.width/frame.width, image.height/frame.height]*2)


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


def infer_rows(vehicles, size):
    # Fit lines to similarly sized vehicles, then interpolate only short gaps.
    centers = (vehicles[:, :2] + vehicles[:, 2:])/2
    dims = vehicles[:, 2:] - vehicles[:, :2]
    available = np.arange(len(vehicles))
    spaces = []
    while len(available) >= 4:
        best = []
        for pos, i in enumerate(available):
            others = available[pos+1:]
            for j in others:
                direction = centers[j]-centers[i]
                length = np.linalg.norm(direction)
                if length < 2 * max(dims[i]):
                    continue
                axis = direction/length
                normal = np.array([-axis[1],axis[0]])
                # Project the bounding boxes onto the row direction.
                scale = dims[available] @ np.abs(axis)
                offset = centers[available]-centers[i]
                comparable = np.all((dims[available] > dims[i]*.55) & (dims[available] < dims[i]*1.8),axis=1)
                ids = available[comparable & (np.abs(offset @ normal) < scale*.27)]
                ids = ids[np.argsort(centers[ids] @ axis)]
                gaps = np.diff(centers[ids] @ axis)
                width = np.median(dims[ids] @ np.abs(axis))
                for group in np.split(ids, np.where(gaps > 4*width)[0]+1):
                    if len(group) > len(best):
                        best = group
        if len(best) < 4:
            break
        points = centers[best]
        lengths = np.linalg.norm(np.diff(points,axis=0),axis=1)
        pitch = max(1, np.percentile(lengths,30))
        for k, point in enumerate(points):
            n = min(4,max(1,round(lengths[k]/pitch))) if k < len(lengths) else 1
            for part in range(n):
                center = point if part == 0 else point+(points[k+1]-point)*part/n
                half = dims[best[k]]*.55
                spaces.append(tuple(np.rint(np.r_[np.maximum(0,center-half),np.minimum(size,center+half)]).astype(int)))
        available = np.setdiff1d(available,best)
    return sorted(spaces,key=lambda b:(b[1],b[0]))


def parking_region(vehicles):
    """Bound a dense group spanning several rows when the scene contains one."""
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import ConvexHull
    if len(vehicles) < 12:
        return None
    centers = (vehicles[:, :2] + vehicles[:, 2:]) / 2
    sizes = vehicles[:, 2:] - vehicles[:, :2]
    delta = centers[:, None] - centers
    scale = np.minimum(sizes[:, None], sizes)
    distance = np.linalg.norm(delta / np.maximum(scale, 1), axis=2)
    near = distance < 2
    core = near.sum(axis=1) >= 4
    if core.sum() < 12:
        return None
    _, groups = connected_components(near[core][:,core], directed=False)
    members = groups == np.argmax(np.bincount(groups))
    points = centers[core][members]
    typical = np.median(sizes[core][members], axis=0)
    if len(points) < 12:
        return None
    origin = points.mean(axis=0)
    _, spread, axes = np.linalg.svd(points-origin, full_matrices=False)
    if spread[1] / np.sqrt(len(points)) < .7*min(typical):
        return None
    # Extend along the rows into less crowded parts of the same parking area.
    coordinates = (points-origin) @ axes.T
    projected = (centers-origin) @ axes.T
    padding = np.median(typical) * np.array([7, .85])
    nearby = np.all((projected >= coordinates.min(0)-padding) &
                    (projected <= coordinates.max(0)+padding), axis=1)
    points = centers[nearby]
    return ConvexHull(points).equations, float(np.median(typical))


def complete_layout(spaces, probabilities, cars, image_size):
    region = parking_region(cars)
    if region is not None:
        planes, margin = region
        def inside(box):
            center = (np.array(box[:2]) + box[2:]) / 2
            return np.max(planes[:,:2] @ center + planes[:,2]) < margin * 1.4
        keep = [i for i,box in enumerate(spaces) if inside(box)]
        spaces = [spaces[i] for i in keep]
        probabilities = [probabilities[i] for i in keep]
        cars = np.array([box for box in cars if inside(box)]).reshape(-1,4)
    for box in infer_rows(cars, image_size):
        bounds = np.asarray(box)
        if np.any(bounds[2:] <= bounds[:2]):
            continue
        if spaces:
            candidates = np.asarray(spaces)
            delta = np.abs((bounds[:2]+bounds[2:]-candidates[:,:2]-candidates[:,2:])/2)
            if np.any(np.all(delta < .55*np.minimum(bounds[2:]-bounds[:2], candidates[:,2:]-candidates[:,:2]), axis=1)):
                continue
        spaces.append(box)
        probabilities.append(0.)
    return spaces, probabilities


def recover_occupied_spaces(spaces, probabilities, cars, image_size):
    """Recover a missed occupied slot when a vehicle aligns with nearby slots."""
    if not spaces:
        return spaces, probabilities
    slots = np.asarray(spaces)
    sizes = slots[:, 2:] - slots[:, :2]
    centers = (slots[:, :2] + slots[:, 2:]) / 2
    recovered = []
    for car in cars:
        center = (car[:2] + car[2:]) / 2
        dimensions = car[2:] - car[:2]
        offsets = np.abs(centers - center) / np.maximum(sizes, 1)
        if np.any(np.max(offsets, axis=1) < .64):
            continue
        # Recovered slots can suppress duplicates, but cannot seed another row.
        if any(np.all(np.abs(center - previous) < .64 * size) for previous, size in recovered):
            continue
        compatible = np.all((dimensions >= sizes * .32) & (dimensions <= sizes * 1.15), axis=1)
        near = compatible & (np.linalg.norm(offsets, axis=1) < 2)
        if not np.any(near):
            continue
        half = np.median(sizes[near], axis=0) / 2
        box = np.rint(np.r_[np.maximum(0, center-half), np.minimum(image_size, center+half)]).astype(int)
        recovered.append((center, 2 * half))
        spaces.append(box.tolist())
        probabilities.append(1.)
    return spaces, probabilities
