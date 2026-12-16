"""Run once per checkout. Inputs are project-local, read-only except the CSV output."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.optimize import linear_sum_assignment
from torchvision.ops import box_iou

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT))
from src.space_detector import SpaceDetector, find_spaces


def subset():
    frames = pd.read_csv(ROOT / "reports/data_audit/frames_by_day.csv")
    frames["total"] = frames["empty"] + frames.occupied
    valid = frames[(frames.split == "valid") & (frames.total > 0)]
    # Exclude the four initial diagnostic frames and the occupancy-stratified
    # development sample where thresholds were selected.
    development = [valid.iloc[[0, len(valid)//3, 2*len(valid)//3, -1]]]
    for _, group in valid.groupby("total"):
        ranks = np.rint(np.linspace(0, len(group)-1, 12)).astype(int)
        development.append(group.sort_values("occupied").iloc[ranks])
    excluded = pd.concat(development).index.unique()
    return valid.drop(index=excluded).groupby("total").sample(n=30, random_state=177)


def match(gt, boxes):
    if not boxes:
        return 0
    overlap = box_iou(torch.tensor(gt, dtype=torch.float32),
                      torch.tensor(boxes, dtype=torch.float32)).numpy()
    valid = overlap >= .5
    i,j = linear_sum_assignment(valid, maximize=True)
    return int(valid[i,j].sum())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    model = SpaceDetector()
    model.load_state_dict(torch.load(ROOT / "reports/experiments/spaces.pt",
                                     map_location="cpu", weights_only=True))
    model.eval()
    rows = []
    for source,group in subset().groupby("source_split"):
        data = json.loads((ROOT / "data/pklot" / source / "_annotations.coco.json").read_text())
        ann = {key: [] for key in group.image_id}
        for a in data["annotations"]:
            if a["image_id"] in ann:
                x,y,w,h = a["bbox"]
                ann[a["image_id"]].append([x,y,x+w,y+h])
        for row in group.itertuples():
            with Image.open(ROOT / row.image_path) as image:
                boxes,_ = find_spaces(model, image.convert("RGB"))
            gt = ann[row.image_id]
            assert len(gt) == row.total
            rows.append(dict(image_path=row.image_path, actual=row.total,
                             predicted=len(boxes), matched=match(gt, boxes)))
    table = pd.DataFrame(rows)
    table.to_csv(args.output, index=False)
    print("MAE", (table.predicted - table.actual).abs().mean())
    print("F1", 2*table.matched.sum()/(table.predicted.sum()+table.actual.sum()))


if __name__ == "__main__":
    main()
