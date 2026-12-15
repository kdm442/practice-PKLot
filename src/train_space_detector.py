"""Train the space detector on annotated frames from project training days."""
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F

if __package__:
    from .space_detector import SpaceDetector
else:
    from space_detector import SpaceDetector

ROOT = Path(__file__).resolve().parents[1]


def examples():
    with (ROOT / 'data/splits/train.csv').open() as stream:
        paths = {r['source_image'] for r in csv.DictReader(stream)}
    frames = []
    for directory in sorted({(ROOT / p).parent for p in paths}):
        data = json.loads((directory / '_annotations.coco.json').read_text())
        by_id = defaultdict(list)
        for obj in data['annotations']:
            if obj['category_id'] in (1, 2):
                by_id[obj['image_id']].append((*obj['bbox'],obj['category_id']-1))
        for row in data['images']:
            path = directory / row['file_name']
            if str(path.relative_to(ROOT)) in paths:
                frames.append((path,by_id[row['id']]))
    random.shuffle(frames)
    return frames[:900]


def sample(frame):
    path, annotations = frame
    with Image.open(path) as im:
        side = random.randint(150,420)
        x = random.randrange(im.width-side+1)
        y = random.randrange(im.height-side+1)
        crop = im.crop((x,y,x+side,y+side)).resize((160,160),Image.Resampling.BILINEAR)
    flip = random.random()<.5
    turn = random.randrange(4)
    pixels = np.rot90(np.array(crop), turn)
    if flip:
        pixels = pixels[:,::-1]
    target = np.zeros((6,40,40),np.float32)
    for l,t,w,h,occ in annotations:
        cx,cy = (l+w/2-x)*40/side,(t+h/2-y)*40/side
        for _ in range(turn):
            cx,cy = cy,40-cx
            w,h = h,w
        if flip:
            cx = 40-cx
        if 0<=cx<40 and 0<=cy<40 and min(w,h)>1:
            i,j = int(cx),int(cy)
            target[:,j,i] = [1,occ,np.log(w*10/side),np.log(h*10/side),cx-i,cy-j]
    return pixels.copy(),target


def train():
    random.seed(17)
    torch.manual_seed(17)
    torch.set_num_threads(4)
    frames = examples()
    model = SpaceDetector()
    opt = torch.optim.AdamW(model.parameters(),lr=.002)
    for step in range(4200):
        batch, labels = zip(*(sample(f) for f in random.choices(frames,k=12)))
        pixels = torch.from_numpy(np.stack(batch)).permute(0,3,1,2).float()/255
        out = model(pixels*random.uniform(.75,1.15))
        target = torch.from_numpy(np.stack(labels))
        peak = target[:,0].bool()
        if not peak.any():
            continue
        p = out[:,0].sigmoid()
        focal = F.binary_cross_entropy_with_logits(out[:,0],target[:,0],reduction='none')
        loss = (focal * (p-target[:,0]).square()).sum()/peak.sum()
        pred = out.permute(0,2,3,1)[peak]
        truth = target.permute(0,2,3,1)[peak]
        loss += F.binary_cross_entropy_with_logits(pred[:,1],truth[:,1])
        loss += F.smooth_l1_loss(pred[:,2:4],truth[:,2:4]) + F.mse_loss(pred[:,4:].sigmoid(),truth[:,4:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step==3200:
            opt.param_groups[0]['lr']=.0006
        if (step+1)%200==0:
            print(step+1,round(loss.item(),3),flush=True)
    torch.save(model.eval().state_dict(), ROOT/'reports/experiments/spaces.pt')


if __name__ == '__main__':
    train()
