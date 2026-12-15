"""Dense detector for parking spaces, including unoccupied spaces."""
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision.ops import box_iou, nms


def block(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1, bias=False),
                         nn.BatchNorm2d(outputs), nn.ReLU())


class SpaceDetector(nn.Module):
    def __init__(self):
        super().__init__()
        self.detail = nn.Sequential(block(3, 12, 2), block(12, 20, 2), block(20, 20))
        self.context = nn.Sequential(block(20, 32, 2), block(32, 32), block(32, 32))
        self.wide = nn.Sequential(block(32, 48, 2), block(48, 48))
        self.head = nn.Sequential(block(100, 40), nn.Conv2d(40, 6, 1))
        self.head[-1].bias.data[0] = -3

    def forward(self, image):
        fine = self.detail(image)
        mid = self.context(fine)
        coarse = self.wide(mid)
        layers = [fine] + [nn.functional.interpolate(x, size=fine.shape[-2:], mode="nearest")
                           for x in (mid, coarse)]
        return self.head(torch.cat(layers, dim=1))


@torch.inference_mode()
def find_spaces(model, image):
    boxes, scores, occupied = [], [], []
    views = []
    for edge, flipped in [(edge, flip) for edge in (224, 320, 480, 640) for flip in (False, True)]:
        scale = edge / max(image.size)
        size = tuple(max(16, round(side * scale / 16) * 16) for side in image.size)
        pixels = np.array(image.resize(size, Image.Resampling.BILINEAR))
        tensor = torch.from_numpy(pixels).permute(2, 0, 1).float()[None] / 255
        output = model(tensor.flip(-1) if flipped else tensor)[0]
        confidence = output[0].sigmoid()
        maxima = nn.functional.max_pool2d(confidence[None,None], 3, 1, 1)[0,0]
        y, x = torch.where((confidence == maxima) & (confidence >= .24))
        strongest = confidence[y, x].argsort(descending=True)[:500]
        y, x = y[strongest], x[strongest]
        values = output[:, y, x].T
        center = (torch.stack((x,y),1) + values[:,4:6].sigmoid()) * 4
        half = values[:,2:4].clamp(-1,4).exp() * 8
        bounds = torch.cat((center-half, center+half), 1)
        if flipped:
            bounds[:, [0, 2]] = size[0] - bounds[:, [2, 0]]
        bounds *= torch.tensor([image.width/size[0],image.height/size[1]]*2)
        bounds[:,::2].clamp_(0,image.width)
        bounds[:,1::2].clamp_(0,image.height)
        views.append(torch.full_like(x, len(boxes)))
        boxes.append(bounds)
        scores.append(confidence[y,x])
        occupied.append(values[:,1].sigmoid())
    boxes, scores, occupied = map(torch.cat,(boxes,scores,occupied))
    views = torch.cat(views)
    overlap = box_iou(boxes, boxes)
    support = ((overlap >= .50) & (views[:, None] != views)).sum(dim=1)
    keep = (scores >= .34) | ((scores >= .29) & (support >= 2))
    candidates = torch.where(keep)[0]
    ranking = scores[candidates] + .015 * support[candidates].clamp(max=4)
    selected = candidates[nms(boxes[candidates], ranking, .33)]
    selected = sorted(selected.tolist(), key=lambda i:(round(float(boxes[i,1])/8),float(boxes[i,0])))
    rounded = boxes[selected].round().int()
    valid = (rounded[:, 2:] > rounded[:, :2]).all(dim=1)
    return rounded[valid].tolist(), occupied[selected][valid].tolist()
