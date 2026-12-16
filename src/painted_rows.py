"""Find long runs of equally spaced dividers in a near-overhead view."""
import numpy as np
from PIL import Image
from scipy.signal import find_peaks


def dividers(profile):
    peaks = find_peaks(profile, prominence=7, distance=3)[0]
    best = []
    for left, right in zip(peaks, peaks[1:]):
        if not 6 <= right-left <= len(profile)/6:
            continue
        lines = [left, right]
        for x in peaks[peaks > right]:
            gap = x-lines[-1]
            pitch = (lines[-1]-left)/(len(lines)-1)
            if gap < pitch*.84:
                continue
            if gap > pitch*1.16:
                break
            lines.append(x)
        if len(lines)>len(best):
            best=lines
    return np.asarray(best)


def marked_rows(gray):
    bands = []
    for y in range(0, gray.shape[0]-5, 3):
        lines = dividers(gray[y:y+5].mean(axis=0))
        if len(lines)<7 or lines[-1]-lines[0] < gray.shape[1]*.45:
            continue
        pitch = np.median(np.diff(lines))
        if not bands or y-bands[-1][-1][0]>8 or abs(bands[-1][-1][2]-pitch)>pitch*.16:
            bands.append([])
        bands[-1].append((y,lines,pitch))
    boxes = []
    for band in bands:
        top, bottom = band[0][0],band[-1][0]+5
        height = bottom-top
        pitch = np.median([item[2] for item in band])
        if not 1.25*pitch <= height <= 5.2*pitch:
            continue
        rows = max(1, round(height/(2*pitch)))
        for row in range(rows):
            y1,y2 = round(top+height*row/rows),round(top+height*(row+1)/rows)
            near = [item for item in band if y1<=item[0]+2<=y2]
            if near:
                _,lines,_ = max(near,key=lambda item:len(item[1]))
                boxes.extend((l,y1,r,y2) for l,r in zip(lines,lines[1:]))
    return boxes


def marked_spaces(image):
    small = image.convert("L")
    small.thumbnail((640,640),Image.Resampling.LANCZOS)
    gray = np.asarray(small,dtype=float)
    horizontal = marked_rows(gray)
    vertical = [(t,l,b,r) for l,t,r,b in marked_rows(gray.T)]
    boxes = max((horizontal, vertical), key=len)
    # A thin strip of stripes is insufficient to model the whole parking lot.
    # Let the learned detector examine the full frame in this case.
    if sum((r - l) * (b - t) for l, t, r, b in boxes) < .10 * gray.size:
        return []
    sx, sy = image.width/small.width, image.height/small.height
    return [(round(l*sx),round(t*sy),round(r*sx),round(b*sy))
            for l,t,r,b in boxes]
