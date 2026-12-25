"""HSV classification for robot1 camera images. No world/recognition input."""
from collections import Counter

import cv2
import numpy as np


# robotictreehashset
# OpenCV uint8 hue intervals, inclusive. Leave gaps for orange, cyan, magenta.
HUES = {
    'red': ((0, 10), (170, 179)),
    'yellow': ((20, 36),),
    'green': ((40, 86),),
    'blue': ((96, 134),),
}
# Only the lab acceptance test uses these locations and expected labels.
# Pixel centers for a 320x240 F03 front camera; top row first, left to right.
LAB = ((120, 84, 'yellow'), (200, 84, 'red'),
       (105, 140, 'green'), (215, 140, 'blue'))


def decode_image(data, width, height, step, encoding):
    """Unpack ROS images with optional padding bytes at the end of each row."""
    channels = {'bgra8': 4, 'bgr8': 3, 'rgba8': 4, 'rgb8': 3}.get(encoding)
    if channels is None:
        raise ValueError(f'Unsupported image encoding {encoding}')
    if min(width, height) <= 0 or step < channels*width:
        raise ValueError('Invalid image dimensions or stride')
    raw = np.frombuffer(data, dtype=np.uint8)
    if raw.size != height*step:
        raise ValueError('Image buffer length does not match height and step')
    pixels = raw.reshape(height, step)[:, :width*channels].reshape(height, width, channels)
    bgr = pixels[:, :, :3]
    if encoding.startswith('rgb'):
        bgr = bgr[:, :, ::-1]
    return np.ascontiguousarray(bgr)


def masks_for(bgr, min_s=85, min_v=45):
    """Find saturated target colors using two separate ranges for red."""
    if (bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3 or
            min(bgr.shape[:2]) < 3 or not 1 <= min_s <= 255 or not 1 <= min_v <= 255):
        raise ValueError('Expected uint8 BGR and valid saturation/brightness limits')
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    masks = {}
    for name, intervals in HUES.items():
        mask = np.zeros(hsv.shape[:2], np.uint8)
        for low, high in intervals:
            mask |= cv2.inRange(hsv, (low, min_s, min_v), (high, 255, 255))
        masks[name] = mask
    return masks


def vote(masks, box, fraction=0.65):
    """Classify a rectangular ROI or return unknown for weak or mixed evidence."""
    x, y, w, h = box
    height, width = next(iter(masks.values())).shape
    if min(x, y) < 0 or min(w, h) <= 0 or x+w > width or y+h > height:
        raise ValueError('ROI is outside the camera frame')
    scores = {name: cv2.countNonZero(mask[y:y+h, x:x+w])/(w*h)
              for name, mask in masks.items()}
    name = max(scores, key=scores.get)
    return (name if scores[name] >= fraction else 'unknown', round(scores[name], 4))


def regions(masks, min_area=60):
    """Return all colored components, retaining repeated colors as separate blobs."""
    records = []
    kernel = np.ones((3, 3), np.uint8)
    for name, mask in masks.items():
        clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        total, _, stats, centers = cv2.connectedComponentsWithStats(clean, connectivity=8)
        for idx in range(1, total):
            x, y, w, h, area = map(int, stats[idx])
            if area < min_area:
                continue
            records.append(dict(color=name, bbox=[x, y, w, h], area=area,
                                center=np.round(centers[idx], 2).tolist()))
    return sorted(records, key=lambda r: (r['center'][1], r['center'][0]))


def lab_votes(masks):
    """Use a small central patch on each F07 swatch, exclusively in lab mode."""
    h, w = next(iter(masks.values())).shape
    radius = max(2, round(min(w/320, h/240)*6))
    result = []
    for x, y, _ in LAB:
        box = (round(x*w/320)-radius, round(y*h/240)-radius, 2*radius+1, 2*radius+1)
        name, ratio = vote(masks, box)
        result.append(dict(color=name, fraction=ratio, bbox=list(box)))
    return result


class LabCheck:
    """Count consecutive correct distinct camera frames; reset on weak observations."""

    def __init__(self, required=5):
        """Configure the number of frames required to pass."""
        self.required = required
        self.last = None
        self.good = 0

    def update(self, stamp, votes):
        """Ignore repeated or out-of-order images and reject incorrect positions."""
        if self.last is not None and stamp <= self.last:
            return False
        self.last = stamp
        labels = [r['color'] for r in votes]
        correct = labels == [name for _, _, name in LAB]
        self.good = self.good+1 if correct else 0
        return self.good >= self.required


def annotate(image, records, samples=()):
    """Render bounding boxes and optional lab ROI results in a debug image."""
    out = image.copy()
    for item in records:
        x, y, w, h = item['bbox']
        cv2.rectangle(out, (x, y), (x+w-1, y+h-1), (255, 255, 255), 1)
        cv2.putText(out, item['color'], (x, max(12, y-3)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4, (255, 255, 255), 1, cv2.LINE_AA)
    for item in samples:
        x, y, w, h = item['bbox']
        cv2.rectangle(out, (x, y), (x+w-1, y+h-1), (0, 0, 0), 2)
    return out


def summary(records):
    """Build a compact color-count summary for the operator."""
    return dict(Counter(item['color'] for item in records))
