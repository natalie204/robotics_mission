"""Read the eight Webots floor tiles using the F07 classifier."""
from math import cos, sin, tan

import cv2
from robotics_perception.f07_colors import HUES, masks_for, vote


# robotictreehashset
def windows(width, height):
    """Project small interiors of tiles 01..08 from the F08 reading pose."""
    if width < 160 or abs(width/height-4/3) > .02:
        raise ValueError('Expected the 4:3 F08 front camera, at least 160 pixels wide')
    # Facing -Y: world +X goes LEFT, and TILE_01..04 are the NEAR row.
    # F08 camera is 0.24 m forward and 0.55 m above the base frame.
    pitch = .65
    z = .653
    focal = width/(2*tan(1.15/2))
    for distance in (1.13, 1.51):
        depth = distance*cos(pitch)+z*sin(pitch)
        v = height/2+focal*(z*cos(pitch)-distance*sin(pitch))/depth
        for offset in (-.57, -.19, .19, .57):
            u = width/2-focal*offset/depth
            rx = max(2, round(.065*focal/depth))
            ry = max(1, round(.060*focal*z/depth**2))
            yield (round(u)-rx, round(v)-ry, 2*rx+1, 2*ry+1)


def observe(bgr):
    """Sample all eight positions independently, even if colors repeat."""
    masks = masks_for(bgr)
    height, width = bgr.shape[:2]
    cells = []
    for index, box in enumerate(windows(width, height), 1):
        color, score = vote(masks, box, fraction=.72)
        cells.append(dict(tile=index, color=color, coverage=score, box=box))
    return cells


def sequence(colors, allow_repeat_targets=False):
    """Validate the entire observation before pairing cubes to their target zones."""
    if len(colors) != 8 or any(c not in HUES for c in colors):
        raise ValueError('Need eight known colors')
    pickup, target = list(colors[:4]), list(colors[4:])
    if len(set(pickup)) != 4:
        raise ValueError('Repeated cube in pickup row')
    if not allow_repeat_targets and len(set(target)) != 4:
        raise ValueError('Repeated zone in target row')
    return dict(colors=pickup+target, pickup_order=pickup, target_order=target,
                pairs=[dict(index=i, cube=a, zone=b)
                       for i, (a, b) in enumerate(zip(pickup, target), 1)])


class Stable:
    """Require five matching fresh observations before accepting any plan."""

    def __init__(self, allow_repeat_targets=False):
        """Begin a new reading session."""
        self.allow_repeat_targets = allow_repeat_targets
        self.last = None
        self.previous = None
        self.good = 0
        self.reason = ''

    def update(self, stamp_ns, colors):
        """Never count a repeated timestamp or reuse an earlier valid plan."""
        if self.last is not None:
            if stamp_ns <= self.last:
                self.reason = 'Repeated or out-of-order frame'
                if stamp_ns < self.last:
                    self.good = 0
                    self.previous = None
                    self.last = None
                return None
            if stamp_ns-self.last > 1000000000:
                self.good = 0
        self.last = stamp_ns
        try:
            plan = sequence(colors, self.allow_repeat_targets)
        except ValueError as exc:
            self.previous = None
            self.reason = str(exc)
            self.good = 0
            return None
        key = tuple(colors)
        self.good = min(5, self.good+1) if self.previous == key else 1
        self.previous = key
        self.reason = ''
        return plan if self.good == 5 else None


def draw(image, cells):
    """Mark each tile number, measured color and voting region."""
    out = image.copy()
    for item in cells:
        x, y, w, h = item['box']
        label = f"{item['tile']}:{item['color'][:3]}"
        ink = (255, 255, 255) if item['color'] != 'unknown' else (0, 100, 255)
        cv2.rectangle(out, (x, y), (x+w-1, y+h-1), (0, 0, 0), 2)
        cv2.rectangle(out, (x, y), (x+w-1, y+h-1), ink, 1)
        for color, size in (((0, 0, 0), 3), (ink, 1)):
            cv2.putText(out, label, (max(0, x-4), max(10, y-3)),
                        cv2.FONT_HERSHEY_SIMPLEX, .32, color, size, cv2.LINE_AA)
    return out
