"""Read the fixed goal geometry from Webots. Online tasks come from the camera."""
from dataclasses import dataclass
import math
from pathlib import Path
import re

import numpy as np


RGB = dict(red=(1, 0, 0), green=(0, 1, 0), blue=(0, 0, 1), yellow=(1, 1, 0))
NUMBER = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'


@dataclass(frozen=True)
class Zone:
    """World center of a resting 60 mm cube and the zone's full XY dimensions."""

    color: str
    center: np.ndarray
    size: tuple


def clean(text):
    """Remove VRML comments, leaving field values and quoted names."""
    return re.sub(r'#[^\n]*', '', text)


def numbers(text, name):
    """Read an explicit numeric field or a numeric default in a PROTO declaration."""
    m = re.search(r'\b'+name+r'\s+('+NUMBER+r'(?:[\s,]+'+NUMBER+r'){0,3})(?![\w.])', text)
    return tuple(map(float, re.findall(NUMBER, m[1]))) if m else ()


def label(rgb):
    """Identify a static field by its primary RGB components."""
    if len(rgb) != 3 or min(rgb) < 0 or max(rgb) > 1 or max(rgb) < .3:
        raise ValueError(f'Unsupported Webots RGB {rgb}')
    v = np.array(rgb)/max(rgb)
    names = [name for name, ref in RGB.items() if np.max(abs(v-ref)) < .36]
    if len(names) != 1:
        raise ValueError(f'Ambiguous Webots RGB {rgb}')
    return names[0]


def fields(text, sim):
    """Yield named goal and matrix nodes, including nested Box/Shape definitions."""
    text = clean(text)
    pattern = r'\b(?:DEF\s+(\w+)\s+)?(\w+)\s*\{'
    for m in re.finditer(pattern, text):
        name, kind = m[1] or '', m[2]
        if not re.search('zone|target|destination|droparea|tile_', name+' '+kind, re.I):
            continue
        level = 1
        for match in re.finditer('[{}]', text[m.end():]):
            level += 1 if match[0] == '{' else -1
            if level == 0:
                break
        if level:
            raise ValueError('Unclosed Webots node '+name)
        body = text[m.end():m.end()+match.start()]
        path = Path(sim)/'protos'/(kind+'.proto')
        default = clean(path.read_text()) if path.is_file() else ''
        yield name, kind, body, default


def read_zones(text, sim):
    """Resolve all four goal centers. Never guess a missing world position."""
    zones = {}
    for name, kind, body, proto in fields(text, sim):
        if not re.search('zone|target|destination|droparea', name+' '+kind, re.I):
            continue
        pos = numbers(body, 'translation') or numbers(proto, 'translation')
        if len(pos) != 3 or not np.isfinite(pos).all() or pos[0] <= 0 or abs(pos[2]) > .025:
            raise ValueError(f'Check target translation for {name} {kind}: {pos}')
        rgb = numbers(body, '(?:color|baseColor|diffuseColor)')
        named = set(re.findall('blue|red|yellow|green', (name+' '+
                          ' '.join(re.findall(r'\bname\s+"([^"]+)"', body))).lower().replace('colored', '')))
        if not rgb:
            rgb = numbers(proto, '(?:color|baseColor|diffuseColor)')
        color = label(rgb) if rgb else next(iter(named)) if len(named) == 1 else ''
        if color not in RGB or color in zones or (named and named != {color}):
            raise ValueError(f'Missing, duplicate or conflicting zone {name} rgb={rgb}')
        dims = numbers(body, '(?:size|zoneSize)') or numbers(proto, '(?:size|zoneSize)')
        if not dims:
            width = numbers(body, 'width') or numbers(proto, 'width')
            depth = numbers(body, '(?:depth|length)') or numbers(proto, '(?:depth|length)')
            if width and depth:
                dims = width+depth
        if len(dims) == 1:
            dims = dims*2
        if len(dims) not in (2, 3) or min(dims[:2]) < .16 or not np.isfinite(dims).all():
            raise ValueError(f'Check zone size for {name} {kind}: {dims}')
        rot = numbers(body, 'rotation') or numbers(proto, 'rotation')
        size = dims[:2]
        if rot and len(rot) != 4:
            raise ValueError('Malformed target rotation '+color)
        if rot and abs(rot[3]) > 1e-5:
            turns = rot[3]/(math.pi/2)
            if abs(rot[2]) < .999 or abs(turns-round(turns)) > .0001:
                raise ValueError('Expected horizontal axis-aligned zones')
            if round(turns) % 2:
                size = size[::-1]
        solid = re.search(r'\bboundingObject\s+(?!NULL\b)\w+', body+' '+proto)
        z = 0.
        if solid:
            if len(dims) != 3 or not 0 < dims[2] <= .02:
                raise ValueError('Check physical goal thickness '+color)
            z = max(0., pos[2]+dims[2]/2)
        zones[color] = Zone(color, np.array([*pos[:2], z+.030]), tuple(size))
    if set(zones) != set(RGB):
        raise ValueError(f'Need four named target zones. Found {sorted(zones)}. Check world and PROTO.')
    for a in zones.values():
        for b in zones.values():
            if a is not b and np.all(abs(a.center[:2]-b.center[:2]) <
                                     (np.array(a.size)+b.size)/2-.0001):
                raise ValueError(f'Overlapping target zones {a.color} and {b.color}')
    return zones


def fixture_colors(text, sim):
    """For offline validation and the isolated F13 fixture only."""
    found = {}
    for name, _, body, default in fields(text, sim):
        if re.fullmatch('TILE_0[1-8]', name):
            rgb = numbers(body, 'color') or numbers(default, 'color') or (1., 0., 0.)
            found[int(name[-1])] = label(rgb)
    if len(found) != 8:
        raise ValueError('Expected TILE_01 through TILE_08')
    return [found[i] for i in range(1, 9)]
