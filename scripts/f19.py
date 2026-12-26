#!/usr/bin/env python3
"""F19.1. Offline right-side approach for robot1 after F18. No motor commands."""
import argparse
from pathlib import Path
import re

import numpy as np
from robotics_mission import f11_core as deck
from robotics_mission import f13_core as empty
from robotics_mission import f14_core as floor
from robotics_mission.f09_core import AISLE, Tasks
from robotics_mission.f10_core import DOCK, slot
from robotics_mission.f14_map import fixture_colors


def docking(index, point):
    if not deck.valid_site(point, deck.output(index)):
        raise ValueError(f'Wrong F18 slot {index} at {point}')
    return float(point[0]), DOCK


def approach(points):
    """Check the empty crossing, then back out before changing slot with a tray."""
    a, b = [docking(i, points[i-1]) for i in (1, 2)]
    start = (float(slot(1)[0]), AISLE)
    via = (a[0], AISLE)
    empty.guard(start, via)
    empty.guard(via, a)
    moves = [(a[0], AISLE), (b[0], AISLE), b]
    if not floor.checked_path(a, moves, floor.geometry([], True)):
        raise ValueError('Unsafe tray route between the output slots')
    return [start, via, a], moves


def plan(sim, case, evidence=None):
    text = (sim/'worlds'/f'f17_pair_{case}.wbt').read_text()
    tasks = Tasks(fixture_colors(text, sim)).plan['pairs'][:2]
    points = [deck.output(i) for i in (1, 2)]
    if evidence is not None:
        if ('PASS F18 INTEGRATED' not in evidence or 'F18 CLEANUP VERIFIED' not in evidence
                or 'F18 RX 2 ACK 4' not in evidence):
            raise ValueError('Need a complete F18 integrated log')
        rows = re.findall(r'F18 OUTPUT VERIFIED (\d+) (\d+) (\w+) (\w+)\s+\[([^\]]+)\]', evidence)
        if len(rows) != 2 or rows[0][1] == rows[1][1]:
            raise ValueError('Expected two distinct verified cube IDs')
        if f'F18 ROBOT1 CLEAR {rows[0][1]} {rows[1][1]}' not in evidence:
            raise ValueError('Handoff IDs changed')
        for job, (i, uid, color, target, xyz) in zip(tasks, rows):
            if (int(i), color, target) != (job['index'], job['cube'], job['zone']):
                raise ValueError('Handoff differs from the selected matrix')
            p = np.array([float(v) for v in xyz.split()])
            if p.shape != (3,) or not np.isfinite(p).all():
                raise ValueError('Invalid output position')
            points[int(i)-1] = p
    first, second = approach(points)
    print('F19 CASE', case, [(j['cube'], j['zone']) for j in tasks])
    print('F19 EMPTY PATH', first, 'TRAY PATH', second)


if __name__ == '__main__':
    import sys
    if sys.argv[1:2] != ['plan']:
        from f19_run import entry
        entry()
        sys.exit(0)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['plan'])
    parser.add_argument('--integrated-log', type=Path)
    args = parser.parse_args()
    sim = Path(__file__).resolve().parents[1]/'src/robotics_simulation'
    for case in range(6):
        plan(sim, case)
    if args.integrated_log:
        plan(sim, 0, args.integrated_log.read_text(errors='replace'))
    print('PASS F19.1 OFFLINE APPROACH')
