#!/usr/bin/env python3
"""F20.1 check the retention handoff, target assignments and nominal docking points."""
import argparse
import ast
import math
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
from robotics_mission import f14_core as floor
from robotics_mission import f19_core as right
from robotics_mission.f14_map import fixture_colors, read_zones


def require(ok, message):
    if not ok:
        raise ValueError(message)


def handoff(text):
    """Use measured IDs only within this completed simulation."""
    matrix = re.findall(r'MATRIX (\[[^\n]+?\]) stable 5\b', text)
    pairs = re.findall(r'F19 BOTH RETAINED (\d+) (\d+) base\s*\[([^\]]+)\]', text)
    require(matrix and len(pairs) == 1 and 'PASS F19 INTEGRATED' in text
            and 'F19 CLEANUP VERIFIED' in text and 'BLOCKED F19' not in text,
            'Need a complete F19 integrated log')
    a, b, coords = pairs[0]
    xyz = tuple(map(float, coords.split()))
    require(len(xyz) == 3 and np.isfinite(xyz).all() and math.dist(xyz[:2], right.END) <= .013,
            'Wrong transfer endpoint')
    colors = ast.literal_eval(matrix[0])
    jobs = right.jobs(colors, [int(a), int(b)])
    for job in jobs:
        i, uid, c, zone = [job[k] for k in ('index', 'uid', 'cube', 'zone')]
        require(f'F19 MATCH VERIFIED {i} {uid} {c} zone {zone} ' in text
                and f'F18 OUTPUT VERIFIED {i} {uid} {c} {zone} ' in text,
                'Handoff differs from live matrix')
    return colors, jobs


def plan(sim, case, live=None):
    """Validate destinations only. Physical unloading and transit are separate tests."""
    w = (sim/'worlds'/f'f17_pair_{case}.wbt').read_text()
    zones = read_zones(w, sim)
    colors = fixture_colors(w, sim)
    jobs = right.jobs(colors)
    if live is not None:
        measured, jobs = handoff(live)
        require(colors == measured, 'F19 matrix does not match the selected world')
    placed = []
    for job, role in zip(jobs, ('tray', 'gripper')):
        zone = zones[job['zone']]
        dock = floor.station_for(zone, [.420, 0.])
        require(floor.legal(dock, dock, floor.geometry(placed, True)), 'Unsafe nominal dock')
        uid = job.get('uid', job['index'])
        floor.verify(zone, dict(job, uid=uid), uid, zone.center, np.eye(3))
        placed.append(zone.center)
        print('F20', 'live' if live is not None else 'case', case, role,
              'uid', job.get('uid', 'fixture'), job['cube'], '->', job['zone'],
              'target_m', zone.center.round(4), 'nominal_base_m', dock.round(4))
    return jobs


def evidence(text, mode):
    require('F20 FAILURE BEFORE SHUTDOWN' not in text and 'BLOCKED F20' not in text,
            'F20 failure in '+mode)
    matches = re.findall(r'F20 PAIR RECEIVED (\d+) (\d+)\b', text)
    require(len(matches) == 1 and matches[0][0] != matches[0][1], 'Missing verified pair')
    a, b = matches[0]
    markers = []
    if mode == 'integrated':
        markers = [f'F17 DUAL TRIP VERIFIED {a} {b} ', f'F18 DUAL CROSSING VERIFIED {a} {b} ',
                   'F18 RX 2 ACK 4', 'F19 LIVE HANDOFF VERIFIED']
    markers += [f'F19 DUAL TRIP VERIFIED {a} {b} ', f'F20 PAIR RECEIVED {a} {b}',
                f'F20 BUFFER VERIFIED {b} ', f'F20 ZONE VERIFIED 1 {a} ',
                f'F20 SECOND LIFT VERIFIED {b} ', f'F20 ZONE VERIFIED 2 {b} ',
                f'F20 AUDIT VERIFIED 2 {b}', f'F20 AUDIT VERIFIED 1 {a}',
                f'F20 BOTH DELIVERED {a} {b} in order', 'PASS F20 '+mode.upper(),
                'DRIVERS CLEAR', 'CAMERA CLEAR', 'F20 CLEANUP VERIFIED']
    end = 0
    for marker in markers:
        start = text.find(marker, end)
        require(start >= 0, 'Missing confirmation '+marker)
        end = start+len(marker)


def suite():
    parser = argparse.ArgumentParser(description='Run the F20 right-side and integrated tests')
    parser.add_argument('--case', type=int, choices=range(6), default=0)
    parser.add_argument('--start', choices=['verify', 'integrated'], default='verify')
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--fixture-only', action='store_true')
    args = parser.parse_args(sys.argv[2:])
    if args.fixture_only and args.start == 'integrated':
        parser.error('Choose fixture or integrated')
    folder = Path.home()/'robotics_logs/f20'
    folder.mkdir(parents=True, exist_ok=True)
    logs = Path(tempfile.mkdtemp(prefix='pair_', dir=folder))
    (folder/'latest.txt').write_text(logs.name+'\n')
    print('F20 LOGS', logs, flush=True)
    modes = ['verify', 'integrated']
    if args.fixture_only:
        modes = ['verify']
    elif args.start == 'integrated':
        modes = ['integrated']
    for mode in modes:
        cmd = [sys.executable, '-u', str(Path(__file__).resolve()), mode,
               '--case', str(args.case)]
        if args.fast:
            cmd.append('--fast')
        path = logs/(mode+'.log')
        print('F20 START', mode, path, flush=True)
        with path.open('w') as stream, subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, errors='replace') as child:
            for line in child.stdout:
                print(line, end='', flush=True)
                stream.write(line)
                stream.flush()
            if child.wait():
                sys.exit(f'F20 STOPPED {mode} log={path}')
        try:
            evidence(path.read_text(errors='replace'), mode)
        except ValueError as exc:
            sys.exit(f'F20 STOPPED {exc} log={path}')
        print('VERIFIED F20', mode, flush=True)
    if 'integrated' in modes:
        print('PASS F20.7 INTEGRATED PAIR', flush=True)


if __name__ == '__main__':
    if sys.argv[1:2] == ['suite']:
        suite()
        sys.exit(0)
    if sys.argv[1:2] and sys.argv[1] not in ('plan', 'routes', '-h', '--help'):
        from f20_run import entry
        entry()
        sys.exit(0)
    parser = argparse.ArgumentParser(description='F20 plan, routes, stage, first, repick, second, verify, integrated or suite')
    parser.add_argument('mode', choices=['plan', 'routes'])
    parser.add_argument('--integrated-log', type=Path)
    parser.add_argument('--case', type=int, default=0, choices=range(6))
    args = parser.parse_args()
    sim = Path(__file__).resolve().parents[1]/'src/robotics_simulation'
    for k in range(6):
        plan(sim, k)
    if args.integrated_log:
        plan(sim, args.case, args.integrated_log.read_text(errors='replace'))
        print('PASS F20.1 LIVE LOG MATCH')
    print('PASS F20.1 TARGET PLAN 6/6')

    if args.mode == 'routes':
        import f20_core as core
        for k in range(6):
            for integrated in (False, True):
                zones, colors = core.layout(sim, k, integrated)
                jobs = right.jobs(colors)
                paths = core.plan(zones, jobs)
                print('F20 ROUTES', k, 'live' if integrated else 'fixture',
                      [(j['cube'], j['zone']) for j in jobs], 'segments', list(map(len, paths)))
        print('PASS F20.2 ROUTES 12/12')
