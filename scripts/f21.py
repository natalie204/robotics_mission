#!/usr/bin/env python3
"""Check or execute the F21 two-batch mission in a single Webots launch."""
import argparse
import ast
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import f21_core as core


def evidence(text, mode):
    core.require('BLOCKED F21' not in text and 'F21 FAILURE BEFORE SHUTDOWN' not in text,
                 'mission failure')
    order = re.findall(r'^F21 ORDER (\[.*\])$', text, re.M)
    core.require(len(order) == 1 and text.count('F21 SID=') == 1, 'expected one mission')
    jobs = ast.literal_eval(order[0])
    core.require(len(jobs) == 4 and all(len(set(col)) == 4 for col in zip(*jobs)),
                 'duplicate IDs or colors')
    ids = [row[0] for row in jobs]
    markers = ['F21 ORDER ']
    for i in range(1 if mode == 'return' else 2):
        a, b = ids[2*i:2*i+2]
        markers.extend([f'F21 BATCH START {i+1} {[a,b]}',
                        f'F17 DUAL TRIP VERIFIED {a} {b} ',
                        f'F18 DUAL CROSSING VERIFIED {a} {b} ',
                        'F18 RX 2 ACK 4', f'F21 ACK {i+1} {[a,b]}',
                        f'F19 DUAL TRIP VERIFIED {a} {b} ',
                        f'F20 BUFFER VERIFIED {b} '])
        for k, (uid, color, zone) in enumerate(jobs[2*i:2*i+2], 1):
            if k == 2:
                markers.append(f'F20 SECOND LIFT VERIFIED {uid} ')
            markers.append(f'F20 ZONE VERIFIED {k} {uid} {color} -> {zone} ')
        markers.extend([f'F20 AUDIT VERIFIED 2 {b}', f'F20 AUDIT VERIFIED 1 {a}',
                        f'F21 BATCH VERIFIED {i+1} {[a,b]}'])
        if i == 0:
            markers.append('F21 EMPTY RETURN VERIFIED')
    if mode == 'full':
        markers.extend([f'F21 RECHECK VERIFIED 1 {ids[0]}', f'F21 RECHECK VERIFIED 2 {ids[1]}',
                        'F21 ALL FOUR VERIFIED '+str(ids)])
    markers.extend(['PASS F21 '+mode.upper(), 'DRIVERS CLEAR', 'CAMERA CLEAR',
                    'F21 CLEANUP VERIFIED'])
    pos = 0
    for marker in markers:
        ix = text.find(marker, pos)
        core.require(ix >= 0, 'missing or out of order '+marker)
        pos = ix+len(marker)


def main():
    if sys.argv[1:2] == ['--worker']:
        sys.argv.pop(1)
        from f21_run import entry
        entry()
        return
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('mode', choices=['plan', 'return', 'full'])
    cli.add_argument('--case', type=int, choices=range(6), default=0)
    speed = cli.add_mutually_exclusive_group()
    speed.add_argument('--fast', action='store_true', help='default Webots mode')
    speed.add_argument('--realtime', action='store_true')
    cli.add_argument('--photo', type=int, default=0)
    args = cli.parse_args()
    if args.mode == 'plan':
        sim = Path(__file__).resolve().parents[1]/'src/robotics_simulation'
        for case in range(6):
            zones, colors = core.delivery.layout(sim, case, True)
            paths = core.plan(zones, colors)
            print('F21 PLAN', case, core.batches(colors), 'paths', len(paths))
        print('PASS F21.1 PLAN 6/6')
        return
    logs = Path.home()/'robotics_logs/f21'
    logs.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix='run_', dir=logs))
    path = folder/(args.mode+'.log')
    (logs/'latest.txt').write_text(str(path)+'\n')
    print('F21 LOG', path, flush=True)
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', *sys.argv[1:]]
    with path.open('w') as stream, subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, errors='replace') as child:
        try:
            for line in child.stdout:
                print(line, end='', flush=True)
                stream.write(line)
                stream.flush()
        except KeyboardInterrupt:
            child.wait()
            raise
        core.require(child.wait() == 0, 'stopped. Inspect '+str(path))
    evidence(path.read_text(errors='replace'), args.mode)
    print('PASS F21 FOUR CUBES TWO BATCHES' if args.mode == 'full' else 'PASS F21 EMPTY RETURN')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, ValueError, RuntimeError) as err:
        sys.exit('STOPPED F21 '+str(err))
