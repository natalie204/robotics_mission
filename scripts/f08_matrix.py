#!/usr/bin/env python3
"""Read editable F08 tiles or check one of six independent Webots layouts."""
import argparse
import math
from pathlib import Path
import sys

from robotics_perception.f08_ros import run


# Test oracle only. The reader does not import it or use it for classification.
CASES = (
    'ygrb bgyr',
    'rybg gybr',
    'bgyr yrgb',
    'grby rbgy',
    'brgy ybgr',
    'gbyr rygb',
)
NAMES = dict(y='yellow', g='green', r='red', b='blue')


def main():
    """Publish live, read once, or compare the camera result to a known layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['read', 'test', 'live'])
    parser.add_argument('--case', type=int, choices=range(len(CASES)), default=None)
    parser.add_argument('--debug', type=Path)
    parser.add_argument('--topic', default='/robot1/camera/image_raw')
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--allow-repeat-targets', action='store_true')
    args = parser.parse_args()
    if args.timeout <= 0 or not math.isfinite(args.timeout):
        parser.error('Expected a positive timeout')
    if args.mode != 'test' and args.case is not None:
        parser.error('--case is reserved for test mode')
    expected = None
    if args.mode == 'test':
        args.case = args.case or 0
        expected = [NAMES[c] for c in CASES[args.case] if c != ' ']
    try:
        run(args, expected)
    except (ValueError, RuntimeError, ImportError, OSError) as exc:
        sys.exit(f'BLOCKED F08: {exc}')


if __name__ == '__main__':
    main()
