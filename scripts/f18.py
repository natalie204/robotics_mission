#!/usr/bin/env python3
"""Launch one F18 simulation, run the selected test and release both drivers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from f18_session import (
    Camera, DriverSet, TAG, drivers, finish_case, pidfd_check, recover,
    report_drivers, wait_clear,
)
import rclpy
from robotics_control.f04_ros import config_path
from robotics_mission.f18_ros import execute


def run_case(args, root, camera):
    """Use a unique driver token per attempt. Always clean up on failure."""
    if not config_path('robot1').is_file():
        raise RuntimeError('Missing config/f04_robot1.json. Restore the successful F04 file.')
    if not config_path('robot2').is_file():
        raise RuntimeError('Missing config/f04_robot2.json. Run python3 scripts/f11.py calibrate')
    wait_clear(camera, 45)
    if any(item['exact'] and item['domain'] == os.environ.get('ROS_DOMAIN_ID', '0')
           for item in drivers(root)):
        report_drivers(root)
        raise RuntimeError('Existing F18 driver found. Check the previous launch first.')
    token = uuid.uuid4().hex
    source = 'floor' if args.mode == 'integrated' else 'deck'
    speed = 'fast' if args.fast else 'realtime'
    start_time = time.monotonic()
    launch = subprocess.Popen(
        ['ros2', 'launch', 'robotics_simulation', 'f18_deck.launch.py', f'mode:={speed}',
         f'case:={args.case}', f'source:={source}'],
        start_new_session=True, env={**os.environ, TAG: token})
    tracked = DriverSet(root, token, launch.pid)
    try:
        print(f'F18 SID={launch.pid} mode={args.mode}', flush=True)
        end = time.monotonic()+100
        first = camera.frames
        while rclpy.ok():
            tracked.refresh()
            names = camera.sample()
            if launch.poll() is not None or len(names) > 1:
                raise RuntimeError(f'Launch ended or camera conflict: {names}')
            if time.monotonic() > end:
                raise RuntimeError(f'Startup timeout: {names}, drivers={tracked.seen}')
            if (len(names) == 1 and camera.frames > first and
                    len(tracked.seen) == 2 and len(tracked.alive()) == 2):
                break
        if not rclpy.ok():
            raise KeyboardInterrupt
        execute(args.mode)
        print(f'F18 ELAPSED mode={speed} wall_s={time.monotonic()-start_time:.1f}', flush=True)
    except Exception as exc:
        print('F18 FAILURE BEFORE SHUTDOWN:', type(exc).__name__, str(exc), flush=True)
        raise
    finally:
        failed = sys.exc_info()[0] is not None
        finish_case(None, launch, tracked)
        if rclpy.ok():
            try:
                wait_clear(camera, 45)
            except RuntimeError as cleanup:
                if not failed:
                    raise
                print('CAMERA CLEANUP:', cleanup, flush=True)
    print('F18 CLEANUP VERIFIED', flush=True)


def main():
    """Run from the root of the Jazzy workspace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'scan', 'load', 'pair', 'transport',
                                         'stage', 'integrated', 'cleanup'))
    parser.add_argument('--case', type=int, default=0, choices=range(6))
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--sid', type=int)
    args = parser.parse_args()
    if (args.mode == 'cleanup') != (args.sid is not None):
        parser.error('Use cleanup --sid NUMBER only for a closed F18 session')
    root = Path(__file__).resolve().parents[1]
    if root != Path.cwd().resolve():
        parser.error('Run from the root of robotics_ws')
    pidfd_check()
    rclpy.init(args=[])
    probe = rclpy.create_node('f18_camera_probe_'+str(os.getpid()))
    try:
        camera = Camera(probe)
        if args.mode == 'cleanup':
            report_drivers(root)
            recover(root, camera, args.sid)
            wait_clear(camera, 45)
        else:
            run_case(args, root, camera)
    finally:
        probe.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError,
            subprocess.SubprocessError) as exc:
        sys.exit(f'BLOCKED F18: {exc}')
