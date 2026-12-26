#!/usr/bin/env python3
"""Launch one F14 simulation, run the selected test and release both drivers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from f14_session import (
    Camera, DriverSet, TAG, drivers, finish_case, pidfd_check, recover,
    report_drivers, wait_clear,
)
import rclpy
from robotics_control.f04_ros import config_path
from robotics_mission.f14_ros import execute, layout, plan


def run_case(args, root, camera, zones, jobs):
    """Use a unique driver token per attempt. Always clean up on failure."""
    if not config_path('robot1').is_file():
        raise RuntimeError('Missing config/f04_robot1.json. Restore the successful F04 file.')
    if not config_path('robot2').is_file():
        raise RuntimeError('Missing config/f04_robot2.json. Run python3 scripts/f11.py calibrate')
    wait_clear(camera, 45)
    if any(item['exact'] and item['domain'] == os.environ.get('ROS_DOMAIN_ID', '0')
           for item in drivers(root)):
        report_drivers(root)
        raise RuntimeError('Existing F14 driver found. Check the previous launch first.')
    token = uuid.uuid4().hex
    fixture = 'yes' if args.mode in ('deliver', 'cross') else 'no'
    speed = 'fast' if args.fast else 'realtime'
    start_time = time.monotonic()
    launch = subprocess.Popen(
        ['ros2', 'launch', 'robotics_simulation', 'f14_delivery.launch.py', f'case:={args.case}',
         f'mode:={speed}', f'fixture:={fixture}'],
        start_new_session=True, env={**os.environ, TAG: token})
    tracked = DriverSet(root, token, launch.pid)
    try:
        print(f'F14 SID={launch.pid} mode={args.mode} case={args.case}', flush=True)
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
        execute(args.mode, args.index, zones, jobs)
        print(f'F14 ELAPSED mode={speed} wall_s={time.monotonic()-start_time:.1f}', flush=True)
    except Exception as exc:
        print('F14 FAILURE BEFORE SHUTDOWN:', type(exc).__name__, str(exc), flush=True)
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
    print('F14 CLEANUP VERIFIED', flush=True)


def main():
    """Run from the root of the Jazzy workspace."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('plan', 'cross', 'deliver', 'first', 'run', 'cleanup'))
    parser.add_argument('--index', type=int, choices=range(1, 5), default=1)
    parser.add_argument('--fast', action='store_true', help='Request Webots fast mode')
    parser.add_argument('--case', type=int, choices=range(6), default=0)
    parser.add_argument('--sid', type=int)
    args = parser.parse_args()
    if args.index != 1 and args.mode not in ('deliver', 'cross'):
        parser.error('--index selects an isolated delivery only')
    if args.mode in ('deliver', 'cross') and args.case:
        parser.error('The F13 fixture has only case 0. Use first or run with --case.')
    if (args.mode == 'cleanup') != (args.sid is not None):
        parser.error('Use cleanup --sid NUMBER only for a closed F14 session')
    root = Path(__file__).resolve().parents[1]
    if root != Path.cwd().resolve():
        parser.error('Run from the root of robotics_ws')
    zones = jobs = None
    if args.mode != 'cleanup':
        from ament_index_python.packages import get_package_share_directory
        sim = Path(get_package_share_directory('robotics_simulation'))
        if args.mode == 'plan':
            plan(sim, args.case)
            return
        if args.mode in ('deliver', 'cross'):
            zones, jobs = plan(sim, 0, fixture=True)
        else:
            zones, _ = layout(sim, args.case)
    pidfd_check()
    rclpy.init(args=[])
    probe = rclpy.create_node('f14_camera_probe_'+str(os.getpid()))
    try:
        camera = Camera(probe)
        if args.mode == 'cleanup':
            report_drivers(root)
            recover(root, camera, args.sid)
            wait_clear(camera, 45)
        else:
            run_case(args, root, camera, zones, jobs)
    finally:
        probe.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
        sys.exit(f'BLOCKED F14: {exc}')
