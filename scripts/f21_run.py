#!/usr/bin/env python3
"""Launch one F21 simulation, run the selected test and release both drivers."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

from f19_session import (
    Camera, DriverSet, TAG, drivers, finish_case, pidfd_check, recover,
    report_drivers, wait_clear,
)
import rclpy
from robotics_control.f04_ros import config_path
from f19_cargo import paired_cargo
from f19_deck import empty_approach
import f20_core as core
from f21_motion import execute
import f21_core
from f21_r2 import robot2_feedback
from f21_r1 import robot1_feedback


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
        raise RuntimeError('Existing F19 driver found. Check the previous launch first.')
    token = uuid.uuid4().hex

    from ament_index_python.packages import get_package_share_directory
    installed = Path(get_package_share_directory('robotics_simulation'))
    source = 'floor'
    name = f'f17_pair_{args.case}.wbt'
    for path in ('urdf/robot1_f19.urdf', 'urdf/robot2_f19.urdf', 'launch/f19_right.launch.py',
                 'worlds/'+name):
        if (installed/path).read_bytes() != (root/'src/robotics_simulation'/path).read_bytes():
            raise RuntimeError('Rebuild required for '+path)
    zones, colors = core.layout(installed, args.case, True)
    f21_core.plan(zones, colors)
    speed = 'fast' if args.fast else 'realtime'
    print('F21 WORLD', name, 'mode='+speed, flush=True)
    start_time = time.monotonic()
    launch = subprocess.Popen(
        ['ros2', 'launch', 'robotics_simulation', 'f19_right.launch.py', f'mode:={speed}',
         f'case:={args.case}', f'source:={source}'],
        start_new_session=True, env={**os.environ, TAG: token})
    tracked = DriverSet(root, token, launch.pid)
    try:
        print(f'F21 SID={launch.pid} mode={args.mode}', flush=True)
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

        with empty_approach(), paired_cargo(), robot2_feedback(), robot1_feedback():
            execute(args.mode, colors, zones)
        if args.photo:
            import select
            print(f'F21 PHOTO READY {args.photo}s. Enter to finish early.', flush=True)
            if sys.stdin.isatty():
                if select.select([sys.stdin], [], [], args.photo)[0]:
                    sys.stdin.readline()
            else:
                time.sleep(args.photo)
        print('PASS F21', args.mode.upper(), flush=True)
        print(f'F21 ELAPSED mode={speed} wall_s={time.monotonic()-start_time:.1f}', flush=True)
    except Exception as exc:
        print('F21 FAILURE BEFORE SHUTDOWN:', type(exc).__name__, str(exc), flush=True)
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
    print('F21 CLEANUP VERIFIED', flush=True)



MODES = ('return', 'full')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=MODES+('cleanup',))
    parser.add_argument('--case', type=int, default=0, choices=range(6))
    speed = parser.add_mutually_exclusive_group()
    speed.add_argument('--fast', dest='fast', action='store_true', default=True)
    speed.add_argument('--realtime', dest='fast', action='store_false')
    parser.add_argument('--photo', type=int, default=0)
    parser.add_argument('--sid', type=int)
    args = parser.parse_args()
    if not 0 <= args.photo <= 600:
        parser.error('Photo time must be 0 to 600 seconds')
    if (args.mode == 'cleanup') != (args.sid is not None):
        parser.error('Use cleanup --sid NUMBER only for a closed F19 session')
    root = Path(__file__).resolve().parents[1]
    if root != Path.cwd().resolve():
        parser.error('Run from the root of robotics_ws')
    pidfd_check()
    rclpy.init(args=[])
    probe = rclpy.create_node('f21_camera_probe_'+str(os.getpid()))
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


def entry():
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ValueError, TypeError, KeyError,
            subprocess.SubprocessError) as exc:
        sys.exit(f'BLOCKED F21: {exc}')
