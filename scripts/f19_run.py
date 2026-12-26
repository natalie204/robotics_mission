#!/usr/bin/env python3
"""Launch one F19 simulation, run the selected test and release both drivers."""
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
from robotics_mission.f19_ros import execute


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
    source = {'integrated': 'floor', 'relay': 'relay'}.get(args.mode, 'deck')
    if source in ('floor', 'relay'):
        from ament_index_python.packages import get_package_share_directory
        installed = Path(get_package_share_directory('robotics_simulation'))
        for name in ('urdf/robot2_f19.urdf', 'launch/f19_right.launch.py'):
            if (installed/name).read_bytes() != (root/'src/robotics_simulation'/name).read_bytes():
                raise RuntimeError('F19 rebuild required for '+name)
    colors = None
    if source == 'deck':
        from ament_index_python.packages import get_package_share_directory
        from robotics_mission.f14_map import fixture_colors
        sim = Path(get_package_share_directory('robotics_simulation'))
        text = (sim/'worlds'/f'f19_right_{args.case}.wbt').read_text()
        if text != (root/'src/robotics_simulation/worlds'/f'f19_right_{args.case}.wbt').read_text():
            raise RuntimeError('F19 fixture differs from build. Rebuild and source the workspace.')
        colors = fixture_colors(text, sim)
    speed = 'fast' if args.fast else 'realtime'
    start_time = time.monotonic()
    launch = subprocess.Popen(
        ['ros2', 'launch', 'robotics_simulation', 'f19_right.launch.py', f'mode:={speed}',
         f'case:={args.case}', f'source:={source}'],
        start_new_session=True, env={**os.environ, TAG: token})
    tracked = DriverSet(root, token, launch.pid)
    try:
        print(f'F19 SID={launch.pid} mode={args.mode}', flush=True)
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
        if args.mode in ('relay', 'integrated'):
            from f19_deck import empty_approach
            with empty_approach():
                if args.mode == 'relay':
                    from robotics_mission import f18_ros
                    print('F19 RELAY testing robot2 to first verified tray load', flush=True)
                    f18_ros.execute('load')
                else:
                    from f19_cargo import paired_cargo
                    with paired_cargo():
                        execute(args.mode, colors)
        else:
            execute(args.mode, colors)
        print('PASS F19', args.mode.upper(), flush=True)
        print(f'F19 ELAPSED mode={speed} wall_s={time.monotonic()-start_time:.1f}', flush=True)
    except Exception as exc:
        print('F19 FAILURE BEFORE SHUTDOWN:', type(exc).__name__, str(exc), flush=True)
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
    print('F19 CLEANUP VERIFIED', flush=True)


MODES = ('cross', 'load', 'pair', 'transport', 'integrated')


def suite(root):
    """Run isolated processes so driver teardown completes before the next test."""
    parser = argparse.ArgumentParser(description='Run F19.2 through F19.6')
    parser.add_argument('--start', choices=MODES, default=MODES[0])
    parser.add_argument('--case', type=int, default=0, choices=range(6))
    parser.add_argument('--fast', action='store_true')
    args = parser.parse_args(sys.argv[2:])
    logs = Path.home()/'robotics_logs'/'f19'
    logs.mkdir(parents=True, exist_ok=True)
    import tempfile
    folder = Path(tempfile.mkdtemp(prefix='run_', dir=logs))
    (logs/'latest.txt').write_text(folder.name+'\n')
    print('F19 LOG FOLDER', folder, flush=True)
    for mode in MODES[MODES.index(args.start):]:
        cmd = [sys.executable, '-u', str(root/'scripts/f19.py'), mode, '--case', str(args.case)]
        if args.fast:
            cmd.append('--fast')
        path = folder/(mode+'.log')
        print('F19 START', mode, path, flush=True)
        with path.open('w') as stream:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, errors='replace') as child:
                for line in child.stdout:
                    stream.write(line)
                    stream.flush()
                    print(line, end='', flush=True)
                result = child.wait()
        log = path.read_text()
        markers = ['F19 CROSS VERIFIED', 'F19 FIRST IN TRAY', 'F19 PAIR VERIFIED',
                   'F19 DUAL TRIP VERIFIED', 'F19 BOTH RETAINED']
        needed = markers[:MODES.index(mode)+1] if mode in MODES[:3] else list(markers)
        if mode == 'integrated':
            needed[:0] = ['F18 ROBOT1 CLEAR', 'F18 DUAL CROSSING VERIFIED',
                          'F18 OUTPUT VERIFIED 1 ', 'F18 OUTPUT VERIFIED 2 ',
                          'F18 RX 2 ACK 4', 'F19 LIVE HANDOFF VERIFIED']
        needed += ['PASS F19 '+mode.upper(), 'DRIVERS CLEAR', 'CAMERA CLEAR',
                   'F19 CLEANUP VERIFIED']
        if result or 'F19 FAILURE BEFORE SHUTDOWN' in log:
            sys.exit(f'F19 STOPPED {mode} log={path}')
        k = 0
        for marker in needed:
            k = log.find(marker, k)
            if k < 0:
                sys.exit(f'F19 STOPPED {mode} missing {marker} log={path}')
            k += len(marker)
        print('F19 CHECK VERIFIED', mode, flush=True)
    print('PASS F19 SUITE FROM', args.start, flush=True)


def main():
    """Run from the root of the Jazzy workspace."""
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parents[1]
    if root != Path.cwd().resolve():
        parser.error('Run from the root of robotics_ws')
    if sys.argv[1:2] == ['suite']:
        suite(root)
        return
    parser.add_argument('mode', choices=MODES+('relay', 'cleanup'))
    parser.add_argument('--case', type=int, default=0, choices=range(6))
    parser.add_argument('--fast', action='store_true')
    parser.add_argument('--sid', type=int)
    args = parser.parse_args()
    if (args.mode == 'cleanup') != (args.sid is not None):
        parser.error('Use cleanup --sid NUMBER only for a closed F19 session')
    root = Path(__file__).resolve().parents[1]
    if root != Path.cwd().resolve():
        parser.error('Run from the root of robotics_ws')
    pidfd_check()
    rclpy.init(args=[])
    probe = rclpy.create_node('f19_camera_probe_'+str(os.getpid()))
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
        sys.exit(f'BLOCKED F19: {exc}')
