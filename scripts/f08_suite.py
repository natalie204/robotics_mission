#!/usr/bin/env python3
"""F08 suite with per-case Webots driver tracking, cleanup and camera checks."""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import select
import signal
import subprocess
import sys
import tempfile
import time
import uuid

TOPIC = '/robot1/camera/image_raw'
ORIGINAL = 'eb3914945ffff0ff6d69f9af2041f5e6722e12b1327d8c4efdc17a016c9e1aa2'


CAMERA_FIX = 'f7752968a7b6842a245ff92d2ec33674890166d2394617064687eb89b78de7d1'


DRIVER_FIX = 'f02936bd19e712bbeea089b65c9c6931950720874a628bb9aa12af25fe2f8446'


def install():
    """Update only the known original F08 suite. Preserve local changes."""
    dest = Path.cwd()/'scripts/f08_suite.py'
    if dest.is_symlink() or not dest.is_file() or not dest.with_name('f08_matrix.py').is_file():
        raise RuntimeError('Run --install from the root of robotics_ws with F08 installed')
    new = Path(__file__).read_bytes()
    old = dest.read_bytes()
    if old == new:
        print('F08 session recovery already installed')
        return
    if sha256(old.replace(b'\r\n', b'\n')).hexdigest() not in (ORIGINAL, CAMERA_FIX, DRIVER_FIX):
        raise RuntimeError('Local edits detected, preserved scripts/f08_suite.py. '
                           'Run the downloaded script directly from robotics_ws without --install.')
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as handle:
        temp = Path(handle.name)
        handle.write(new)
    try:
        temp.chmod(dest.stat().st_mode & 0o777)
        if dest.read_bytes() != old:
            raise RuntimeError('Suite changed during installation')
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    print('F08 SESSION RECOVERY INSTALLED', dest)


class Camera:
    """Monitor publishers and received images independently on the same ROS domain."""

    def __init__(self, node):
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Image
        self.node = node
        self.frames = 0
        self.latest = None
        self.sub = node.create_subscription(Image, TOPIC, self.receive, qos_profile_sensor_data)

    def receive(self, msg):
        self.frames += 1
        self.latest = time.monotonic()

    def sample(self):
        import rclpy
        if not rclpy.ok():
            raise RuntimeError('ROS stopped')
        rclpy.spin_once(self.node, timeout_sec=.1)
        infos = self.node.get_publishers_info_by_topic(TOPIC)
        return sorted(i.node_namespace.rstrip('/')+'/'+i.node_name for i in infos)


def wait_clear(camera, timeout, diagnose=False):
    """Wait for 3 continuous quiet seconds. Never ignore a silent endpoint."""
    start = time.monotonic()
    calm = start
    first = camera.frames
    prev = None
    report = start
    observed = False
    while True:
        names = camera.sample()
        now = time.monotonic()
        frames = camera.frames-first
        if names or (camera.latest is not None and camera.latest >= start and
                     now-camera.latest < .25):
            calm = now
            observed = True
        if prev != names or now >= report:
            print(f'CAMERA {now-start:.1f}s publishers={len(names)} '
                  f'nodes={names} frames={frames}', flush=True)
            prev = names
            report = now+3
        if now-calm >= 3:
            print('CAMERA CLEAR'+(' after waiting' if observed else ''), flush=True)
            return True
        if now-start >= timeout:
            recent = camera.latest is not None and now-camera.latest < 2 and frames > 0
            status = 'FRAMES RECEIVED' if recent else 'PUBLISHER STILL VISIBLE / NO RECENT FRAMES'
            print(f'CAMERA BUSY: {status}, nodes={names}, frames={frames}', flush=True)
            if diagnose:
                return False
            raise RuntimeError('Camera did not clear. No new Webots process was started. '
                               'Check ros2 topic info /robot1/camera/image_raw -v')


DRIVER = Path('/opt/ros/jazzy/lib/webots_ros2_driver/driver')
TAG = 'F08_LAUNCH_TOKEN'


def pidfd_check():
    """Fail before launch if Linux cannot signal via a stable process handle."""
    if not hasattr(os, 'pidfd_open') or not hasattr(signal, 'pidfd_send_signal'):
        raise RuntimeError('Run under Ubuntu WSL2 with Python 3.12 and Linux pidfd support')
    fd = os.pidfd_open(os.getpid())
    try:
        signal.pidfd_send_signal(fd, 0)
    finally:
        os.close(fd)


def driver_info(pid, root):
    """Match the current user's real Jazzy Webots driver and robot namespace."""
    proc = Path('/proc')/str(pid)
    try:
        if proc.stat().st_uid != os.getuid():
            return None
        if os.readlink(proc/'exe') != str(DRIVER.resolve()):
            return None
        args = (proc/'cmdline').read_bytes().decode(errors='replace').split('\0')
        robot = next((r for r in ('robot1', 'robot2') if '__ns:=/'+r in args), None)
        if not robot:
            return None
        fields = (proc/'stat').read_text().rsplit(')', 1)[1].split()
        if fields[0] in ('Z', 'X'):
            return None
        params = [x.split(':=', 1)[1] for x in args if x.startswith('robot_description:=')]
        expected = root/'install/robotics_simulation/share/robotics_simulation/urdf'/(robot+'.urdf')
        exact = params == [str(expected)]
        env = dict(s.split(b'=', 1) for s in (proc/'environ').read_bytes().split(b'\0')
                   if b'=' in s)
        return dict(pid=pid, ppid=int(fields[1]), sid=int(fields[3]), robot=robot,
                    token=env.get(TAG.encode(), b'').decode(errors='replace'),
                    domain=env.get(b'ROS_DOMAIN_ID', b'0').decode(errors='replace'),
                    exact=exact, start=int(fields[19]))
    except (FileNotFoundError, ProcessLookupError, IndexError):
        return None


def drivers(root):
    """Read candidate driver metadata. Never use a process name alone for cleanup."""
    for name in os.listdir('/proc'):
        if name.isdecimal():
            try:
                info = driver_info(int(name), root)
            except PermissionError:
                continue
            if info:
                yield info


def domain():
    return os.environ.get('ROS_DOMAIN_ID', '0')


def report_drivers(root):
    found = list(drivers(root))
    for item in found:
        print('DRIVER {robot} pid={pid} parent={ppid} sid={sid} domain={domain} '
              'workspace_urdf={exact}'.format(**item), flush=True)
    if not found:
        print('No local robot1/robot2 Jazzy drivers found', flush=True)
    return found


def leader_running(sid):
    """Only a missing or terminated leader qualifies for session recovery."""
    try:
        status = (Path('/proc')/str(sid)/'stat').read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return status.rsplit(')', 1)[1].split()[0] not in ('Z', 'X')


def matches_session(info, sid):
    return (info['exact'] and info['domain'] == domain() and
            info['sid'] == sid and sid > 1 and info['pid'] != sid)


def suggest_recovery(root):
    for sid in sorted({i['sid'] for i in drivers(root) if matches_session(i, i['sid'])}):
        if not leader_running(sid):
            print(f'Closed session {sid}: after closing Webots use --cleanup-session {sid}',
                  flush=True)


def is_old(info):
    return info['exact'] and info['ppid'] == 1 and info['domain'] == domain()


class DriverSet:
    """Track both driver grandchildren across wrapper exit and reparenting."""

    def __init__(self, root, token, sid, legacy=False):
        self.root = root
        self.token = token
        self.sid = sid
        self.legacy = legacy
        self.targets = None
        self.handles = {}
        self.seen = set()
        self.last = -1e9

    def owns(self, info):
        if self.legacy:
            if self.sid is None:
                return is_old(info)
            if leader_running(self.sid):
                raise RuntimeError(f'Session leader {self.sid} still exists. Recovery stopped.')
            return (matches_session(info, self.sid) and
                    (info['pid'], info['start']) in self.targets)
        return (info['token'] == self.token or
                (not info['token'] and info['sid'] == self.sid and info['exact']
                 and info['domain'] == domain()))

    def refresh(self, force=False):
        now = time.monotonic()
        if not force and now-self.last < .25:
            return
        self.last = now
        for info in drivers(self.root):
            pid = info['pid']
            key = (pid, info['start'])
            if key in self.handles or not self.owns(info):
                continue
            # Recheck identity after opening the handle, even if a PID was reused.
            try:
                fd = os.pidfd_open(pid)
            except ProcessLookupError:
                continue
            try:
                fresh = driver_info(pid, self.root)
                if not fresh or fresh['start'] != key[1] or not self.owns(fresh):
                    continue
                self.handles[key] = (fd, fresh)
                fd = None
                self.seen.add(fresh['robot'])
                print(f"TRACK {fresh['robot']} driver pid={pid}", flush=True)
            finally:
                if fd is not None:
                    os.close(fd)

    def alive(self):
        poller = select.poll()
        for fd, _ in self.handles.values():
            poller.register(fd, select.POLLIN)
        exited = {fd for fd, event in poller.poll(0) if event}
        return [(fd, info) for fd, info in self.handles.values() if fd not in exited]

    def stop(self):
        """Use bounded escalation only for verified driver handles."""
        self.refresh(True)
        for sig, timeout in [(signal.SIGINT, 1.5), (signal.SIGTERM, 2.5), (signal.SIGKILL, 2)]:
            active = self.alive()
            if not active:
                return
            for fd, info in active:
                try:
                    current = driver_info(info['pid'], self.root)
                    if current is None:
                        continue
                    if current['start'] != info['start'] or not self.owns(current):
                        raise RuntimeError('Driver ownership changed. Stopping suite safely.')
                    print(f"{sig.name} {info['robot']} driver pid={info['pid']}", flush=True)
                    signal.pidfd_send_signal(fd, sig)
                except ProcessLookupError:
                    pass
            until = time.monotonic()+timeout
            while self.alive() and time.monotonic() < until:
                time.sleep(.08)
            self.refresh(True)
        if self.alive():
            raise RuntimeError(f"Drivers still running: {[i['pid'] for _, i in self.alive()]}")

    def verify(self):
        """Require two independent process scans after launch and wrappers exit."""
        for _ in range(2):
            self.refresh(True)
            if self.alive():
                self.stop()
            time.sleep(.25)
        self.refresh(True)
        if self.alive() or any(self.owns(i) for i in drivers(self.root)):
            raise RuntimeError('A driver remains. No further cases will be started.')
        print('DRIVERS CLEAR', flush=True)

    def close(self):
        for fd, _ in self.handles.values():
            os.close(fd)
        self.handles.clear()


def recover(root, camera, sid=None):
    """Recover matching drivers only. A selected closed SID can have any parent."""
    old = DriverSet(root, None, sid, legacy=True)
    if sid is not None:
        if sid <= 1 or sid == os.getsid(0) or leader_running(sid):
            raise RuntimeError(f'SID {sid} is active or invalid. No signals sent.')
        targets = [i for i in drivers(root) if matches_session(i, sid)]
        old.targets = {(i['pid'], i['start']) for i in targets}
        print(f'RECOVERY sid={sid} matched={[i["pid"] for i in targets]}', flush=True)
    try:
        old.refresh(True)
        if not old.alive():
            print('No matching old drivers. No signals sent.', flush=True)
            suggest_recovery(root)
            return
        print('Checking for live camera frames before recovery', flush=True)
        before = camera.frames
        until = time.monotonic()+4
        while time.monotonic() < until:
            camera.sample()
            if camera.frames != before:
                raise RuntimeError('Live camera data detected. Recovery cancelled.')
        old.stop()
        old.verify()
        if sid is not None and any(matches_session(i, sid) for i in drivers(root)):
            raise RuntimeError(f'Unexpected driver in SID {sid}. Inspect with --diagnose.')
    finally:
        old.close()


def finish_case(reader, launch, tracked):
    """Always clean up, including reader timeout, launch failure and Ctrl-C."""
    print('Stopping this F08 launch and checking both drivers', flush=True)
    saved = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        try:
            if reader is not None and reader.poll() is None:
                reader.terminate()
                try:
                    reader.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    reader.kill()
                    reader.wait(timeout=3)
        finally:
            try:
                if launch.poll() is None:
                    launch.send_signal(signal.SIGINT)
                # The launch system knows the wrapper PIDs, which can differ from driver PIDs.
                tracked.stop()
            finally:
                try:
                    launch.wait(timeout=22)
                except subprocess.TimeoutExpired as exc:
                    raise RuntimeError('F08 launch still open. No further cases started.') from exc
                finally:
                    tracked.verify()
    finally:
        tracked.close()
        for sig, handler in saved.items():
            signal.signal(sig, handler)


def check_case(case, camera, reader_path):
    """Check a single camera source. Stop only processes started by this run."""
    token = uuid.uuid4().hex
    launch = subprocess.Popen(
        ['ros2', 'launch', 'robotics_simulation', 'f08_matrix.launch.py', f'case:={case}'],
        start_new_session=True, env={**os.environ, TAG: token})
    tracked = DriverSet(reader_path.resolve().parents[1], token, launch.pid)
    print(f'F08 launch session SID={launch.pid}', flush=True)
    reader = None
    try:
        before = camera.frames
        deadline = time.monotonic()+90
        while True:
            tracked.refresh()
            names = camera.sample()
            if launch.poll() is not None:
                raise RuntimeError(f'Launch ended early in case {case}')
            if len(names) > 1:
                raise RuntimeError(f'Multiple camera publishers in case {case}: {names}')
            if time.monotonic() > deadline:
                raise RuntimeError(f'Startup timeout in case {case}, nodes={names}, drivers={tracked.seen}')
            if len(names) == 1 and camera.frames > before and len(tracked.seen) == 2:
                print(f'CAMERA READY {names[0]}', flush=True)
                break
        reader = subprocess.Popen([
            sys.executable, str(reader_path), 'test', '--case', str(case), '--timeout', '90',
            '--debug', f'/tmp/f08_case_{case}.png'])
        until = time.monotonic()+105
        while reader.poll() is None:
            if time.monotonic() > until:
                raise RuntimeError(f'Reader timed out in case {case}')
            tracked.refresh()
            names = camera.sample()
            if len(names) > 1:
                raise RuntimeError(f'Multiple camera publishers in case {case}: {names}')
            if launch.poll() is not None:
                raise RuntimeError(f'Launch ended early in case {case}')
        if reader.returncode or launch.poll() is not None:
            raise RuntimeError(f'Case {case} failed, inspect /tmp/f08_case_{case}.png')
    finally:
        finish_case(reader, launch, tracked)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--install', action='store_true')
    mode.add_argument('--diagnose', action='store_true', help='Only inspect ROS, no Webots launch')
    mode.add_argument('--cleanup-session', type=int, metavar='SID',
                      help='Recover robot1/2 drivers of a specific closed session only')
    mode.add_argument('--cleanup-orphans', action='store_true',
                      help='Only recover abandoned plain robot1/2 drivers with PPID 1, same '
                           'user, workspace and ROS domain. Close all simulations first.')
    parser.add_argument('--cases', type=int, choices=range(6), nargs='+', default=list(range(6)))
    parser.add_argument('--wait', type=int, default=45, help='Camera clearance timeout in seconds')
    args = parser.parse_args()
    if args.install:
        install()
        return
    if not 4 <= args.wait <= 300:
        parser.error('--wait must be in [4, 300]')
    path = Path(__file__).resolve().with_name('f08_matrix.py')
    if not path.is_file() or Path(__file__).name != 'f08_suite.py':
        path = Path.cwd()/'scripts/f08_matrix.py'
    if not args.diagnose and not path.is_file():
        raise RuntimeError('Run this script from robotics_ws after installing F08')
    if len(set(args.cases)) != len(args.cases):
        parser.error('Each case can be selected once')
    root = path.resolve().parents[1]
    if not args.diagnose:
        pidfd_check()
    import rclpy
    print('ROS_DOMAIN_ID='+os.environ.get('ROS_DOMAIN_ID', '0'), TOPIC, flush=True)
    rclpy.init(args=[])
    node = rclpy.create_node('f08_camera_probe_'+str(os.getpid()))
    try:
        camera = Camera(node)
        if args.diagnose:
            report_drivers(root)
            suggest_recovery(root)
            if not wait_clear(camera, args.wait, diagnose=True):
                return 2
            return 0
        if args.cleanup_orphans or args.cleanup_session is not None:
            report_drivers(root)
            recover(root, camera, args.cleanup_session)
            wait_clear(camera, args.wait)
            return 0
        if any(is_old(i) for i in drivers(root)):
            report_drivers(root)
            raise RuntimeError('Abandoned drivers found. Close Webots and run --cleanup-orphans.')
        suggest_recovery(root)
        print('Checking camera before the first case', flush=True)
        wait_clear(camera, args.wait)
        for case in args.cases:
            print(f'=== CASE {case}/5 ===', flush=True)
            check_case(case, camera, path)
            # Even after the last case, allow the ROS graph to remove the old endpoints.
            wait_clear(camera, args.wait)
            print(f'CASE {case} CLEANUP VERIFIED', flush=True)
        n = len(args.cases)
        print(f'PASS F08 SUITE: {n}/6 layouts, {8*n}/{8*n} positions', flush=True)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (OSError, RuntimeError, ImportError, subprocess.SubprocessError) as error:
        sys.exit(f'BLOCKED F08: {error}')
