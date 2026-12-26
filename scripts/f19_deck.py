"""F19 robot2 empty approach only. No changes to the shared F11 controller."""
from contextlib import contextmanager
import math
import time
from types import SimpleNamespace

import numpy as np
import rclpy
from robotics_control.f04_math import wheel_command
from robotics_control.f04_ros import SensorUnavailable
from robotics_control.f06_ros import wait_until
from robotics_mission import f11_core as deck
from robotics_mission import f11_ros as two
from robotics_mission import f18_ros as platform
from robotics_mission.f09_ros import say


def stamp(msg):
    s = msg.header.stamp
    return s.sec*1_000_000_000+s.nanosec


class Approach(two.Deck):
    """Record both receipt and header times. Use the existing F04 pose checks."""

    def __init__(self):
        self.source = [-1, -1, -1]
        super().__init__(None)

    def on_gps(self, msg):
        super().on_gps(msg)
        self.source[0] = stamp(msg)

    def on_imu(self, msg):
        super().on_imu(msg)
        self.source[1] = stamp(msg)

    def on_motor_state(self, msg):
        if len(msg.name) != len(msg.position):
            raise ValueError('F19 invalid motor feedback')
        super().on_motor_state(msg)
        self.source[2] = stamp(msg)

    def ownership(self):
        if (self.cancelled or self.count_publishers(platform.WHEELS) != 1
                or self.count_publishers(platform.JOINTS)):
            raise RuntimeError('F19 robot2 cancelled or competing commands')
        if not self.inventory or self.inventory['wheel_order'] != self.calibration['wheel_order']:
            raise RuntimeError('F19 robot2 wheel order mismatch')

    def sample(self):
        joints = [self.joints.get(f'arm{i}', math.nan) for i in range(1, 6)]
        if not all(math.isfinite(x) and abs(x) < .07 for x in joints):
            raise RuntimeError('F19 robot2 arm not stowed')
        if self.gps is not None:
            if not all(map(math.isfinite, self.gps)) or abs(self.gps[2]-.297) > .035:
                raise RuntimeError('F19 unsafe robot2 deck elevation or GPS')
            deck.check_position(self.gps[:2])
        if self.imu is not None and (not all(map(math.isfinite, self.imu))
                                     or max(map(abs, self.imu[:2])) > .25):
            raise RuntimeError('F19 unsafe robot2 tilt or IMU')
        p = self.pose()
        if time.monotonic()-self.joint_time > .55:
            raise SensorUnavailable('F19 stale arm feedback')
        if min(self.source) < 0 or abs(self.source[0]-self.source[1]) > 250_000_000:
            raise SensorUnavailable('F19 GPS/IMU source times disagree')
        return p

    def recover(self, target, deadline, reason, attempt):
        self.stop()
        start = time.monotonic()
        limit = min(deadline, start+4.)
        previous = max(self.source)
        last_zero = last_set = start
        good = 0
        say('F19 R2 HOLD', target, 'attempt', attempt, str(reason))
        while rclpy.ok() and time.monotonic() < limit:
            rclpy.spin_once(self, timeout_sec=.025)
            self.ownership()
            now = time.monotonic()
            if now >= limit:
                break
            if now-last_zero >= .07:
                self.stop()
                last_zero = now
            # spin_once may deliver GPS before the matching IMU and joints.
            # Do not score a partially received set as an independent failure.
            complete = min(self.source) > previous
            try:
                p = self.sample()
            except SensorUnavailable as exc:
                reason = exc
                if complete or now-last_set > .45:
                    good = 0
                if complete:
                    previous = max(self.source)
                continue
            if not complete:
                continue
            previous = max(self.source)
            if previous-min(self.source) > 250_000_000:
                good = 0
                continue
            if now-last_set > .45:
                good = 0
            last_set = now
            good += 1
            if good >= 3 and .15 <= now-start and time.monotonic() < limit:
                deck.steer(p, target, False)
                say('F19 R2 RESUME', target, 'sets', good, 'wait_s', round(now-start, 3))
                return
        raise RuntimeError(f'F19 robot2 recovery timeout at {target}, sets={good}, last={reason}')

    def travel(self, target):
        if self.payload is not None:
            raise RuntimeError('F19 empty approach cannot carry a payload')
        end = time.monotonic()+120.
        tick = 0.
        stable = None
        interruptions = 0
        say('F19 R2 EMPTY DRIVE', target)
        while rclpy.ok() and time.monotonic() < end:
            rclpy.spin_once(self, timeout_sec=.04)
            now = time.monotonic()
            if now < tick:
                continue
            if now >= end:
                break
            self.ownership()
            try:
                p = self.sample()
            except SensorUnavailable as exc:
                stable = None
                interruptions += 1
                if interruptions > 3:
                    self.stop()
                    raise RuntimeError(f'F19 repeated sensor loss at {target}: {exc}') from exc
                self.recover(target, end, exc, interruptions)
                tick = 0.
                continue
            twist, arrived = deck.steer(p, target, False)
            self.send(wheel_command(self.matrix, twist, limit=1.5))
            tick = now+.07
            stable = (stable or now) if arrived else None
            if stable and now-stable >= .45:
                say('F19 R2 ARRIVED', np.round(p, 5))
                return
        raise RuntimeError(f'F19 robot2 travel timeout to {target}')


def drive(points, payload=None):
    if payload is not None:
        raise RuntimeError('F19 approach requires empty robot2')
    nav = Approach()
    try:
        nav.wait_ready()
        wait_until(nav, lambda: nav.joints and nav.count_publishers(platform.WHEELS) == 1
                   and not nav.count_publishers(platform.JOINTS), 'Waiting for robot2 feedback')
        for target in points:
            nav.travel(target)
    finally:
        try:
            for _ in range(3):
                if not rclpy.ok():
                    break
                nav.stop()
                time.sleep(.08)
        finally:
            nav.destroy_node()


@contextmanager
def empty_approach():
    """Scope the F18 call site to this single F19 CLI process and restore on failure."""
    original = platform.two
    if original is not two:
        raise RuntimeError('Unexpected F18 controller binding')
    try:
        # Keep the real camera observer. Never modify f11_ros.Deck or f11_ros.drive.
        platform.two = SimpleNamespace(drive=drive, observe=two.observe, Deck=two.Deck)
        say('F19 R2 SYNC active')
        yield
    finally:
        platform.two = original
