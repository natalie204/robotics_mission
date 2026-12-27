"""F21 only. Bound repeated localization losses by verified forward progress."""
from contextlib import contextmanager
import math
import time

import numpy as np
from robotics_mission import f17_ros as row
from robotics_mission.f09_ros import say


class Progress:
    """Only credit a new best distance. Reversing cannot earn retries."""
    def __init__(self, goal):
        self.goal = goal
        self.mark = None
        self.blocked = 0
        self.total = 0

    def observe(self, pose):
        remaining = math.dist(pose[:2], self.goal)
        if not math.isfinite(remaining):
            raise RuntimeError('F21 R1 invalid progress')
        if self.mark is None:
            self.mark = remaining
        elif self.blocked == 0:
            self.mark = min(self.mark, remaining)
        elif self.mark-remaining >= .050:
            say('F21 R1 PROGRESS', 'net_mm', round(1000*(self.mark-remaining), 1),
                'remaining_m', round(remaining, 4), 'reset', self.blocked)
            self.mark = remaining
            self.blocked = 0

    def interrupted(self, issue, diag):
        self.blocked += 1
        self.total += 1
        say('F21 R1 HOLD', issue, diag, 'goal', self.goal,
            'without_progress', self.blocked, 'total', self.total)
        if self.blocked > 3:
            raise RuntimeError('F21 R1 four interruptions without 50 mm progress '+diag)


class FloorFeedback:
    """Reuse the original F17 recovery, F19 grip guard and F10 safe steering."""
    def _tray_ready(self, now):
        count = self.count_publishers(row.TRAY)
        w = self.watch
        if count != 1 or w.expected is None or w.record is None:
            raise RuntimeError(f'F21 R1 tray unavailable publishers={count} expected={w.expected}')
        row.pair.check(w.record, w.expected)
        age = now-w.last
        if not math.isfinite(age) or age < 0:
            raise RuntimeError('F21 R1 invalid tray time')
        return age <= .50

    def monitor(self, now, pose):
        # F17.recover calls this once per callback with pose=None. A late
        # tray cannot count as a fresh set, and no movement is permitted.
        if pose is None and not self._tray_ready(now):
            if self.payload is not None:
                if self.payload['uid'] not in self.objects:
                    raise RuntimeError('F21 R1 missing held cube')
                jt, vt = self.joint_time, self.vision_time
                if 0 <= now-jt <= .55 and 0 <= now-vt <= .55 and abs(jt-vt) <= .30:
                    row.grip.carry_check(self, now)
            return True
        return super().monitor(now, pose)

    def leg(self, goal):
        try:
            return self._leg_with_progress(goal)
        finally:
            self.stop()

    def _leg_with_progress(self, goal):
        progress = Progress(goal)
        stable = None
        start = time.monotonic()
        last = start-.07
        wheels = np.zeros(4)
        say('F17 DRIVE', 'dual' if self.ride else 'tray', goal)
        while row.rclpy.ok() and time.monotonic()-start < 165:
            row.rclpy.spin_once(self, timeout_sec=.03)
            self.ownership()
            now = time.monotonic()
            if now >= start+165:
                break
            issue, diag = row.pair.localization(now, self.gps_time, self.imu_time)
            if not self._tray_ready(now):
                issue = 'tray '+issue
            if self.payload is None and now-self.joint_time > .50:
                issue = 'arm '+issue
            if not issue:
                if now-last < .06:
                    continue
                try:
                    pose = self.pose()
                except row.SensorUnavailable:
                    issue = 'GPS/IMU expired'
            if issue:
                self.stop()
                stable = None
                wheels[:] = 0.
                diag += (f' tray_ms={(now-self.watch.last)*1000:.1f}'
                         f' joint_ms={(now-self.joint_time)*1000:.1f}')
                progress.interrupted(issue, diag)
                # F17 already requires 3 complete fresh sets, revalidates
                # the route and limits each stationary recovery to 4 s.
                self.recover(goal, start+165)
                last = time.monotonic()
                continue
            dt, last = now-last, now
            if self.monitor(now, pose):
                self.stop()
                wheels[:] = 0.
                stable = None
                continue
            twist, arrived = row.dock.steer(pose, goal)
            progress.observe(pose)
            wheels = row.grip.ramp(wheels, row.wheel_command(self.matrix, twist, limit=1.45), dt)
            self.send(wheels)
            stable = (stable or now) if arrived and max(abs(wheels)) < .001 else None
            if stable and now-stable >= .5:
                say('F17 ARRIVED', np.round(pose, 5))
                return pose[:2]
        raise RuntimeError(f'F21 R1 travel timeout to {goal}')


@contextmanager
def robot1_feedback():
    """Apply only to the F17 pickup legs of the two-batch F21 run."""
    original = row.Dual
    try:
        row.Dual = type('F21Pickup', (FloorFeedback, original), {})
        say('F21 R1 PROGRESS GUARD ACTIVE')
        yield
    finally:
        row.Dual = original
