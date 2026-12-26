"""Bound interleaved ROS receipts while carrying both cubes in F19 integrated."""
from contextlib import contextmanager
import math

import numpy as np
from robotics_mission import f17_ros, f18_ros, f19_ros
from robotics_mission.f09_ros import say


class PairedCargo:
    """Let ROS finish a sensor set while stationary. Never accept a stale pose."""

    _waiting = None

    def monitor(self, now, pose):
        if self.payload is None:
            return super().monitor(now, pose)
        uid = self.payload['uid']
        self.watch.verify()
        if uid not in self.objects:
            raise RuntimeError(f'F19 CARGO MISSING {self.robot} uid={uid} in latest frame')
        jt, vt = self.joint_time, self.vision_time
        ja, va = now-jt, now-vt
        if not all(math.isfinite(a) and a >= 0. for a in (ja, va)):
            raise RuntimeError('F19 invalid cargo receipt time')
        bad = max(ja, va) > .55 or abs(ja-va) > .30
        if self._waiting is None and not bad:
            return super().monitor(now, pose)

        # Both leg() and recover() use True as a stationary veto. The outer
        # leg also zeroes the wheel ramp and resets the arrival dwell timer.
        if self._waiting is None:
            self.stop()
            self._waiting = now
            self._last_pair = (now, now, now)
            self._pairs = 0
            say('F19 CARGO HOLD', self.robot, 'uid', uid, 'present', True,
                'joint_ms', round(1000*ja, 2), 'vision_ms', round(1000*va, 2),
                'skew_ms', round(1000*abs(ja-va), 2))
        if now-self._waiting >= 3.:
            raise RuntimeError(f'F19 CARGO timeout {self.robot} uid={uid} '
                               f'joint_ms={ja*1000:.2f} vision_ms={va*1000:.2f}')
        q = np.array([self.joints[k] for k in self.payload['model'].arms])
        if not np.isfinite(q).all() or np.max(abs(q-self.payload['q'])) > .035:
            raise RuntimeError('F19 loaded arm posture changed during hold')
        if bad:
            self._pairs = 0
            return True

        # The original F11 checks still validate the same physical grip and
        # jaw anchors. No stationary observation can prove transit distance.
        if super().monitor(now, None):
            self._pairs = 0
            return True
        stamps = (jt, vt, self.watch.last)
        if not all(new > old for new, old in zip(stamps, self._last_pair)):
            return True
        self._last_pair = stamps
        self._pairs += 1
        if pose is None:
            # F17/18/19 recover() already requires three complete, distinct
            # GPS, IMU, motor, tray and vision sets and rechecks the route.
            self._waiting = None
            say('F19 CARGO PAIRED', self.robot, 'uid', uid, 'awaiting localization')
            return False
        if self._pairs >= 3 and now-self._waiting >= .15:
            self._waiting = None
            say('F19 CARGO RECHECK OK 3/3', self.robot, 'uid', uid)
        # Re-evaluate the live pose and all guards on the next control tick.
        return True


@contextmanager
def paired_cargo():
    """Limit the adapters to one integrated CLI invocation, even after errors."""
    originals = [(module, module.Dual) for module in (f17_ros, f18_ros, f19_ros)]
    try:
        for module, base in originals:
            module.Dual = type('Paired'+base.__name__, (PairedCargo, base), {})
        say('F19 PAIRED CARGO active')
        yield
    finally:
        for module, base in originals:
            module.Dual = base
