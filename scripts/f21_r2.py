"""Stationary recovery for delayed robot2 deck telemetry in F21 only."""
from contextlib import contextmanager
import math
import time

import numpy as np
from robotics_mission import f18_ros as deck
from robotics_mission.f09_ros import say


def summary(nav, now):
    def age(stamp):
        return round(1000*(now-stamp), 1)
    return (f'tray_ms={age(nav.watch.last)} publishers={nav.count_publishers(deck.TRAY)} '
            f'expected={nav.watch.expected} GPS_ms={age(nav.gps_time)} '
            f'IMU_ms={age(nav.imu_time)} joint_ms={age(nav.joint_time)} '
            f'vision_ms={age(nav.vision_time)} held={nav.payload["uid"] if nav.payload else None}')


class DeckFeedback:
    """Veto motion on stale feedback before calling the strict F18 monitor."""
    _tray_gate = None
    _notice = -math.inf

    def recover(self, goal, deadline):
        try:
            return super().recover(goal, deadline)
        except RuntimeError:
            say('F21 R2 RECOVERY BLOCKED', summary(self, time.monotonic()))
            raise

    def monitor(self, now, pose):
        if self.payload is None:
            return super().monitor(now, pose)
        try:
            return self._deck_feedback(now, pose)
        except (RuntimeError, ValueError, KeyError) as err:
            self.stop()
            say('F21 R2 BLOCKED', summary(self, time.monotonic()), str(err))
            raise

    def _deck_feedback(self, now, pose):
        w = self.watch
        if self.count_publishers(deck.TRAY) != 1:
            raise RuntimeError('F21 R2 missing or competing tray publisher')
        if w.expected is None or w.record is None:
            raise RuntimeError('F21 R2 missing tray reference')
        deck.pair.check(w.record, w.expected)
        if not math.isfinite(w.last) or w.last > now:
            raise RuntimeError('F21 R2 invalid tray time')
        if self.payload['uid'] not in self.objects:
            raise RuntimeError('F21 R2 missing held cube')
        q = np.array([self.joints[k] for k in self.payload['model'].arms])
        if not np.isfinite(q).all() or np.max(abs(q-self.payload['q'])) > .035:
            raise RuntimeError('F21 R2 loaded posture changed')
        late = now-w.last > .50
        if late:
            if self._tray_gate is None:
                self.stop()
                self._tray_gate = deck.pair.Recovery(now, True)
                self._notice = now
                say('F21 R2 TRAY HOLD', summary(self, now))
            # The prior callback is not motion evidence. Continue checking
            # contact on usable motor/vision pairs while waiting for the tray.
            jt, vt = self.joint_time, self.vision_time
            if (0 <= now-jt <= .55 and 0 <= now-vt <= .55 and abs(jt-vt) <= .30):
                deck.grip.carry_check(self, now)
        if self._tray_gate is None:
            return super().monitor(now, pose)
        gate = self._tray_gate
        if now-gate.started >= 4.:
            raise RuntimeError('F21 R2 tray recovery timeout')
        stamps = [self.gps_time, self.imu_time, self.joint_time, w.last, self.vision_time]
        if now-self._notice >= .5:
            say('F21 R2 TRAY WAIT', summary(self, now), 'fresh', gate.good)
            self._notice = now
        # The existing F18 localization recovery already stops the wheels
        # and requires three new receipts per stream on its own deadline.
        # Passing None prevents any stationary check counting as transit.
        valid = not late and not super().monitor(now, None)
        if pose is None:
            if valid:
                self._tray_gate = None
                say('F21 R2 TRAY FRESH awaiting localization', summary(self, now))
            return not valid
        issue, _ = deck.pair.localization(now, self.gps_time, self.imu_time)
        if gate.observe(now, stamps, valid and not issue):
            self._tray_gate = None
            say('F21 R2 TRAY RECOVERED 3/3', summary(self, now))
        # F18 leg() resets its wheel ramp and dwell timer on every True.
        # Re-read pose and route on the next tick before issuing motion.
        return True


@contextmanager
def robot2_feedback():
    """Add the guard after F19 paired_cargo and restore it even on failure."""
    original = deck.Dual
    try:
        deck.Dual = type('F21Deck', (DeckFeedback, original), {})
        say('F21 R2 TRAY GUARD ACTIVE')
        yield
    finally:
        deck.Dual = original
