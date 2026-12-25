"""F12 protocol and same-cube custody checks without a running simulator."""
import json
import unittest

from robotics_mission.f10_core import slot
from robotics_mission.f11_core import output
from robotics_mission.f12_protocol import Ledger, OWNER, R1, R2


COLORS = 'yellow green red blue blue green yellow red'.split()


class TestProtocol(unittest.TestCase):
    """Check that the handshake fails closed and never advances twice."""

    def setUp(self):
        """Create a fresh run and a verified plan."""
        self.book = Ledger('current')
        self.step('PLAN', colors=COLORS, count=4)
        self.step('READY', jobs=self.book.jobs)

    def step(self, phase, **fields):
        """Issue the next valid sequence number from the designated sender."""
        sender = OWNER[phase]
        frame = dict(run='current', sender=sender, seq=len(self.book.history)+1,
                     phase=phase, **fields)
        return self.book.accept(json.dumps(frame), sender)

    def event(self, phase, **overrides):
        """Build a message for the next physical cube."""
        i = len(self.book.done)+1
        data = dict(self.book.jobs[i-1], uid=i+40)
        if phase in ('PLACED', 'CLAIMED'):
            data['world'] = slot(i).tolist()
        if phase == 'PLACED':
            data['base'] = [float(slot(i)[0]), 2.39, -1.57]
        if phase == 'TRANSFERRED':
            data.update(world=output(i).tolist(), base=[.59, .43, 1.57])
        data.update(overrides)
        return self.step(phase, **data)

    def handoff(self):
        """Complete one verified exchange."""
        for phase in ('PLACED', 'CLAIMED', 'TRANSFERRED', 'ACK'):
            self.event(phase)

    def test_four(self):
        """Only finalize with the observed, ordered outgoing inventory."""
        for _ in range(4):
            self.handoff()
        with self.assertRaises(ValueError):
            self.step('COMPLETE', ids=[42, 41, 43, 44])
        self.step('COMPLETE', ids=[41, 42, 43, 44])
        self.assertEqual(self.book.expected, 'DONE')

    def test_old_or_duplicate(self):
        """Drop stale runs and retransmissions."""
        old = self.event('PLACED')
        self.assertIsNone(self.book.accept(json.dumps(old), R1))
        self.assertIsNone(self.book.accept(json.dumps(dict(old, run='expired')), R1))
        self.assertEqual(self.book.expected, 'CLAIMED')
        with self.assertRaises(ValueError):
            self.book.accept(json.dumps(dict(old, uid=222)), R1)

    def test_bad_offer(self):
        """Refuse a mismatched order or position without changing the state."""
        for bad in (dict(index=2), dict(zone='red'), dict(cube='red'),
                    dict(world=output(1).tolist()), dict(world=[0., 0., float('nan')]),
                    dict(base=[-.95, 1.757, -1.57])):
            with self.assertRaises(ValueError):
                self.event('PLACED', **bad)
        self.assertEqual(self.book.expected, 'PLACED')

    def test_receipt(self):
        """A different ID cannot be accepted after release."""
        self.event('PLACED')
        with self.assertRaises(ValueError):
            self.event('CLAIMED', uid=99)
        self.event('CLAIMED')
        with self.assertRaises(ValueError):
            self.event('TRANSFERRED', uid=99)
        with self.assertRaises(ValueError):
            self.event('TRANSFERRED', base=[.59, .73, 1.57])
        self.assertEqual(self.book.done, [])

    def test_no_early_advance(self):
        """Enforce pickup confirmation, clearance, and receipt acknowledgment."""
        self.event('PLACED')
        with self.assertRaises(ValueError):
            self.event('TRANSFERRED')
        self.event('CLAIMED')
        self.event('TRANSFERRED')
        with self.assertRaises(ValueError):
            self.event('PLACED')
        self.event('ACK')
        with self.assertRaises(ValueError):
            self.event('PLACED', uid=41)

    def test_wrong_author(self):
        """A sender may not acknowledge its own offer."""
        with self.assertRaises(ValueError):
            self.book.accept(json.dumps(dict(run='current', seq=3, phase='PLACED',
                                             sender=R2)), R2)

    def test_plan_mismatch(self):
        """Prevent different destination plans from authorizing motion."""
        self.book = Ledger('current')
        self.step('PLAN', colors=COLORS, count=1)
        with self.assertRaises(ValueError):
            self.step('READY', jobs=[])
        self.assertEqual(self.book.expected, 'READY')


if __name__ == '__main__':
    unittest.main()
