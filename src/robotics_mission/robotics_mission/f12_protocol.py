"""Ordered handoff protocol. Each ROS endpoint has its own independent ledger."""
import json
import math

from robotics_mission.f10_core import slot
from robotics_mission.f11_core import output, valid_site
from robotics_perception.f08_matrix import sequence


R1, R2 = 'robot1', 'robot2'
OWNER = {'PLAN': R1, 'READY': R2, 'PLACED': R1, 'CLAIMED': R2,
         'TRANSFERRED': R2, 'ACK': R1, 'COMPLETE': R2}


def point(value):
    """Reject invalid or nonfinite position evidence."""
    if (not isinstance(value, list) or len(value) != 3 or
            not all(type(v) in (float, int) and math.isfinite(v) for v in value)):
        raise ValueError('Missing or invalid world coordinates')
    return value


class Ledger:
    """No movement is granted by a duplicate, wrong-run or out-of-order frame."""

    def __init__(self, run):
        """Begin a fresh exchange without inheriting cube IDs."""
        self.run = run
        self.expected = 'PLAN'
        self.history = []
        self.jobs = []
        self.current = None
        self.done = []

    def accept(self, data, sender):
        """Validate atomically before committing an incoming transition."""
        frame = json.loads(data)
        if not isinstance(frame, dict):
            raise ValueError('Expected JSON object')
        if frame.get('run') != self.run:
            return None
        n = frame.get('seq')
        phase = frame.get('phase')
        if (type(n) is not int or n < 1 or phase not in OWNER or OWNER[phase] != sender or
                frame.get('sender') != sender):
            raise ValueError('Invalid sender, phase or sequence')
        if n <= len(self.history) and self.history[n-1] == frame:
            return None
        if n != len(self.history)+1 or phase != self.expected:
            raise ValueError(f'Expected {self.expected} #{len(self.history)+1}, got {phase} #{n}')
        if phase == 'PLAN':
            count = frame.get('count')
            if type(count) is not int or count not in (1, 4):
                raise ValueError('Invalid handoff count')
            colors = frame.get('colors')
            if not isinstance(colors, list) or not all(isinstance(c, str) for c in colors):
                raise ValueError('Invalid matrix')
            self.jobs = sequence(colors)['pairs'][:count]
            self.expected = 'READY'
        elif phase == 'READY':
            if frame.get('jobs') != self.jobs:
                raise ValueError('Robot2 did not confirm the same plan')
            self.expected = 'PLACED'
        elif phase == 'COMPLETE':
            if frame.get('ids') != self.done or len(self.done) != len(self.jobs):
                raise ValueError('Incomplete final inventory')
            self.expected = 'DONE'
        else:
            job = self.jobs[len(self.done)]
            i, uid = frame.get('index'), frame.get('uid')
            if (type(i) is not int or type(uid) is not int or uid < 0 or uid in self.done
                    or any(frame.get(k) != v for k, v in job.items())):
                raise ValueError('Wrong index, color, destination, or duplicate ID')
            if phase != 'PLACED' and uid != self.current:
                raise ValueError('Physical cube ID changed during handoff')
            if phase in ('PLACED', 'CLAIMED', 'TRANSFERRED'):
                expected = output(i) if phase == 'TRANSFERRED' else slot(i)
                if not valid_site(point(frame.get('world')), expected):
                    raise ValueError(f'{phase} at wrong deck site')
            if phase == 'PLACED':
                base = point(frame.get('base'))
                if abs(base[0]-slot(i)[0]) > .025 or abs(base[1]-2.39) > .025:
                    raise ValueError('Robot1 did not clear the deck')
                self.current = uid
                self.expected = 'CLAIMED'
            elif phase == 'CLAIMED':
                self.expected = 'TRANSFERRED'
            elif phase == 'TRANSFERRED':
                x, y, _ = point(frame.get('base'))
                if not .30 <= x <= .84 or abs(y-.43) > .025:
                    raise ValueError('Robot2 did not clear the row')
                self.expected = 'ACK'
            elif phase == 'ACK':
                self.done.append(uid)
                self.current = None
                self.expected = 'COMPLETE' if len(self.done) == len(self.jobs) else 'PLACED'
        self.history.append(frame)
        return frame
