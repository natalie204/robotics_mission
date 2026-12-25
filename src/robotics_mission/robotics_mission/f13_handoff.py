"""Real F10 to F11 handoffs in a single Webots world and one ROS context."""
from contextlib import contextmanager
import json
import time
import uuid

import rclpy
from robotics_mission import f10_ros as one
from robotics_mission import f11_ros as two
from robotics_mission.f09_core import AISLE, LIFT, ROUTE, SIZE, Tasks, validate_stations
from robotics_mission.f09_ros import say
from robotics_mission.f10_core import route
from robotics_mission.f11_core import LANE, delivery_base, legs, pickup_base
from robotics_mission.f12_protocol import Ledger, R1, R2
from std_msgs.msg import String


def topic(robot):
    """One writer per direction."""
    return f'/{robot}/f12/handoff'


class Endpoint:
    """Only received ROS frames are returned to the next physical step."""

    def __init__(self, name, peer, run):
        """Create a namespaced publisher and subscriber."""
        self.name, self.peer = name, peer
        self.node = rclpy.create_node('f12_handoff', namespace='/'+name)
        self.book = Ledger(run)
        self.inbox = []
        self.pub = self.node.create_publisher(String, topic(name), 20)
        self.sub = self.node.create_subscription(String, topic(peer), self.receive, 20)

    def receive(self, message):
        """Queue bytes for validation outside the subscription callback."""
        self.inbox.append(message.data)

    def ready(self):
        """Require both ends to be discoverable without another coordinator."""
        return (self.node.count_publishers(topic(self.name)) == 1
                and self.node.count_publishers(topic(self.peer)) == 1
                and self.pub.get_subscription_count() >= 1)

    def send(self, receiver, phase, **fields):
        """Send a sequenced message and wait for actual subscriber delivery."""
        if not self.ready() or not receiver.ready():
            raise RuntimeError('F12 peer absent or duplicate handoff publishers')
        seq = len(self.book.history)+1
        data = json.dumps(dict(run=self.book.run, seq=seq, sender=self.name,
                               phase=phase, **fields), allow_nan=False)
        self.book.accept(data, self.name)
        deadline = time.monotonic()+8
        again = 0.
        while rclpy.ok() and time.monotonic() < deadline:
            if time.monotonic() >= again:
                self.pub.publish(String(data=data))
                again = time.monotonic()+.6
            rclpy.spin_once(receiver.node, timeout_sec=.08)
            while receiver.inbox:
                raw = receiver.inbox.pop(0)
                if raw != data:
                    # Only known duplicates and old sessions may be ignored.
                    other = json.loads(raw)
                    if isinstance(other, dict) and (other.get('run') != self.book.run or
                                                   other in receiver.book.history):
                        continue
                    raise ValueError('Unexpected packet on '+topic(self.name))
                frame = receiver.book.accept(raw, self.name)
                if frame is not None:
                    say('F12 RX', receiver.name, raw)
                    return frame
        raise RuntimeError(f'F12 delivery timeout {phase} #{seq}')


@contextmanager
def pair():
    """Always dispose both endpoints, including on controller failure."""
    run = uuid.uuid4().hex
    a = Endpoint(R1, R2, run)
    try:
        b = Endpoint(R2, R1, run)
        try:
            end = time.monotonic()+15
            while not (a.ready() and b.ready()):
                if not rclpy.ok() or time.monotonic() > end:
                    raise RuntimeError('F12 discovery timeout. Check handoff publishers')
                for side in (a, b):
                    rclpy.spin_once(side.node, timeout_sec=.05)
            say('F12 SESSION', run)
            yield a, b
        finally:
            b.node.destroy_node()
    finally:
        a.node.destroy_node()


def identity(job):
    """Send only the serializable task identity, never an arm or motor state."""
    return dict(index=job['index'], uid=int(job['uid']), cube=job['cube'], zone=job['zone'])


def stage(tasks, job):
    """Use the F10 pickup, loaded transport, verified placement and retreat."""
    uid = job['uid']
    path = route(job)
    one.drive(path[0], job['goal'])
    with one.stationary() as arm:
        label = one.sample(arm, job=job)
        payload = arm.pick(uid, SIZE, LIFT)
        snapshot = one.loaded(arm, payload)
        tasks.verify_lift(payload['uid'], label, payload['pickup_world'], snapshot.world)
    one.carry(payload, path)
    arm = one.new_arm(R1)
    try:
        world = one.place(arm, job, payload)
    finally:
        arm.destroy_node()
    one.drive((path[-1][0], AISLE))
    with one.stationary() as arm:
        base = arm.base_pose().tolist()
    return world, base


def claim(packet, previous):
    """Robot2 must independently see the offered ID and color before accepting."""
    job = identity(packet)
    view = (-.70, .56)
    if previous is None:
        two.drive([(0., 0.), (0., LANE), (view[0], LANE), view])
    else:
        two.drive(legs(previous, view))
    with two.arm2() as arm:
        uid, xyz = two.observe(arm, [job])[job['index']]
    if uid != job['uid']:
        raise RuntimeError('Camera ID differs from PLACED')
    job['goal'] = pickup_base(job['index'], xyz)
    return job, xyz.tolist()


def transfer(job):
    """Use F11 V2 grip checks and clear the output row before signaling."""
    two.drive(legs((-.70, .56), job['goal']))
    payload = two.pickup(job, False)
    dest = delivery_base(job['index'], payload['relative'])
    two.drive(legs(job['goal'], dest), payload)
    world = two.release(job, payload)
    two.drive([(dest[0], LANE)])
    with two.arm2() as arm:
        base = arm.base_pose().tolist()
    return world, base


def execute(mode):
    """Serialize robot motions through two ROS nodes with separate ledgers."""
    count = 1 if mode == 'first' else 4
    with pair() as (a, b):
        with one.stationary() as arm:
            colors = one.read_matrix(arm)['colors']
            tasks = Tasks(colors)
            one.preflight(arm)
        a.send(b, 'PLAN', colors=colors, count=count)
        with two.arm2() as arm:
            two.preflight(arm)
        ready = b.send(a, 'READY', jobs=b.book.jobs)
        if ready['jobs'] != tasks.plan['pairs'][:count]:
            raise RuntimeError('Plan mismatch')
        say('PASS F12 LINK', count)
        if mode == 'link':
            return
        one.drive(*ROUTE)
        tasks.bind(one.scan())
        validate_stations(tasks.jobs)
        for job in tasks.jobs:
            say('F12 ROUTE', identity(job), route(job))
        if mode == 'scan':
            say('PASS F12 SCAN 4/4')
            return
        previous = None
        outputs = []
        for job in tasks.jobs[:count]:
            if a.book.expected != 'PLACED' or len(tasks.done) != job['index']-1:
                raise RuntimeError('Robot1 has no permission to start the next pickup')
            world, base = stage(tasks, job)
            packet = a.send(b, 'PLACED', **identity(job), world=world, base=base)
            incoming, xyz = claim(packet, previous)
            b.send(a, 'CLAIMED', **identity(incoming), world=xyz)
            world, previous = transfer(incoming)
            receipt = b.send(a, 'TRANSFERRED', **identity(incoming), world=world, base=previous)
            ack = a.send(b, 'ACK', **identity(receipt))
            tasks.done.append(receipt['uid'])
            outputs.append(identity(ack))
            say('F12 HANDOFF VERIFIED', len(outputs), '/', count, identity(ack))
        two.drive(legs(previous, (.64, .56)))
        with two.arm2() as arm:
            seen = two.observe(arm, outputs, outbound=True)
        ids = [int(seen[j['index']][0]) for j in outputs]
        final = b.send(a, 'COMPLETE', ids=ids)
        if final['ids'] != tasks.done or a.book.expected != 'DONE' or b.book.expected != 'DONE':
            raise RuntimeError('Final ordered inventory mismatch')
        say('PASS F12 FIRST 1/1' if count == 1 else 'PASS F12 HANDOFF 4/4', tasks.done)
        return outputs
