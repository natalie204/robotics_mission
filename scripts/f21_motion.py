"""Single-world pipeline with a fresh ROS handoff for each physical pair."""
import time

import f20_core as floor
import f20_motion as motion
import f21_core as core
import numpy as np
from robotics_control.f06_alignment import settled
from robotics_mission import f09_ros as row
from robotics_mission import f11_stability as grip
from robotics_mission import f17_ros as one
from robotics_mission import f18_ros as relay
from robotics_mission import f19_ros as pickup
from robotics_mission.f09_core import AISLE, ROUTE
from robotics_mission.f09_ros import say
from robotics_mission.f10_core import slot


def stage(trip):
    """Stage two original inventory IDs. F17 reobserves each just before pickup."""
    between, dual, redock = trip.routes
    a, b = trip.jobs
    row.drive((a['goal'][0], AISLE), a['goal'])
    with one.station(focus=a['uid']) as arm:
        expected = one.pickup(arm, a)
    one.go(expected, between)
    with one.station(expected, focus=b['uid']) as arm:
        load = one.pickup(arm, b, expected)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
    one.go(expected, dual, load)
    with one.station(expected, stowed=False, focus=b['uid']) as arm:
        one.at(arm, dual[-1])
        arm.pocket(a['uid'])
        one.place(arm, b, load)
        arm.pocket(a['uid'])
        arm.watch.verify()
    one.go(expected, redock)
    with one.station(expected, focus=a['uid']) as arm:
        one.at(arm, redock[-1])
        load = one.extract(arm, a['uid'])
        one.place(arm, a, load)
        arm.pocket(None)
        for job in (a, b):
            relay.check_site(settled(arm, job['uid']), slot(job['index']))
    row.drive((redock[-1][0], AISLE))
    say('F18 ROBOT1 CLEAR', a['uid'], b['uid'])
    return [a['uid'], b['uid']]


def transfer(trip, bus, ids):
    """Route the empty second robot from the actual previous parking lane."""
    packet = bus.send(1, 'PAIR_READY', colors=trip.colors, ids=ids)
    jobs = relay.core.orders(packet['colors'], packet['ids'])
    core.check_batch(trip, jobs)
    if trip.number == 1:
        initial = [(0., 0.), (0., relay.deck.LANE)]
    else:
        with relay.station() as arm:
            pickup.right.parked(arm.frame()[0][0])
            arm.pocket(None)
        initial = [(0., relay.deck.LANE)]
    relay.two.drive(initial+[(-.70, relay.deck.LANE), (-.70, .56)])
    with relay.station() as arm:
        seen = relay.two.observe(arm, jobs)
    observed = [seen[1][0], seen[2][0]]
    if ids and observed != ids:
        raise RuntimeError('Robot2 IDs differ from robot1')
    a, b = jobs = relay.core.orders(packet['colors'], observed)
    for job in jobs:
        i = job['index']
        job.update(xyz=seen[i][1], goal=relay.core.station(i, seen[i][1]))
        say('F18 INPUT', i, job['uid'], job['cube'], 'zone', job['zone'], job['goal'])
    bus.send(2, 'PAIR_IDENTIFIED', ids=observed)
    relay.two.drive(relay.core.route((-.70, .56), a['goal']))
    with relay.station(focus=a['uid']) as arm:
        expected = relay.take(arm, a, b)
    say('F18 FIRST IN TRAY', expected)
    relay.go(expected, None, docks=(a['goal'], b['goal']))
    with relay.station(expected, focus=b['uid']) as arm:
        load = relay.take(arm, b, a, expected)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
    say('F18 PAIR VERIFIED', observed)
    relay.go(expected, relay.core.departure(b['goal'], relay.core.destination(2)), load)
    with relay.station(expected, stowed=False, focus=b['uid']) as arm:
        relay.at(arm, relay.core.destination(2))
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        relay.put_second(arm, b, load, expected)
    relay.go(expected, relay.core.route(relay.core.destination(2), relay.core.destination(1)))
    with relay.station(expected, focus=a['uid']) as arm:
        relay.at(arm, relay.core.destination(1))
        relay.put_first(arm, a, b)
        relay.two.observe(arm, jobs, outbound=True)
        for job in jobs:
            s = settled(arm, job['uid'])
            relay.check_site(s, relay.deck.output(job['index']))
            say('F18 OUTPUT VERIFIED', job['index'], job['uid'], job['cube'],
                job['zone'], s.world.round(5))
    relay.two.drive([(relay.core.destination(1)[0], relay.deck.LANE)])
    bus.send(2, 'PAIR_TRANSFERRED', ids=observed)
    bus.send(1, 'ACK', ids=observed)
    core.require(bus.done, 'no ROS confirmation')
    core.check_batch(trip, bus.plan)
    say('F21 ACK', trip.number, ids)
    return bus.plan


def receive(trip):
    ids = stage(trip)
    bus = pickup.Exchange()
    try:
        a, b = transfer(trip, bus, ids)
    finally:
        bus.close()
    with pickup.platform.station() as arm:
        pickup.right.parked(arm.frame()[0][0])
        arm.pocket(None)
    with one.station() as arm:
        arm.pocket(None)
        core.require(np.linalg.norm(arm.base_pose()[:2]-[pickup.slot(1)[0], AISLE]) < .035,
                     'wrong F19 approach start')
        arm.grip('open')
        arm.refresh()
        motion.empty_check(arm.angles(), arm.finger_gap())
        model = arm.model
    x = float(pickup.deck.output(1)[0])
    pickup.travel.empty_drive(model, 'F21 EMPTY CROSS', (x, AISLE), (x, pickup.DOCK))
    pickup.identify(a, None)
    proof, start = pickup.take(a)
    pickup.go(proof, pickup.right.route(start, False))
    pickup.identify(b, proof)
    load, start = pickup.take(b, proof)
    core.require(proof[0] == a['uid'] and load['uid'] == b['uid'], 'retention mismatch')
    pickup.go(proof, pickup.right.route(start, True), load)
    say('F20 PAIR RECEIVED', a['uid'], b['uid'])
    return (a, b), proof, load


def drive_pair(start, goal, placed, proof, load):
    core.require(proof and load and proof[0] != load['uid'], 'dual proof required')
    nav = motion.Floor(proof, load)
    try:
        nav.ride = motion.pair.Ride(proof, load['uid'])
        nav.wait_ready()
        core.require(nav.calibration['wheel_order'] == nav.inventory['wheel_order'],
                     'wheel calibration mismatch')

        def ready():
            if (not nav.joints or not nav.watch.record or
                    nav.count_publishers(one.WHEELS) != 1 or nav.count_publishers(one.JOINTS)
                    or (load and load['uid'] not in nav.objects)):
                return False
            now = time.monotonic()
            return (not motion.pair.localization(now, nav.gps_time, nav.imu_time)[0]
                    and now-nav.joint_time < .4 and now-nav.watch.last < .4)

        motion.wait_until(nav, ready, 'F20 missing feedback or competing commands')
        p = nav.pose()
        core.require(np.linalg.norm(np.asarray(p[:2])-start) <= .015, 'unexpected departure')
        points, limits = floor.path(p, goal, placed, load is not None)
        for point in points:
            nav.leg20(point, limits)
        core.require(nav.ride.frames >= 10 and np.linalg.norm(nav.pose()[:2]-goal) < .012,
                     'dual staging movement not verified')
        say('F21 SOUTH DUAL VERIFIED', proof[0], load['uid'], nav.ride.frames)
    finally:
        try:
            for _ in range(3):
                if not motion.rclpy.ok():
                    break
                nav.stop()
                time.sleep(.08)
        finally:
            nav.destroy_node()


def repick(arm, job, ledger):
    """Reacquire cube 2 from its measured floor pose, not from saved motor angles."""
    uid = job['uid']
    arm.pocket(None)
    label, s = motion.inspect(arm, job, ledger.buffer)
    ledger.validate_stage(uid, s.world, s.world_rotation)
    core.require(label == job['cube'] and np.linalg.norm(s.world-ledger.buffer) < .012,
                 'second cube moved before pickup')
    axis = motion.kin.jaw_axis(s.rotation)
    offset = motion.tray.grasp_offset(arm.model, s.q, motion.kin.SIZE, s.rotation, margin=.008)
    route = motion.kin.plan(arm.model, s.q, s.center, motion.kin.CENTER, axis, True, offset, s.rotation)
    guard = motion.kin.Guard(arm.model, s.center[2]-.03)
    low = guard.stroke(s.q, route.approach+route.descent, s.center, s.rotation, None)
    guard.stroke(low, route.lift, None, s.rotation, np.r_[0., 0., offset], np.full(2, .0155))
    last, ref = motion.tray.acquire(arm, uid, s, route, guard, axis, offset, True)
    payload = one.payload(arm, uid, last, ref)
    ledger.reacquire(uid, s.world, last.world)
    say('F20 SECOND LIFT VERIFIED', uid, 'rise_mm', round((last.world[2]-s.world[2])*1000, 2))
    return payload


def deliver(trip, zones, prior):
    jobs, proof, load = receive(trip)
    core.check_batch(trip, jobs)
    point = core.staging(zones, prior)
    ledger = core.Record(jobs, zones, point)
    a, b = ledger.jobs
    za, zb = [zones[j['zone']] for j in ledger.jobs]
    ga, gb = floor.dock(za.center), floor.dock(zb.center)
    end = floor.dock(point)
    if not np.allclose(end, floor.right.END):
        drive_pair(floor.right.END, end, prior, proof, load)
    with one.station(proof, stowed=False, focus=b['uid']) as arm:
        one.at(arm, end)
        arm.pocket(a['uid'])
        grip.stationary_check(arm, load)
        arm.watch.verify()
        label, s = motion.lower(arm, b, load, point, proof)
        floor.require(label == b['cube'], 'temporary color mismatch')
        ledger.stage(b['uid'], s.world, s.world_rotation)
        say('F20 BUFFER VERIFIED', b['uid'], ledger.buffer.round(4), 'tray', a['uid'])
    motion.drive(end, ga, prior+[ledger.buffer], proof=proof)
    with one.station(proof, focus=a['uid']) as arm:
        one.at(arm, ga)
        load = one.extract(arm, a['uid'])
        label, s = motion.lower(arm, a, load, za.center)
        ledger.place(a['uid'], label, s.world, s.world_rotation)
        say('F20 ZONE VERIFIED', 1, a['uid'], label, '->', za.color, s.world.round(5))
    home = floor.dock(ledger.buffer)
    motion.drive(ga, home, prior+[ledger.buffer, *ledger.placed])
    with one.station(focus=b['uid']) as arm:
        one.at(arm, home)
        load = repick(arm, b, ledger)
    motion.drive(home, gb, prior+ledger.placed, load=load)
    with one.station(stowed=False, focus=b['uid']) as arm:
        one.at(arm, gb)
        label, s = motion.lower(arm, b, load, zb.center)
        ledger.place(b['uid'], label, s.world, s.world_rotation)
        say('F20 ZONE VERIFIED', 2, b['uid'], label, '->', zb.color, s.world.round(5))
        label, s = motion.inspect(arm, b, zb.center)
        ledger.audit(2, b['uid'], label, s.world, s.world_rotation)
        say('F20 AUDIT VERIFIED', 2, b['uid'])
    motion.drive(gb, ga, prior+ledger.placed)
    with one.station(focus=a['uid']) as arm:
        one.at(arm, ga)
        arm.pocket(None)
        label, s = motion.inspect(arm, a, za.center)
        ledger.audit(1, a['uid'], label, s.world, s.world_rotation)
        say('F20 AUDIT VERIFIED', 1, a['uid'])
    say('F20 BOTH DELIVERED', a['uid'], b['uid'], 'in order')
    return ledger, ga


def return_empty(start, placed):
    motion.drive(start, pickup.right.END, placed)
    with one.station() as arm:
        arm.pocket(None)
        motion.empty_check(arm.angles(), arm.finger_gap())
        model = arm.model
    goal = (float(slot(1)[0]), AISLE)
    pickup.travel.empty_drive(model, 'F21 RETURN NORTH', goal)
    with one.station() as arm:
        one.at(arm, goal)
        arm.pocket(None)
    say('F21 EMPTY RETURN VERIFIED', goal)


def execute(mode, colors, zones):
    start_time = time.monotonic()
    with one.station() as arm:
        live = list(row.read_matrix(arm)['colors'])
    core.require(live == list(colors), 'live matrix and selected test world disagree')
    core.plan(zones, live)
    with relay.station() as arm:
        relay.preflight(arm)
    row.drive(*ROUTE)
    jobs, trips = core.bind(live, row.scan())
    say('F21 ORDER', [(j['uid'], j['cube'], j['zone']) for j in jobs])
    results, placed, ledgers = [], [], []
    for trip in trips:
        say('F21 BATCH START', trip.number, [j['uid'] for j in trip.jobs])
        ledger, here = deliver(trip, zones, placed)
        ledgers.append(ledger)
        results.extend(ledger.jobs)
        placed.extend(ledger.placed)
        say('F21 BATCH VERIFIED', trip.number, [j['uid'] for j in ledger.jobs])
        if trip.number == 1:
            return_empty(here, placed)
            if mode == 'return':
                return
    ids = core.verify_order(jobs, results)
    # The second pair was just audited. Reinspect the original two with all
    # four physical placements protected by the path planner.
    for i, job in enumerate(ledgers[0].jobs, 1):
        target = zones[job['zone']].center
        goal = floor.dock(target)
        motion.drive(here, goal, placed)
        with one.station(focus=job['uid']) as arm:
            one.at(arm, goal)
            arm.pocket(None)
            label, sample = motion.inspect(arm, job, target)
            ledgers[0].audit(i, job['uid'], label, sample.world, sample.world_rotation)
        here = goal
        say('F21 RECHECK VERIFIED', i, job['uid'])
    say('F21 ALL FOUR VERIFIED', ids, 'wall_s', round(time.monotonic()-start_time, 1))
