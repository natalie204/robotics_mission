"""F08 camera reader. Only live mode publishes plans to downstream consumers."""
import json
import time

import cv2
from robotics_perception.f07_colors import decode_image
from robotics_perception.f08_matrix import Stable, draw, observe


def run(args, expected=None):
    """Read robot1 camera images, without motor or Supervisor access."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = rclpy.create_node('f08_matrix_reader', namespace='/robot1')
    live = args.mode == 'live'
    pub = node.create_publisher(String, 'color_sequence', 1) if live else None
    checker = Stable(args.allow_repeat_targets)
    start = last = time.monotonic()
    report = start-10
    result = debug = previous = None

    def receive(msg):
        """Reject unknown cells and report measured values for troubleshooting."""
        nonlocal last, result, debug, previous, report
        now = time.monotonic()
        if now-last > 1.5:
            checker.good = 0
        last = now
        pixels = decode_image(msg.data, msg.width, msg.height, msg.step, msg.encoding)
        cells = observe(pixels)
        colors = [c['color'] for c in cells]
        stamp = msg.header.stamp
        plan = checker.update(stamp.sec*1000000000+stamp.nanosec, colors)
        if args.debug:
            debug = draw(pixels, cells)
        if now-report >= 1 or (plan and previous != colors):
            report = now
            print('TILES 01..08', ' '.join(colors), f'stable={checker.good}/5',
                  checker.reason, flush=True)
            print('Coverage', [c['coverage'] for c in cells], flush=True)
        if plan is None:
            previous = None
            return
        if previous != colors:
            print('PICKUP', plan['pickup_order'], flush=True)
            print('TARGET', plan['target_order'], flush=True)
            for pair in plan['pairs']:
                print(f"{pair['index']}. {pair['cube']} -> {pair['zone']}", flush=True)
        previous = colors
        plan['stamp'] = [stamp.sec, stamp.nanosec]
        if live:
            pub.publish(String(data=json.dumps(plan, separators=(',', ':'))))
        else:
            result = plan

    try:
        node.create_subscription(Image, args.topic, receive, qos_profile_sensor_data)
        print('Listening on', args.topic, flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.2)
            if result is not None:
                if expected is not None:
                    if result['colors'] != list(expected):
                        raise RuntimeError(f"Expected {expected}, got {result['colors']}")
                    print(f'PASS F08 case {args.case}: 8/8 tiles, 5 stable frames', flush=True)
                else:
                    print('F08 READ OK: 5 stable frames', flush=True)
                return
            now = time.monotonic()
            if now-last > args.timeout:
                raise RuntimeError(f'No recent images on {args.topic}')
            if not live and now-start > args.timeout:
                raise RuntimeError('No stable matrix. Check the F08 world, pose and debug image.')
        if not live:
            raise RuntimeError('ROS stopped before reading the matrix')
    except KeyboardInterrupt:
        if not live:
            raise SystemExit(130)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if args.debug and debug is not None and not cv2.imwrite(str(args.debug), debug):
            raise RuntimeError(f'Cannot write {args.debug}')
