"""F07 CLI for image files, real robot1 camera and isolated Webots color test."""
import argparse
import json
from pathlib import Path
import time

import cv2
import numpy as np
from robotics_perception.f07_colors import (
    LabCheck, annotate, decode_image, lab_votes, masks_for, regions, summary,
)


def save_debug(filename, image):
    """Write the explicitly requested diagnostic image."""
    if filename and not cv2.imwrite(str(filename), image):
        raise ValueError(f'Cannot write {filename}')


def run_camera(args):
    """Listen only to the F03/F05 camera, no robot motion publishers."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image
    from std_msgs.msg import String

    rclpy.init(args=[])
    node = rclpy.create_node('f07_color_classifier', namespace='/robot1')
    pub = node.create_publisher(String, 'perception/colors', 5)
    debug_pub = node.create_publisher(Image, 'perception/colors_debug', 2)
    check = LabCheck()
    start = time.monotonic()
    report_time = -1e10
    last_frame = start
    latest = None
    passed = False

    def receive(msg):
        """Publish per-frame color components; accept the lab using live pixels only."""
        nonlocal last_frame, report_time, passed, latest
        bgr = decode_image(msg.data, msg.width, msg.height, msg.step, msg.encoding)
        masks = masks_for(bgr, args.min_s, args.min_v)
        records = regions(masks, args.min_area)
        stamp = (msg.header.stamp.sec, msg.header.stamp.nanosec)
        last_frame = time.monotonic()
        result = dict(frame_id=msg.header.frame_id, stamp=stamp, width=msg.width,
                      height=msg.height, regions=records)
        samples = []
        if args.mode == 'test':
            samples = lab_votes(masks)
            passed = check.update(stamp, samples)
            result['lab_samples'] = samples
        pub.publish(String(data=json.dumps(result, separators=(',', ':'))))
        if args.debug or debug_pub.get_subscription_count():
            latest = annotate(bgr, records, samples)
            if debug_pub.get_subscription_count():
                debug = Image()
                debug.header = msg.header
                debug.height, debug.width = latest.shape[:2]
                debug.encoding = 'bgr8'
                debug.step = debug.width*3
                debug.data = latest.tobytes()
                debug_pub.publish(debug)
        if last_frame-report_time >= 1 or passed:
            print('F07 camera', msg.encoding, summary(records), flush=True)
            if samples:
                print('LAB', [r['color'] for r in samples],
                      'coverage', [r['fraction'] for r in samples],
                      f'stable={check.good}/{check.required}', flush=True)
            report_time = last_frame

    try:
        node.create_subscription(Image, args.topic, receive, qos_profile_sensor_data)
        print('Listening on', args.topic, flush=True)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.2)
            if passed:
                print('PASS F07: four colors in five consecutive camera frames', flush=True)
                return
            now = time.monotonic()
            if now-last_frame > args.timeout:
                raise RuntimeError(f'No recent camera image on {args.topic}')
            if args.mode == 'test' and now-start > args.timeout:
                raise RuntimeError('No five matching frames. Check lab, ROI and debug image.')
    except KeyboardInterrupt:
        if args.mode == 'test':
            raise SystemExit(130)
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        if args.debug and latest is not None:
            save_debug(args.debug, latest)


def main():
    """Run F07 without starting a separate controller."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['image', 'test', 'live'])
    parser.add_argument('path', type=Path, nargs='?')
    parser.add_argument('--debug', type=Path)
    parser.add_argument('--topic', default='/robot1/camera/image_raw')
    parser.add_argument('--timeout', type=float, default=30)
    parser.add_argument('--min-s', type=int, default=85)
    parser.add_argument('--min-v', type=int, default=45)
    parser.add_argument('--min-area', type=int, default=60)
    args = parser.parse_args()
    if (not np.isfinite(args.timeout) or args.timeout <= 0 or args.min_area < 1 or
            not 1 <= args.min_s <= 255 or not 1 <= args.min_v <= 255):
        parser.error('Invalid timeout, area or HSV threshold')
    if bool(args.path) != (args.mode == 'image'):
        parser.error('Only image mode requires an image path')
    if args.path and args.debug and args.path.resolve() == args.debug.resolve():
        parser.error('Choose a debug path different from input')
    try:
        if args.mode == 'image':
            image = cv2.imread(str(args.path), cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f'Cannot read {args.path}')
            records = regions(masks_for(image, args.min_s, args.min_v), args.min_area)
            print(json.dumps(records, indent=2))
            if args.debug:
                save_debug(args.debug, annotate(image, records))
        else:
            run_camera(args)
    except (ValueError, RuntimeError, cv2.error, ImportError) as exc:
        raise SystemExit(f'BLOCKED F07: {exc}') from exc
