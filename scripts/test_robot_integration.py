"""Non-motion F03 smoke test: require live finite telemetry from both robots."""
import json
import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, Vector3Stamped
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String


def main():
    """Run after simulation and both drivers are connected."""
    rclpy.init()
    node = rclpy.create_node('f03_smoke_test')
    received = {}
    subscriptions = []

    for robot in ('robot1', 'robot2'):
        for suffix, kind in [
            ('gps_position', PointStamped),
            ('imu_rpy', Vector3Stamped),
            ('motor_states', JointState),
            ('device_inventory', String),
        ]:
            topic = '/' + robot + '/' + suffix
            subscriptions.append(node.create_subscription(
                kind, topic, lambda msg, t=topic: received.__setitem__(t, msg), 10
            ))
    topic = '/robot1/camera/image_raw'
    subscriptions.append(node.create_subscription(
        Image, topic, lambda msg: received.__setitem__(topic, msg), 5
    ))

    try:
        until = time.monotonic() + 20
        while len(received) < 9 and time.monotonic() < until:
            rclpy.spin_once(node, timeout_sec=0.2)
        if len(received) != 9:
            raise RuntimeError(f'Received {len(received)}/9 topics: {sorted(received)}')
        for robot in ('robot1', 'robot2'):
            prefix = '/' + robot
            pos = received[prefix + '/gps_position'].point
            imu = received[prefix + '/imu_rpy'].vector
            joints = received[prefix + '/motor_states']
            info = json.loads(received[prefix + '/device_inventory'].data)
            assert all(math.isfinite(v) for v in (pos.x, pos.y, pos.z))
            assert all(math.isfinite(v) for v in (imu.x, imu.y, imu.z))
            assert info['robot'] == robot and len(info['wheel_order']) == 4
            assert len(joints.name) == len(joints.position) and joints.name
            assert all(math.isfinite(v) for v in joints.position)
            assert any(not item['wheel'] for item in info['motors'])
            if robot == 'robot1':
                assert pos.x < 0 and abs(pos.z - 0.12) < 0.15
            else:
                assert abs(pos.x) < 1.2 and abs(pos.y) < 1.2
                assert abs(pos.z - 0.32) < 0.15
            print(f'PASS {robot}: GPS, IMU, motor states, inventory')
        image = received['/robot1/camera/image_raw']
        assert image.width == 320 and image.height == 240
        assert image.encoding == 'bgra8' and len(image.data) == 320 * 240 * 4
        print('PASS robot1 camera')
        print('F03 telemetry smoke test PASSED')
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
