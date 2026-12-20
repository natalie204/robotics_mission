"""Shared Webots/ROS 2 hardware smoke-test plugin for both youBots."""
# robotictreehashset
import json
import math

from controller import Motor
import rclpy
from geometry_msgs.msg import PointStamped, Vector3Stamped
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import Float64MultiArray, String


class YoubotDriver:
    """Expose raw wheel commands, bounded joint commands and sensor feedback."""

    def init(self, webots_node, properties):
        """Bind to the current Webots robot and create its ROS namespace."""
        self.robot = webots_node.robot
        self.name = self.robot.getName()
        self.dt = int(self.robot.getBasicTimeStep())
        if self.name not in ('robot1', 'robot2'):
            raise RuntimeError(f'Unexpected robot name: {self.name}')

        if not rclpy.ok():
            rclpy.init(args=[])
        self.node = rclpy.create_node(
            'integration_driver',
            namespace='/' + self.name,
            use_global_arguments=False,
        )

        self.motors = {}
        for index in range(self.robot.getNumberOfDevices()):
            device = self.robot.getDeviceByIndex(index)
            if isinstance(device, Motor):
                self.motors[device.getName()] = device

        self.wheels = sorted(
            name for name in self.motors if name.lower().startswith('wheel')
        )
        if len(self.wheels) != 4:
            raise RuntimeError(
                f'Expected four wheel motors, found {self.wheels}; '
                f'all motors: {list(self.motors)}'
            )

        self.sensors = {}
        devices = []
        for name, motor in sorted(self.motors.items()):
            sensor = motor.getPositionSensor()
            if sensor is not None:
                sensor.enable(self.dt)
                self.sensors[name] = sensor
            minimum = motor.getMinPosition()
            maximum = motor.getMaxPosition()
            devices.append({
                'name': name,
                'min': minimum if math.isfinite(minimum) else None,
                'max': maximum if math.isfinite(maximum) else None,
                'max_velocity': motor.getMaxVelocity(),
                'position_sensor': sensor is not None,
                'wheel': name in self.wheels,
            })
            if name in self.wheels:
                motor.setPosition(float('inf'))
                motor.setVelocity(0.0)

        self.gps = self.robot.getDevice('base_gps')
        self.imu = self.robot.getDevice('base_imu')
        if self.gps is None or self.imu is None:
            raise RuntimeError('Missing GPS or InertialUnit in bodySlot.')
        self.gps.enable(self.dt)
        self.imu.enable(self.dt)

        self.camera = None
        if self.name == 'robot1':
            self.camera = self.robot.getDevice('front_camera')
            if self.camera is None:
                raise RuntimeError('Missing front_camera on robot1.')
            self.camera.enable(self.dt * 3)
            self.image_pub = self.node.create_publisher(
                Image, 'camera/image_raw', 5
            )

        self.gps_pub = self.node.create_publisher(
            PointStamped, 'gps_position', 10
        )
        self.imu_pub = self.node.create_publisher(
            Vector3Stamped, 'imu_rpy', 10
        )
        self.state_pub = self.node.create_publisher(
            JointState, 'motor_states', 10
        )
        self.inventory_pub = self.node.create_publisher(
            String, 'device_inventory', 10
        )
        self.inventory = json.dumps({
            'robot': self.name,
            'wheel_order': self.wheels,
            'motors': devices,
        })

        self.node.create_subscription(
            Float64MultiArray, 'wheel_velocity_cmd', self.on_wheels, 10
        )
        self.node.create_subscription(
            JointState, 'joint_position_cmd', self.on_joints, 10
        )
        self.wheel_targets = [0.0] * 4
        self.last_command = -math.inf
        self.last_publish = -math.inf
        self.last_inventory = -math.inf
        self.node.get_logger().info(
            f'F03 READY: {self.name}; wheel order: {self.wheels}'
        )
        self.node.get_logger().info(self.inventory)

    def on_wheels(self, msg):
        """Accept exactly four finite wheel speeds in published name order."""
        if len(msg.data) != 4 or not all(
            math.isfinite(value) for value in msg.data
        ):
            self.node.get_logger().warning('Invalid wheel command.')
            return
        self.wheel_targets = [
            max(-limit, min(limit, float(value)))
            for name, value in zip(self.wheels, msg.data)
            for limit in [min(2.0, self.motors[name].getMaxVelocity())]
        ]
        self.last_command = self.robot.getTime()

    def on_joints(self, msg):
        """Accept named, finite and in-range non-wheel motor positions."""
        if len(msg.name) != len(msg.position) or not msg.name:
            self.node.get_logger().warning('Expected name/position pairs.')
            return
        commands = []
        for name, position in zip(msg.name, msg.position):
            motor = self.motors.get(name)
            if motor is None or name in self.wheels:
                self.node.get_logger().warning(f'Not a joint motor: {name}')
                return
            lo, hi = motor.getMinPosition(), motor.getMaxPosition()
            if not (math.isfinite(position) and lo < hi and lo <= position <= hi):
                self.node.get_logger().warning(
                    f'Invalid position for {name}: {position}; [{lo}, {hi}]'
                )
                return
            commands.append((motor, position))
        for motor, position in commands:
            motor.setVelocity(min(motor.getMaxVelocity(), 0.5))
            motor.setPosition(position)

    def step(self):
        """Update commands and publish measurements on each simulation step."""
        rclpy.spin_once(self.node, timeout_sec=0.0)
        now = self.robot.getTime()

        if now - self.last_command > 0.5:
            self.wheel_targets = [0.0] * 4
        for name, velocity in zip(self.wheels, self.wheel_targets):
            self.motors[name].setVelocity(velocity)

        if now - self.last_inventory >= 1.0:
            self.inventory_pub.publish(String(data=self.inventory))
            self.last_inventory = now
        if now - self.last_publish < 0.096:
            return

        self.last_publish = now
        stamp = self.node.get_clock().now().to_msg()

        gps = PointStamped()
        gps.header.stamp = stamp
        gps.header.frame_id = 'world'
        gps.point.x, gps.point.y, gps.point.z = self.gps.getValues()
        self.gps_pub.publish(gps)

        imu = Vector3Stamped()
        imu.header.stamp = stamp
        imu.header.frame_id = self.name + '/base_link'
        imu.vector.x, imu.vector.y, imu.vector.z = self.imu.getRollPitchYaw()
        self.imu_pub.publish(imu)

        states = JointState()
        states.header.stamp = stamp
        states.name = sorted(self.sensors)
        states.position = [
            self.sensors[name].getValue() for name in states.name
        ]
        self.state_pub.publish(states)

        if self.camera is not None:
            data = self.camera.getImage()
            if data is not None:
                image = Image()
                image.header.stamp = stamp
                image.header.frame_id = self.name + '/front_camera'
                image.height = self.camera.getHeight()
                image.width = self.camera.getWidth()
                image.encoding = 'bgra8'
                image.is_bigendian = 0
                image.step = image.width * 4
                image.data = data
                self.image_pub.publish(image)
