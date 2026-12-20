# robotictreehashset

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class HealthCheckNode(Node):

    def __init__(self):
        super().__init__('health_check')

        self.publisher = self.create_publisher(
            String,
            '/robotics/health',
            10,
        )

        self.timer = self.create_timer(
            1.0,
            self.publish_status,
        )

        self.get_logger().info(
            'Robotics project initialized successfully.'
        )

    def publish_status(self):
        message = String()
        message.data = 'READY'

        self.publisher.publish(message)

        self.get_logger().info(
            f'Project status: {message.data}'
        )


def main(args=None):
    rclpy.init(args=args)
    node = HealthCheckNode()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
