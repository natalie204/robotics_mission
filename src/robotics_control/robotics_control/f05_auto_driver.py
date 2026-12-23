"""F05-only driver extends F03/F04 with recognition and actual URDF export."""
import json
import math

from robotics_control.youbot_driver import YoubotDriver
from std_msgs.msg import String


class AutoArmDriver(YoubotDriver):
    """Retain the original wheel/arm interfaces, add two sensor streams."""

    def init(self, webots_node, properties):
        """Enable recognition and obtain the real model from the simulator."""
        super().init(webots_node, properties)
        self.auto_cameras = {}
        for name in ('f05_cam_a', 'f05_cam_b'):
            device = self.robot.getDevice(name)
            if device is None:
                raise RuntimeError(f'Missing {name}; use the F05 automatic lab')
            device.enable(self.dt * 3)
            device.recognitionEnable(self.dt * 3)
            self.auto_cameras[name] = device
        self.auto_urdf = self.robot.getUrdf()
        if not self.auto_urdf:
            raise RuntimeError('Webots URDF export is empty')
        self.auto_model_pub = self.node.create_publisher(String, 'f05_urdf', 1)
        self.auto_vision_pub = self.node.create_publisher(String, 'f05_objects', 1)
        self.auto_last_model = -math.inf
        self.auto_last_vision = -math.inf
        self.node.get_logger().info('F05 AUTO READY: recognition + exported URDF')

    def step(self):
        """Publish visible cube observations; never modify cube or robot pose."""
        super().step()
        now = self.robot.getTime()
        if now - self.auto_last_model >= 1.0:
            self.auto_model_pub.publish(String(data=self.auto_urdf))
            self.auto_last_model = now
        if now - self.auto_last_vision < 0.12:
            return
        objects = []
        for name, camera in self.auto_cameras.items():
            for obj in camera.getRecognitionObjects():
                if obj.getModel() != 'f05_cube':
                    continue
                objects.append({
                    'camera': name, 'id': obj.getId(), 'model': obj.getModel(),
                    'position': list(obj.getPosition()),
                    'orientation': list(obj.getOrientation()),
                })
        self.auto_vision_pub.publish(String(data=json.dumps(objects)))
        self.auto_last_vision = now
