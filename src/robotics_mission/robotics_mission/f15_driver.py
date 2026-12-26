"""F15 cargo telemetry for both robots. The cube is always a free Solid."""
import json

from robotics_mission.f09_driver import TaskDriver
from robotics_mission.f11_driver import DeckDriver
from std_msgs.msg import String


class CargoSensor:
    """Capture a synchronized sample from the local tray camera and base sensors."""

    def init(self, webots_node, properties):
        """Keep the original F14 cameras and actuator interfaces."""
        super().init(webots_node, properties)
        self.tray_cam = self.robot.getDevice('f15_tray_camera')
        if self.tray_cam is None:
            raise RuntimeError('Missing F15 tray camera')
        self.tray_cam.enable(self.dt*2)
        self.tray_cam.recognitionEnable(self.dt*2)
        self.tray_pub = self.node.create_publisher(String, 'f15_cargo', 5)
        self.tray_step = 0

    def step(self):
        """Publish relative cargo pose without world position access or pose writes."""
        super().step()
        self.tray_step += 1
        if self.tray_step < 6 or self.tray_step % 2:
            return
        objects = []
        for obj in self.tray_cam.getRecognitionObjects():
            if obj.getModel() == 'f05_cube':
                objects.append(dict(id=obj.getId(), p=list(obj.getPosition()),
                                    a=list(obj.getOrientation())))
        data = dict(t=self.robot.getTime(), objects=objects, gps=list(self.gps.getValues()),
                    imu=list(self.imu.getRollPitchYaw()),
                    arm=[self.sensors[f'arm{i}'].getValue() for i in range(1, 6)])
        self.tray_pub.publish(String(data=json.dumps(data)))


class FloorCargo(CargoSensor, TaskDriver):
    """F15 variant of the robot1 driver."""


class DeckCargo(CargoSensor, DeckDriver):
    """F15 variant of the robot2 driver."""
