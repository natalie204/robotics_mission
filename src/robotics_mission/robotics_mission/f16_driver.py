"""F16 inherits F05 recognition and F15 tray sensing, retaining F03 commands."""
import math

from robotics_control.f05_auto_driver import AutoArmDriver
from robotics_mission.f09_driver import WarmCamera
from robotics_mission.f15_driver import CargoSensor


class TrayArmDriver(CargoSensor, AutoArmDriver):
    """Use four synchronized recognition cameras for the full arm swing."""

    def init(self, webots_node, properties):
        """Declare additional viewpoints before the first image."""
        super().init(webots_node, properties)
        if self.name == 'robot1':
            self.camera = WarmCamera(self.camera)
        for name in ('f16_side', 'f16_rear'):
            cam = self.robot.getDevice(name)
            if cam is None:
                raise RuntimeError('Missing F16 camera '+name)
            cam.enable(self.dt*3)
            cam.recognitionEnable(self.dt*3)
            self.auto_cameras[name] = cam

    def on_joints(self, msg):
        """Synchronize joint arrival for small arm strokes, preserving finger control."""
        if set(msg.name) != {f'arm{i}' for i in range(1, 6)} or len(msg.position) != 5:
            return super().on_joints(msg)
        if len(msg.name) != 5:
            return
        commands = []
        for name, target in zip(msg.name, msg.position):
            motor = self.motors[name]
            now = self.sensors[name].getValue()
            if (not math.isfinite(now) or not motor.getMinPosition() <= target
                    <= motor.getMaxPosition()):
                raise ValueError('F16 invalid arm target or measurement')
            commands.append((motor, target, abs(target-now)))
        duration = max(.13, max(v for _, _, v in commands)/.36)
        for motor, target, delta in commands:
            motor.setVelocity(min(motor.getMaxVelocity(), max(.018, delta/duration)))
            motor.setPosition(target)
