"""Live F11 color observations and continuous tray monitoring on the F16 arm."""
import json

from robotics_mission.f09_core import cube_color
from robotics_mission.f09_driver import WarmCamera
from robotics_mission.f16_driver import TrayArmDriver
from robotics_mission.f17_core import Pocket
from robotics_perception.f07_colors import decode_image
from std_msgs.msg import String


class PlatformDriver(TrayArmDriver):
    """Keep side cameras for manipulation and use the original F11 views for color."""

    def init(self, webots_node, properties):
        """Use an independent occupancy counter in the persistent driver."""
        super().init(webots_node, properties)
        self.interval = Pocket()
        self.cargo = self.node.create_publisher(String, 'f18_tray', 1)
        self.colors = self.node.create_publisher(String, 'f11_cubes', 1)

    def step(self):
        """Inspect the same fresh camera frames as F15 and F05."""
        previous = self.auto_last_vision
        super().step()
        if self.tray_step >= 6 and self.tray_step % 2 == 0:
            rows = [dict(id=o.getId(), p=list(o.getPosition()), a=list(o.getOrientation()))
                    for o in self.tray_cam.getRecognitionObjects() if o.getModel() == 'f05_cube']
            record = self.interval.observe(self.robot.getTime(), rows)
            self.cargo.publish(String(data=json.dumps(record)))
        # Skip HSV processing during travel. Recognition and tray telemetry run above.
        if self.auto_last_vision == previous or self.colors.get_subscription_count() == 0:
            return
        rows = []
        for name in ('f05_cam_a', 'f05_cam_b'):
            cam = self.auto_cameras[name]
            cubes = [o for o in cam.getRecognitionObjects() if o.getModel() == 'f05_cube']
            if not cubes:
                continue
            raw = WarmCamera(cam).getImage()
            if raw is None:
                continue
            w, h = cam.getWidth(), cam.getHeight()
            image = decode_image(raw, w, h, w*4, 'bgra8')
            for o in cubes:
                p, z = o.getPositionOnImage(), o.getSizeOnImage()
                color, coverage = cube_color(image, (p[0], p[1]), (z[0], z[1]))
                rows.append(dict(id=o.getId(), model='f05_cube', camera=name,
                                 position=list(o.getPosition()),
                                 orientation=list(o.getOrientation()),
                                 color=color, coverage=coverage))
        record = dict(stamp=self.auto_last_vision, objects=rows)
        self.colors.publish(String(data=json.dumps(record)))
