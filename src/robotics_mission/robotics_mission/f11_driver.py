"""Extend F05 sensing with independent color measurements from actual pixels."""
import json

from robotics_control.f05_auto_driver import AutoArmDriver
from robotics_mission.f09_core import cube_color
from robotics_perception.f07_colors import decode_image
from std_msgs.msg import String


class WarmCamera:
    """Skip the first null image without concealing other Webots errors."""

    def __init__(self, camera):
        """Keep the existing camera configuration."""
        self.device = camera

    def __getattr__(self, name):
        """Delegate width, height and other camera queries."""
        return getattr(self.device, name)

    def getImage(self):
        """Handle a missing Webots image at startup."""
        try:
            return self.device.getImage()
        except ValueError as exc:
            if 'NULL pointer access' not in str(exc):
                raise
            return None


class DeckDriver(AutoArmDriver):
    """F11-only driver, preserving F05/F06 IDs and untouched motion interfaces."""

    def init(self, webots_node, properties):
        """Publish tagged color observations on robot2 only."""
        super().init(webots_node, properties)
        if self.name == 'robot1':
            self.camera = WarmCamera(self.camera)
        if self.name == 'robot2':
            self.colors = self.node.create_publisher(String, 'f11_cubes', 1)

    def step(self):
        """Sample the same frame as the F05 recognition stream."""
        previous = self.auto_last_vision
        super().step()
        if self.name != 'robot2' or self.auto_last_vision == previous:
            return
        rows = []
        for name, camera in self.auto_cameras.items():
            objects = [o for o in camera.getRecognitionObjects() if o.getModel() == 'f05_cube']
            if not objects:
                continue
            raw = WarmCamera(camera).getImage()
            if raw is None:
                continue
            w, h = camera.getWidth(), camera.getHeight()
            image = decode_image(raw, w, h, w*4, 'bgra8')
            for obj in objects:
                coords = obj.getPositionOnImage()
                dims = obj.getSizeOnImage()
                color, coverage = cube_color(image, (coords[0], coords[1]), (dims[0], dims[1]))
                rows.append(dict(id=obj.getId(), model='f05_cube', camera=name,
                                 position=list(obj.getPosition()),
                                 orientation=list(obj.getOrientation()),
                                 color=color, coverage=coverage))
        data = dict(stamp=self.auto_last_vision, objects=rows)
        self.colors.publish(String(data=json.dumps(data)))
