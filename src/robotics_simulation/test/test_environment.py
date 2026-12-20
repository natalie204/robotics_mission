# robotictreehashset

import re
from pathlib import Path
import unittest


PACKAGE = Path(__file__).resolve().parents[1]
WORLD = PACKAGE / 'worlds/arena.wbt'


class TestEnvironment(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.world = WORLD.read_text(encoding='utf-8')

    def test_world_exists(self):
        self.assertTrue(WORLD.is_file())

    def test_world_version(self):
        self.assertTrue(
            self.world.startswith('#VRML_SIM R2025a utf8')
        )

    def test_four_cubes(self):
        cubes = re.findall(
            r'DEF CUBE_(\w+) ColoredCube',
            self.world,
        )
        self.assertEqual(len(cubes), 4)
        self.assertEqual(
            set(cubes),
            {'YELLOW', 'RED', 'GREEN', 'BLUE'},
        )

    def test_eight_tiles(self):
        tiles = re.findall(
            r'DEF TILE_(\d+) ColorTile',
            self.world,
        )
        self.assertEqual(len(tiles), 8)
        self.assertEqual(
            set(tiles),
            {f'{i:02d}' for i in range(1, 9)},
        )

    def test_four_target_zones(self):
        targets = re.findall(
            r'DEF TARGET_(\w+) Solid',
            self.world,
        )
        self.assertEqual(len(targets), 4)
        self.assertEqual(
            set(targets),
            {'YELLOW', 'RED', 'GREEN', 'BLUE'},
        )

    def test_platform_geometry(self):
        match = re.search(
            r'DEF TRANSFER_PLATFORM TransferPlatform\s*'
            r'\{([^}]*)\}',
            self.world,
        )
        self.assertIsNotNone(match)

        fields = match.group(1)
        size = re.search(
            r'size\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)',
            fields,
        )
        self.assertIsNotNone(size)

        x, y, z = map(float, size.groups())
        self.assertAlmostEqual(x, y)
        self.assertGreater(z, 0)
        self.assertGreaterEqual(x, 3 * 0.60)
        self.assertLess(y, 6)

        self.assertRegex(
            fields,
            r'translation\s+0\s+0\s+0\.10',
        )

    def test_cubes_have_physics(self):
        proto = (
            PACKAGE / 'protos/ColoredCube.proto'
        ).read_text()

        self.assertIn('physics Physics', proto)
        self.assertIn('boundingObject Box', proto)

    def test_tiles_are_editable(self):
        proto = (
            PACKAGE / 'protos/ColorTile.proto'
        ).read_text()

        self.assertIn('field SFColor color', proto)
        self.assertIn('baseColor IS color', proto)

    def test_center_line_exists(self):
        self.assertIn('DEF CENTER_LINE Solid', self.world)

    def test_proto_files_exist(self):
        for name in [
            'ColoredCube.proto',
            'ColorTile.proto',
            'TransferPlatform.proto',
        ]:
            self.assertTrue(
                (PACKAGE / 'protos' / name).is_file()
            )


if __name__ == '__main__':
    unittest.main(verbosity=2)
