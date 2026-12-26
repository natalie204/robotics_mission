# F18 Dual cube platform transfer

Build the workspace, source install/setup.bash, then run python3 src/robotics_mission/test/test_f18.py.
Run python3 scripts/f18.py MODE from the workspace. Add --case 0 through --case 5 to select
a color matrix and --fast for accelerated Webots. Each mode starts a new launch.
Keep both robot calibrations, the validated F17 V4 and the original F11 worlds.

* plan reads the matrix on robot1 and checks robot2 arm motions without driving.
* scan exchanges the ordered manifest, approaches the platform row and verifies two IDs and colors.
* load picks the outer cube from a lateral offset and puts it into the tray.
* pair takes the second cube into the gripper while monitoring the first in the tray.
* transport crosses the platform with both loads, ending before release.
* stage also places the second and then the first in their assigned output slots.
* integrated starts with all cubes on the floor. Robot1 physically stages the first pair and
  retreats. Robot2 must find the same two IDs and colors before taking them to the right.

The first six tests use a separate two-cube start fixture derived from F11 and F17.
No controller writes an object pose. Robot2 carries the first two matrix entries only.
Position, tray, fingertip, identity, color, and release checks stay active.
Look for F18 OUTPUT VERIFIED twice in stage or integrated, PASS F18 and F18 CLEANUP VERIFIED.
If cleanup is interrupted, close Webots and use python3 scripts/f18.py cleanup --sid NUMBER
with the SID printed by that specific launch.
