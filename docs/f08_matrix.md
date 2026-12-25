# F08 Color Matrix Reading

Run from the root of robotics_ws, with ROS Jazzy and install/setup.bash sourced.
Use one camera publisher only. The F08 launch runs both F03 drivers. No Supervisor,
recognition fields, tile color data or motor commands enter the reader.

## Reading pose

The F08 copies of arena_robots.wbt keep the eight editable F02 ColorTile nodes.
Only robot1 starts at (-2.73, -0.23) with yaw -pi/2. Its front camera is mounted
at (0.24, 0, 0.55) in these worlds only. The higher mounting point brings the
whole board into view. Tile 01 is at bottom right of the image. Read the near
row right to left, then the far row right to left. The reader samples projected
tile interiors, so it requires this pose and camera. It does not navigate there.
It accepts permutations of the tile colors without changes to the reader.

## Verification

1. Run python3 src/robotics_perception/test/test_f08_matrix.py.
2. Run ros2 launch robotics_simulation f08_matrix.launch.py case:=0.
3. In a second terminal run python3 scripts/f08_matrix.py test --case 0 --debug /tmp/f08.png.
4. To check changes manually, replace both zeros with the same case from 1 to 5.
   Stop the previous launch between runs. Alternatively stop all other launches
   and run python3 scripts/f08_suite.py. This starts, tests and stops cases 0 to 5.
   It leaves one annotated frame per case under /tmp/f08_case_N.png. If the WSL
   Webots process stays open, close it and use the manual commands.
5. For custom colors, edit TILE_01 through TILE_08 in the open F08 scene tree,
   then run python3 scripts/f08_matrix.py read --debug /tmp/f08_custom.png.
   A test against case 0 intentionally fails for a changed layout. To test rejection,
   set one cell to gray. The next fresh read must time out instead of guessing.

## ROS interface

python3 scripts/f08_matrix.py live consumes /robot1/camera/image_raw and publishes
std_msgs/String JSON to /robot1/color_sequence for each stable valid image.
Fields are colors, pickup_order, target_order, pairs (index, cube, zone), and
stamp [sec, nanosec]. Consumers should deduplicate by plan and reject stale data.
The read and test modes print results locally. The six cases are test oracles only.
The default policy requires all four colors in each row. Use --allow-repeat-targets
for a variant allowing several cubes in the same zone. Cube colors remain distinct.
A valid matrix requires at least 72% coverage in every region and five matching
fresh images. Loss of confidence stops publication until stability returns.
