# F07 – Color classification

The robot1 F03 driver provides BGRA images. The classifier reads pixels only,
with no world-file lookups, motor commands or Supervisor. Runtime dependencies
are declared in robotics_perception/package.xml. The F07 lab copies the F03
world and adds four visual swatches without bounding objects. It uses the
standard camera at the F03 initial pose. Reset the lab before the test.

1. Source ROS, build and source install/setup.bash.
2. Run python3 src/robotics_perception/test/test_f07_colors.py.
3. Launch ros2 launch robotics_simulation f07_colors.launch.py.
4. In a separate sourced terminal, run
   python3 scripts/f07_colors.py test --debug /tmp/f07_camera.png
5. Check PASS F07 after five consecutive fresh camera frames, and inspect
   the small black ROI outlines on /tmp/f07_camera.png if it fails.
   The far row is yellow/red. The near row is green/blue, left to right.
   To verify rejection, change a lab swatch in Webots, reset the classifier
   and confirm that it times out. Restore the swatch and repeat.

For continuous processing run python3 scripts/f07_colors.py live.
Output topics are /robot1/perception/colors (std_msgs/String JSON with image
stamp, frame, dimensions, region color, bbox [x,y,w,h], area and center) and
/robot1/perception/colors_debug (sensor_msgs/Image when subscribed).
Read a still image via python3 scripts/f07_colors.py image INPUT.png --debug OUTPUT.png.
Tune --min-s, --min-v, --min-area for the camera and lighting if needed.

The acceptance test alone uses known ROI positions. General live and image
modes find color components anywhere, including similar-colored distractors.
They do not infer object type or read the eight-tile order. The original F02,
F03 and F05 lab worlds remain unchanged. No F07 commit is created automatically.
