# F17 Dual cube pickup and transportation

Build from the workspace root with ./scripts/build.sh and source install/setup.bash.
Run python3 src/robotics_mission/test/test_f17.py and then python3 scripts/f17.py MODE.
Use --case 0 through --case 5 to select a matrix. Start with real time, then repeat with --fast.
Each mode launches its own world and includes the preceding physical steps.

* plan reads eight tiles and checks nominal second-pick and deck IK without motion.
* scan surveys four cubes, binds physical IDs and validates the route.
* load places pickup 1 in the empty tray, verifies its ID and stows the arm.
* pair moves to pickup 2, grasps it and verifies simultaneous occupancy.
* transport moves both to the platform, ending with both still on robot1.
* stage repeats transport, places the held cube at slot 2, extracts the first at slot 1,
  verifies both after release and backs away. Robot2 stays parked.

Require PASS F17 for the chosen mode and F17 CLEANUP VERIFIED.
Never start another mission in the same ROS domain at the same time.
If an interrupted launch leaves its drivers behind after closing Webots, use
python3 scripts/f17.py cleanup --sid NUMBER with the SID printed by that launch.
