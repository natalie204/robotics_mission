# F21 two consecutive pairs

Use the sourced F20 workspace. The default is Webots fast mode. This changes simulator pacing only. No sensor limits, joint speeds or physics settings are changed.

- Run `python3 scripts/f21.py plan` and `python3 scripts/test_f21.py -v` offline.
- Run `python3 scripts/f21.py full --fast` for one complete operation. Case 0 is the default. Add `--case 1` through `--case 5` for other matrices. Use `--realtime` instead of `--fast` for a timing comparison.
- Add `--photo 90` to leave the last view open for up to 90 seconds after successful motion. Press Enter to close early.
- The separate diagnostic `python3 scripts/f21.py return` intentionally ends after pair one and the empty return. Each command starts a new world.
- Read the latest log path with `cat ~/robotics_logs/f21/latest.txt`. A full pass requires `PASS F21 FOUR CUBES TWO BATCHES` after driver and camera cleanup.

One camera read and inventory bind the four tasks. The two physical platform slots are reused after each verified handoff. Each batch gets a separate exchange ID and four sequenced ROS messages. During the second delivery, measured positions from the first remain obstacles. If both northern destinations are occupied, stage the fourth cube beyond them after the dual carry through the center lane. The final audit checks the second pair and then revisits the first two destinations. No supervisor moves cubes or robots.
