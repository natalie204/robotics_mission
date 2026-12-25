# F06 — Loaded grip reference and compensated slip monitoring

Prerequisite: the F06 adaptive grip patch. F04, F05, ROS topics, cube physics,
and pre-lift iterative contact verification are unchanged.

## Log diagnosis (December 25)

The final log shows a verified probe and a measured cube rise of 99.958 mm
(TCP rise 100.00 mm). Before loading, joint positions were 15.503/15.496 mm;
at the last sample, 13.848/17.151 mm. Their sum and estimated distal pad gap
(51.999 mm) stayed constant. The 1.655 mm opposed motion exceeds the old
individual position tolerance (1.5 mm), but it translates the pad midpoint.
Cube cross-jaw translation since pre-lift is 1.616 mm, about 0.039 mm less
than the predicted pad translation. The residual sum also remains 3.573 mm.
The final sample is evidence of a maintained grasp, not proof of subsequent
transport. The current log contains only ONE 100 mm sample because the old
guard aborted; the new live test still requires three fresh samples per step.

## Controller

1. Preserve strict bilateral closure/contact challenge and pre-lift checks.
2. Compute the measured pad midpoint with ArmModel.pad_frames(q, f), using
   actual finger sensor values and the exported geometry. Express the cube
   centroid and orientation relative to that jaw frame.
3. At the first approximately 20 mm lift, check physical world-Z rise and
   the measured cube-to-jaw relation in three fresh same-ID samples. Require
   consistent compensated pose and modeled gap. Only then create a frozen
   LoadedGripReference with the last actual probe observation.
4. During later lift and hold check both the original unloaded and the
   loaded reference. Enforce at most 2.5 mm model-gap deviation, 3 mm
   differential jaw-center travel, 3 mm compensated 3D slip (2.5 mm depth),
   6 degrees symmetry-aware cube rotation, and preserved aggregate residual
   with no significant negative individual command residual. The individual
   1.5 mm plateau rule remains in the pre-lift phase; it is not appropriate
   for opposed motion under load. Never rebase the loaded reference to a
   drifting cube. Check actual world rise at every lift step.
5. Check the same fixed reference throughout the 5-second hold, carry
   navigation and arrival. Stop on missing same-ID camera observation,
   stale or unpaired telemetry, changed arm posture, gap/contact loss or
   genuine relative slip. No invented replacement cube coordinates.
6. Recheck during placement waypoints up to the final setdown, where
   support can take the load; require the known world target before release.
   No automatic release on failures.

The reference is local to the current cube, not a global calibration, and
the modeled gap is not a direct physical-contact measurement. Aggregate
motor residual and vision are indirect contact evidence; no force sensor
has been added. Thresholds are chosen from the supplied simulation run and
tested offline; Webots physics and actual carry remain to be tested.

## Install / test

    python3 /mnt/c/Users/Natalie/Downloads/f06_loaded_grip_fix.py
    source /opt/ros/jazzy/setup.bash
    ./scripts/build.sh
    source install/setup.bash
    python3 src/robotics_control/test/test_f06_loaded_grip.py
    python3 src/robotics_control/test/test_f06_contact.py
    python3 src/robotics_control/test/test_f06_alignment.py
    python3 src/robotics_control/test/test_f06_grip.py

Reset the Webots lab, launch f05_auto.launch.py, and run in a second sourced
terminal at the workspace root:

    python3 scripts/f06_mobile.py cycle robot1 --stage 0.20 --drop -2.08 -0.30

Expected order: prior verified contact, PROBE LIFT MEASURED,
LOADED GRIP REFERENCE, PROBE LIFT VERIFIED, LIFT MEASURED, PICK VERIFIED,
HOLD VERIFIED, CARRY GRIP VERIFIED, ARRIVAL GRIP VERIFIED, PASS F06.
On failure preserve the log and inspect/reset instead of forcing movement.
