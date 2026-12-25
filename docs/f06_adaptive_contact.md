# F06 — Adaptive contact verification and measured lift

Requires the previous F06 visual-alignment patch. No change to F04/F05,
the cube PROTO, the driver, physics parameters or ROS topic definitions.

## Evidence from the latest Webots log

The cube's visual and collision geometry are both Box with size
0.06 x 0.06 x 0.06 m (default field in F05AutoCube.proto). The reported
projected width was 60.025 mm, with stable cube position and good alignment.
At the seventh closure target, the left/right commands were 14.511 mm
and measured positions 15.538 / 15.567 mm (errors 1.027 / 1.056 mm).
The estimated distal-pad opening from the exported URDF was 52.105 mm,
and a later inspection was 51.999 mm. This is 7.920 mm below the reported
projected width, but 31 mm above empty closure. At the previous step the
residuals were only 0.252 / 0.255 mm. This suggests bilateral obstruction,
not proof of physical grip; the exact reason for the discrepancy between
the URDF-based estimate and observed contact is not known.

## Controller

1. Preserve all visual alignment/collision/settling checks before closure.
2. Wait for fresh paired joint and camera samples stable for at least 0.45 s
   at every incremental target.
3. Consider a contact candidate only if both fingers resist the same target,
   remain symmetric and the tracked cube has not shifted. Require the
   modeled gap in a bounded window: nominal projected width minus at most
   12 mm (and at least 12 mm above empty gap), through width plus 6 mm.
   The 52 mm observation is eligible, not automatically accepted.
4. Send one extra 0.8 mm closing target per finger, never full closure.
   At least 0.8 s of stable fresh observations must show limited actual
   displacement and sustained bilateral position residual. If the fingers
   track the extra command normally, reject. No force or physics change.
5. Freeze a per-pick measured contact reference, including both motor
   positions and their target, current model gap and projected cube width.
   Do not add a hard-coded 8 mm correction to the kinematic model.
6. Recheck same-cube geometry, arm pose and contact immediately before the
   first lift. This is indirect contact evidence, not force measurement.
7. Perform the existing first lift waypoint (~20 mm with the default lift).
   Require three fresh same-ID camera/motor observations of the cube rising
   in world Z with measured TCP rise within 8 mm and staying near the
   original cube-to-TCP offset. Block if the cube stays on the ground or slips.
   Repeat the verification at every subsequent lift waypoint.
8. Verify the entire 100 mm rise and a five-second hold. Keep the same
   measured contact reference through transport and arrival at placement.
   No automatic release on failure.

All thresholds are conservative simulation parameters, not hardware safety
guarantees. Aperture is model-derived, not directly measured. A sample matching
the contact candidate and the challenge is still only a contact candidate until
the camera proves payload motion. No physical Webots test was run here.

## Test

    python3 /mnt/c/Users/Natalie/Downloads/f06_adaptive_grip_fix.py
    source /opt/ros/jazzy/setup.bash
    ./scripts/build.sh
    source install/setup.bash
    python3 src/robotics_control/test/test_f06_contact.py
    python3 src/robotics_control/test/test_f06_alignment.py
    python3 src/robotics_control/test/test_f06_grip.py

Reset the Webots lab, launch f05_auto.launch.py, and run in a second sourced
terminal at the workspace root:

    python3 scripts/f06_mobile.py cycle robot1 --stage 0.20 --drop -2.08 -0.30

Expected order: ALIGN VERIFIED BEFORE CLOSE, GRIP CONTACT CANDIDATE,
GRIP CONTACT CHALLENGE, GRASP VERIFIED BEFORE LIFT, GRIP CONTACT REFERENCE,
GRIP PRE-LIFT RECHECK, PROBE LIFT VERIFIED, PICK VERIFIED, HOLD VERIFIED,
then existing transport and placement. If the probe fails, do not transport
or continue raising the arm; inspect/reset before retrying.
