# Bubble-level check of the joint zeros (experiment 70, 2026-11-30 and 2026-12-01)

**Question.** Are the real arm's joint-zero errors inside the 3 degrees randomized in simulation?

**Answer.** No. Shoulder lift is about 9.7 degrees off, the elbow about 8.3 degrees the same way, and wrist flex about
17.4 degrees the other way. The three nearly cancel at the wrist, so the gripper and camera point the right way while
the elbow and wrist sit in the wrong place. A corrected joint map, `measured_20261201_so101`, is in the repository.

## Method

A 1 inch bubble level is laid on a flat face of one link, along the arm's fore-aft direction, and the link is brought
level. The servo positions are read (`tools/level_check.py`), passed through the joint map and the simulator's
kinematics, and give the tilt the simulator believes the link has. The link is truly level, so that believed tilt is
the accumulated zero error of the pitch joints before it. Every face used is square to its link, so the tilt is taken
to the nearest quarter turn. Pan and wrist roll cannot be checked this way.

The arm held each pose under torque and was jogged until the bubble centred (`tools/level_server.py`, `tools/lv`;
gate, ramp, table-clearance, load and temperature limits in `tools/level_jog.py`). The guide page is artifact
RfaDdmbvopmsZJ9ooeQPA5 (`notes/level-check/`).

## Readings (2026-12-01, arm with the reprinted shoulder part)

| Link | Believed tilt when level, deg | Mean | Poses |
|---|---|---|---|
| Upper arm | 9.67, 10.64, 8.70 | 9.67 | flat forward, three approaches |
| Forearm | 18.19, 17.84 | 18.02 | upper arm leaning back 30 deg, then near upright |
| Wrist block | 0.88, 0.26 | 0.57 | forearm level, then tilted up 24 deg |

Joint-zero errors (true joint angle minus what the map reports): shoulder lift +9.67, elbow +8.35, wrist flex -17.45
degrees. The upper-arm readings spread over 1.9 degrees (the shoulder sticks and jumps in that pose), so the shoulder
and elbow figures are each good to about 1 degree; their sum, 18.0, is good to about 0.4.

Files: `artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/level_check_20261130/` (`reading_*2026-12-01*.json`,
`summary.json`). The readings of 2026-11-30 are in `before_repair_20261130/` and are NOT part of the result: that day
the shoulder servo, held at 45 to 73 % load for most of an hour with no temperature check, softened the printed
shoulder part, so those readings may include its deformation (upper arm 6.3, forearm 15.6).

## Independent check

The November analysis of the live high-lift runs found that the cube's position estimated from the start-pose frame
and from the survey-pose frame of the same episode disagreed by a median 22 mm along the reach, and set "below 5 mm"
as the number to watch (`notes/vision-rung-notebook.md`). Recomputed on those 16 episodes' saved frames
(`survey_vs_reset_cube_20261201.json`): median disagreement 18.0 mm under `measured_20260908b_so101`, 3.6 mm under
`measured_20261201_so101`. Those frames were recorded in November with the old shoulder part and played no part in
the level check.

## What it changes

Under the old map the simulator misplaces the real gripper by about 26 mm at the start pose, 37 mm at the survey pose
and 51 mm at the reach (mostly height), with under 1 degree of orientation error. Every bench scene, capture and
policy so far was built on the old map. The new map is added as a new name; no scene or bench config has been switched
to it. Switching means regenerating the scenes (reset pose, survey pose, joint envelope), re-certifying the teacher,
re-recording captures and retraining. Simulation-only comparisons already queued are unaffected as comparisons.

Also on 2026-12-01: the reprinted shoulder part went onto the pan horn one screw position (90 degrees) over. The pan
servo's homing offset was moved a quarter turn (-1374 to 1698); deployment calibration is now
`physical_inference_calibration_20261201.json`. Pan has not yet been verified against the camera.

## Evidence that did not seem to fit (2026-12-01)

- **Rest pose.** With torque off the arm rests folded. Under the old map the simulator puts the lowest jaw point 8 to
  12 mm above the table there; under the corrected map 13 to 17 mm BELOW it, which cannot be.
- **Servo replays.** Re-fitting the servo model by replaying the October and September recordings through the
  corrected-map scene fits worse, not better: 4.1 and 4.2 units rms on shoulder lift and elbow against 0.7 and 0.8
  under the old map (`servo_model_fit_so101_m1201.json`). Probably the same symptom: the replayed arm meets the table.
- **November's live runs.** 7 carries in 17 with the misses about 12 mm high. A 51 mm height error at the reach, as
  the corrected map implies for the old one, is hard to square with that unless the wrist camera's feedback absorbed
  it; experiment 60 says vision absorbs a few degrees, not ten.

So the corrected map is supported by the level readings and by the cube-position check, and contradicted in height
by these three. A direct height measurement was needed to settle it; it follows.

### Resolved the same day: a ruler at the survey pose

With the arm holding the November survey pose under torque (servo readings as in the live runs), the lowest point of
the gripper was measured with a ruler from the bare table: about 75 mm. The old map predicts 103 mm, the corrected map
76 mm. So the corrected map is right in height where the arm holds itself up. The rest pose is not a fair test: with
torque off the arm lies on the table (the gripper on a mousepad, the base on the bare table), every gear sits on the
other side of its play and the links flex the other way. The worse servo replays remain unexplained in detail; the
servo model has to be re-fitted on fresh probe runs through the corrected scene before it is trusted again.

### Added 2026-12-02: where the table carries the arm, the corrected map reads far too low

Found while moving the guards and the jog tools to the corrected map (`notes/guard-limits-20261202.md`). The lowest
point of the links, computed from RECORDED servo readings through each map (same SO-101 model; table = 0):

| Situation (true height) | Old map, mm | Corrected map, mm |
|---|---|---|
| Survey pose held in the air, ruler 2026-12-01 (about 75) | 103 | 76 |
| Rest pose, torque off, arm lying on the table (about 0) | +8 to +12 | -13 to -17 |
| 2026-10-04 incident, steps 310-325 and 436-445 where the arm pressed on the table (about 0; weak, the arm was coming apart) | -22 to +16 | -46 to -13 |
| The 13 full high-lift live episodes of 2026-11-14, jaws at the cube, lowest moment (0 or a little above) | +15 to +20 | -25 to -37 |

The last row is every full episode, carries and misses alike (the jaw-tip sites read 42 to 50 mm under the old map and
-9 to +3 under the corrected one; the jaws' lowest point is 27 mm under those sites in the grasp orientation). The
jaws cannot have been 25 mm under the table, so in the rest pose and in November's grasps the corrected map is wrong
by 15 to 37 mm, always too low, and the old map is the closer one (the October row points the same way, loosely). In the one situation measured with the arm holding itself up, the
corrected map is right to 1 mm.

What I think this means, not verified: the level check levelled each link with the arm carrying its own weight, so
its three corrections contain the droop of the soft shoulder and the play of the gears under that load, besides any
true zero offset. When the table takes the weight, or the jaws rest on the towel, that droop is gone and the corrected
map over-corrects. A second possibility is that the arm of November (the old shoulder part) had other zeros than the
arm measured on 2026-12-01; the cube-position check above speaks against it for the folded poses.

It also offers an answer to the third puzzle above: in November the policy drove the jaws down until the table (or
the towel) stopped them, which gave it the height the geometry did not.

What it does to the plans: a height computed through the corrected map is a lower bound once anything touches the
table, so the guards err on the safe side. What it does not settle is where the jaws are at the reach, in the air,
just above the table, which is what a policy trained on the corrected scene needs. To measure with the user present:
the jaws over the square at the grasp reach, held in the air, with a ruler under the lowest jaw point at two or three
heights (`tools/claude_arm.py goto 0 280 60`, `40`, `20`), then lowered until they touch, noting the servo readings.

## Incidents

- 2026-11-30: shoulder servo overheated and softened the shoulder part (above). The jog tools now log temperature,
  refuse at 50 C, stop on a failed read, and park the arm after 5 minutes without a command.
- 2026-11-30: with a 10-unit command lead the shoulder could not lift the stretched arm; the lead is 19.5 (gate 20).
- 2026-11-30: a servo answered "Input voltage error" and torque cut out under heavy shoulder load on the first
  outlet; not seen after moving to another outlet.
