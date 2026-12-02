# The runner's guards and the arm-moving tools on the corrected joint map (2026-12-02)

Simulator and code only; the arm was not moved. Background: `notes/level-check-20261201.md` (the corrected map
`measured_20261201_so101`, scene `bench_pick_replace_v1_so101_servo_lift100_rel30_m1201`) and the incident of
2026-10-04 that the guards were written for (`notes/vision-rung-notebook.md`, "First live pi0.5 run").

## Answer

- **The guard limits stay as they are** (`GuardLimits` in `src/so_arm101_v2/physical/guards.py`: jaw-tip floor 22 mm,
  box margins 60 / 35 / 0 mm). The heights and the box are computed through the scene's own joint map, so on the
  corrected scene they are already in the corrected geometry. What changed is the room under the teacher: 4.4 mm
  instead of 13.
- **The jog tools and `tools/claude_arm.py` now plan and guard through the corrected map.** Before, the jog tool
  believed the "upper arm flat" pose was 70 mm above the table when it was 15 mm above it.
- **One thing found on the way needs the arm to settle:** where the table carries the arm, the corrected map reads 15
  to 37 mm too low (section added to the level-check note). The guards err on the safe side there; the height at the
  reach in the air is not confirmed.

## 1. Guard heights and box

Method, as on 2026-10-04: run the scripted teacher over placements drawn from the scene's placement rectangle and pass
every executed command through the scene's joint map and kinematics, as the guard does with the command it is about
to send (`tools/guard_limits_scan.py`, CPU, nothing rendered; results in
`artifacts/so_arm101_v2/bench_pick_replace_v1/physical/guard_limits_20261202/summary.json`).

| | Corrected scene (`..._rel30_m1201`) | Old scene (`..._rel30`, old map) | Calibration of 2026-10-04 (SO-100 scene) |
|---|---|---|---|
| Placements drawn / completed by the teacher | 2400 / 1584 | 600 / 417 | 2400 |
| Lowest commanded jaw tip, mm | 26.4 | 32.8 | 35 |
| 1st percentile / median, mm | 28.2 / 34.6 | 34.2 / 36.3 | - |
| Floor (`min_tip_height_m`), mm | 22 | 22 | 22 |
| Commanded jaw midpoint x, m | -0.212 .. 0.218 | -0.197 .. 0.216 | -0.195 .. 0.206 |
| Commanded jaw midpoint y, m | 0.102 .. 0.360 | 0.113 .. 0.359 | 0.111 .. 0.335 |
| Box, m | x +-0.238, y 0.080 .. 0.369 | same | same |
| Room left: side / near / far, mm | 19.5 / 22 / 9 | 22 / 32 / 11 | 32 / 31 / 34 |

The draws are uniform over the rectangle and not screened, so a third fail in the inverse kinematics (unreachable
corners) and are not counted. A second draw of the corrected scene (300 placements, another seed) gives 27.8 mm
lowest and 34.7 median.

Decisions:

- **Floor: stays at 22 mm.** It does not trip on the teacher (lowest 26.4; only 11 of 1584 placements go under 28,
  all with the square 280 mm or more from the base). It still stops the incident: replayed through the corrected
  scene, the commands of `episode_20_20261004_pi05` trip `workspace_height` at step 141, at 20.6 mm, 99 steps before
  the first press; their lowest point through the corrected map is -20 mm (the old map said +4), which is the arm
  pressing on the table as it did.
  Raising the floor would stop the teacher's own far placements. Lowering it to restore the old room would let the
  jaws be commanded further into the table: the jaw-tip sites sit 27 mm above the jaws' lowest point in the grasp
  orientation, so 22 mm on the site already is the jaws commanded 5 mm into the table.
- **Expect a guard stop now and then at far placements.** November's live policy commanded up to 6 mm lower than its
  teacher's lowest (26.6 against 32.8 mm, old map) and was stopped once in 17 runs (episode 51). A policy trained on
  the corrected scene with the same spread would touch the floor on about 1 % of placements. A stop is safe (the
  runner sends the measured pose and ends the episode). If it turns out to be common, the fix is in the teacher (a
  higher approach at the far placements), not in the floor.
- **Box: margins stay.** The teacher stays inside by 9 mm (far) to 22 mm; the old scene had 11 mm at the far edge
  already. November's live commands spanned x -0.047 .. 0.146, y 0.173 .. 0.338 (old map), well inside. The box does
  not catch a sideways swing until the pan passes about 66 degrees (the reset pose swung to 64 degrees is 6 mm inside);
  the incident was stopped by the height, as on 2026-10-04.
- **Not made to depend on the joint map by a table of limits.** The quantities already follow the scene's map. The
  guard's record in `run.json` now names the map its heights are in (`guards.joint_map`).
- **Stall limits** (12 units, 10 steps, 1.5 units of motion) are in servo units: unaffected.
- **Survey tolerance** (0.10 rad from the scene's own viewing pose): unaffected in meaning, but the corrected
  scene's survey pose is other servo readings (lift -77.4, elbow 47.5, wrist flex 83.8 against -67.6, 56.0, 66.4).
  The probe of 2026-12-01 ended its survey move 0.071 rad short at the elbow, inside the tolerance; November's
  policies were 0.02 to 0.09 short. To watch on the first live run.

Regression cases, all in `tests/test_physical_guards.py`: the servo probe run of 2026-12-01
(`physical/servo_probe_20261201/run_1`, 640 steps; commands and readings in
`tests/data/servo_probe_20261201_run1_commands.csv`) replays through the corrected-scene guards without a trip and
with the lowest tip at 52.4 mm, as its `run.json` says; three commands of the October incident trip
`workspace_height`; the reset pose swung to the end of the pan range trips `workspace_xy`; the teacher at the scan's
lowest and farthest placements passes every check with 4.4 mm to spare.

## 2. The other numbers the runner uses

| Number | In | Affected by the map? |
|---|---|---|
| `START_POSE_TOLERANCE_ACT` 0.35 | `tools/run_physical_episode.py` | No. Servo units against the recorded reset readings, which the corrected scene keeps. |
| `PREFIX_TOLERANCE_RAD` 0.05 | same | No in meaning (angle differences against the scene's own viewing pose; the correction moves zeros, not scale). It is a record, not a stop. Same remark as the survey tolerance. |
| Approach caps (0.5 units per step, lead 10, overshoot 6, settle 1, floor margin 0.3) | `physical/runner.py` | No. Servo units, towards the same reset readings. |
| Shoulder floor -92, rise from below the floor | bench config, runner | No. Servo units. |
| Gate joint ranges | scene's joint map | Yes, and for the better: the corrected map allows wrist flex up to 94.3 units (76.9 before, where episodes 27 and 28 were held), shoulder lift up to 88.9 (98.7 before), elbow down to -93.5 (-84.9 before). |
| Probe wiggles (10, 8, 10, 7, 10 units; gripper 15) | `physical/servo_probe.py` | Checked on the corrected scene: every command is inside the servo range and the scene's joint range. The tightest is wrist flex: survey 83.8 + 7 = 90.8 units, 3.5 degrees inside the limit. Lowest tip 51.5 mm (the reset pose itself); during the wiggles 96 mm or more. |
| Rest thresholds (lift below -85, elbow above 85) | `tools/torque_off.py`, `tools/level_server.py` | No. Servo units. |

## 3. Jog tools (`tools/level_jog.py`, `tools/level_server.py`, `tools/level_check.py`)

- The gate's joint limits, the clearance check, the named poses, `status` and every angle and tilt the server
  answers use the corrected map. The old-map values are still given as `old_map_qpos_deg` and `old_map_tilt_*`.
- `level_check.py read` and `summary` keep the map the level check measured (`measured_20260908b_so101`) by default;
  `--joint-map measured_20261201_so101` gives the same quantities under the corrected map (the seven recorded
  readings then read 0.0 +- 1.0 degrees, written to `summary_measured_20261201_so101.json`; `summary.json` is
  byte-identical to before). A reading recorded by the server stays in the old-map format with `true_tilt_deg` added.
- Named poses, planned from the rest pose with `tools/level_jog.py --strong plan --step <name> --from-rest`:

| Pose | True angles (lift, elbow, wrist flex), deg | Servo readings | Lowest point above the table, mm | Before 2026-12-02 the same name meant |
|---|---|---|---|---|
| `u1`-`u3` upper arm flat forward | 90, -88, -70 | 78.8, -84.4, -69.8 | 70 | true 99.7, -79.7, -87.5; believed 70 mm up, really 15 |
| `f1` forearm level, upper arm back 35 | -35, 35, 0 | -47.7, 41.6, -0.2 | 201 | true -25.3, 43.4, -17.5 |
| `f2`, `w1`, `home` | 0, 0, 0 | -12.3, 5.8, -0.2 | 206 | true 9.7, 8.4, -17.5 |
| `f3` 12 degree lean | 12, -28, 0 | -0.1, -22.9, -0.2 | 206 | true 21.7, -19.7, -17.5 |
| `w2` / `w3` | 0, -25, 25 / 0, 25, -25 | | 212 / 148 | |
| `survey` November's survey pose (servo readings) | -54.7, 49.0, 67.0 | -67.7, 56.0, 66.4 | 75 (ruler: about 75) | same readings; believed 103 mm up |
| `survey_m1201` the corrected scene's designed survey pose (new) | -64.4, 40.7, 84.4 | -77.4, 47.5, 83.8 | 103 | refused: `mujoco_clip:wrist_flex` |
| `rest` parked pose (servo readings) | -74.3, 91.3, 49.5 | -87.5, 99.4, 49.1 | -15 by the kinematics, see below | same readings; believed 10 mm up |

- The level poses keep their numbers and are now truly level as written; on 2026-12-01 the same numbers under the old
  map put the arm 9.7, 8.3 and -17.4 degrees away and the jog found the difference. `f3` asks for less lean than it
  did (12 degrees true instead of 21.7), so less load on the shoulder.
- **Rest pose.** The kinematics put the parked arm 15 mm below the table (it lies on the table; the level-check note
  explains). So parking has its own clearance rule: only the move labelled `rest` that goes to the rest readings may
  end there, and nothing on the way may be more than 2 mm lower than its two ends. Every other move must keep 30 mm.
- **Gate.** A joint now counts as "not driven" only if the end of the move is where the joint already is. Before, it
  was judged from the ramp command alone, so the plan (which assumes perfect tracking) never showed a range-limit
  refusal that the lagging arm then met; that is how wrist flex 83.8 was planned and then refused on 2026-12-01.
- A goal saved by the old code (`jog_state.json` without a `joint_map`) is converted to true degrees through its
  servo readings, so a jog after the change moves by the angle asked.
- Kept unchanged: ramp 0.5 units per step, lead cap 10 (19.5 with `--strong`), stall stop, 40 s timeout, voltage
  check, 50 C limit, shoulder-load limit 650, idle park after 5 minutes, rising from below the shoulder floor.

## 4. `tools/claude_arm.py` (journal experiment 76)

- It used the SO-100 scene `bench_pick_replace_v1` with `measured_20260908b`. It now uses the corrected SO-101 scene
  and refuses a scene on another map. The command interface is unchanged; `status`/`fk` also print `lowest_arm_mm`
  and `joint_map`.
- Its height floor used bounding spheres for the mesh shapes. It now uses the same lowest-point function as the jog
  tools (`src/so_arm101_v2/physical/clearance.py`: every mesh vertex and collision shape), for the jaws and, new, for
  the forearm, wrist and camera mount.
- Margins: the jaws' lowest point stays 4 mm above the table (3 mm above the 1 mm paper square); with `--allow-low`,
  -1 mm. There is no margin to the cube: its top is at 21 mm and a grasp puts the jaws around it. With the grasp
  point at 13 mm the jaws' lowest point is at 6 mm.
- These are heights of the COMMANDED pose through the corrected map. Shoulder and elbow zeros are each good to about
  1 degree (about 5 mm at a 300 mm reach), the servos rest a few units short under load until the tool's correction
  step has run, and near the table the corrected map reads low (below). The tool's stall stop is what protects the
  table in the end.
- Its `locate` command back-projects through the scene's wrist camera, which is being re-fitted (experiment 75).
- Not run on the arm. `--dry` still needs the arm connected (it reads the present pose); the tests use a fake arm.

## 5. Only the real arm can settle (with the user present)

1. **Jaw height at the reach.** Through the corrected map, the recorded servo readings of all 13 full high-lift
   live episodes of 2026-11-14 put the jaws' lowest point 25 to 37 mm below the table at the grasp (old map: 15 to 20
   mm above it). The corrected map is confirmed by ruler only at the survey pose, in the air. Measure the lowest jaw
   point with a ruler at the grasp reach in the air (`tools/claude_arm.py goto 0 280 60`, then `40`, then `20`) and
   note the readings where the jaws touch the square. Until then, a policy trained on the corrected scene may grasp
   high or low by centimetres, and the 4 mm floor of `claude_arm.py` is not a measured margin.
2. **Parking with the new clearance rule**: `tools/lv goto survey`, then `tools/lv rest`, watching the last
   centimetre. The readings are the ones used on 2026-12-01; the rule that allows them is new.
3. **The level poses under the corrected map**: `tools/lv goto u1`, `f1`, `w1` with the bubble level; each link
   should read level within about a degree without a jog (`tilt_*` near 0 or 90).
4. **`survey_m1201`**: the gate now accepts it; that the arm reaches it (wrist flex 83.8 units) has only been shown by
   the probe run of 2026-12-01.
5. **Guard stops at far placements** and the survey tolerance, on the first live episodes of a corrected-scene policy.
