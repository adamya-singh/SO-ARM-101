"""Episode guards of the physical runner (no hardware): workspace, survey, stall, brightness, and the runner hook."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from conftest import REPOSITORY_ROOT
from so_arm101_v2.contracts.bench import scene_bench_config
from so_arm101_v2.contracts.physical import act_to_physical_normalized, physical_normalized_to_act
from so_arm101_v2.physical.guards import SURVEY_ONLY, EpisodeGuards, GuardLimits, frame_brightness
from so_arm101_v2.physical.runner import run_episode
from test_physical_runner import FakeBackend, FakePolicy

SCENE = REPOSITORY_ROOT / "simulation_code/model/bench_pick_replace_v1/scene_bench_pick_replace_v1.xml"


def _bench():
    return scene_bench_config(SCENE)


def _decision(physical, held=False):
    return SimpleNamespace(sent_physical=np.asarray(physical, np.float32), held=held)


def _lit(value=120):
    return SimpleNamespace(image=np.full((256, 256, 3), value, np.uint8))


def test_brightness_floor_separates_lights_off_from_the_lit_bench():
    assert not frame_brightness(np.full((256, 256, 3), 2, np.uint8))["ok"]          # episode_16: mean 1.4, p99 3
    dim = np.full((256, 256, 3), 30, np.uint8); dim[:40] = 200                       # a dim bench with the towel in view
    assert frame_brightness(dim)["ok"]


def test_workspace_floor_and_box_use_the_commanded_pose():
    bench = _bench()
    guards = EpisodeGuards(SCENE, bench)
    reset = np.asarray(bench.reset_physical, np.float32)
    measured = physical_normalized_to_act(reset)
    assert guards.before_send(0, measured, _decision(reset), _lit()) is None
    # The episode_20 command at step 240: jaws 13 mm above the table beside the base.
    low = np.array([60.4, -24.1, 76.1, 55.1, 35.4, 33.0], np.float32)
    assert guards.before_send(1, measured, _decision(low), None) == "workspace_height"
    assert guards.trip["step"] == 1 and guards.trip["detail"]["tip_height_m"] < 0.022
    # A held step sends the measured pose: never a workspace trip.
    guards.reset()
    assert guards.before_send(0, measured, _decision(low, held=True), None) is None
    # The jaw midpoint must stay inside the box: the reset pose sits at y = 0.184 m, outside a box that ends at 0.17.
    guards.reset()
    assert guards.box == pytest.approx((-0.2378, 0.2378, 0.0804, 0.3694), abs=1e-3)
    guards.box = (guards.box[0], guards.box[1], guards.box[2], 0.17)
    assert guards.before_send(0, measured, _decision(reset), None) == "workspace_xy"


def test_survey_checks_pose_then_target_and_survey_only_stops_cleanly():
    bench = _bench()
    viewing = bench.joint_map_object.mujoco_to_act(np.asarray(bench.viewing_qpos, np.float32))
    sent = act_to_physical_normalized(viewing)
    towel = np.full((256, 256, 3), 20, np.uint8)
    towel[60:140, 90:170] = 230           # the towel
    towel[85:115, 115:145] = 15           # the cube on it
    # At the viewing pose with the towel and cube in view: passes; survey-only stops there.
    guards = EpisodeGuards(SCENE, bench)
    assert guards.before_send(bench.observation_steps, viewing, _decision(sent), SimpleNamespace(image=towel)) is None
    assert guards.survey["pose_ok"] and guards.survey["target_ok"]
    staged = EpisodeGuards(SCENE, bench, stop_after_survey=True)
    assert staged.before_send(bench.observation_steps, viewing, _decision(sent), SimpleNamespace(image=towel)) == SURVEY_ONLY
    # Elbow 13 units short (episode_20): refused on the pose before the frame is even considered.
    short = act_to_physical_normalized(viewing).copy(); short[2] += 12.7
    guards.reset()
    assert guards.before_send(bench.observation_steps, physical_normalized_to_act(short), _decision(short), SimpleNamespace(image=towel)) == "survey_pose_not_reached"
    assert guards.survey["joint"] == "elbow_flex"
    # At the pose but the frame shows only the mat.
    mat = np.full((256, 256, 3), 60, np.uint8)
    guards.reset()
    assert guards.before_send(bench.observation_steps, viewing, _decision(sent), SimpleNamespace(image=mat)) == "survey_target_not_visible"
    advisory = EpisodeGuards(SCENE, bench, survey_gate=False)
    assert advisory.before_send(bench.observation_steps, viewing, _decision(sent), SimpleNamespace(image=mat)) is None
    assert advisory.survey["target_ok"] is False
    # Record-only also covers the pose (a fixed-view policy stays at the reset pose).
    advisory.reset()
    assert advisory.before_send(bench.observation_steps, physical_normalized_to_act(short), _decision(short), SimpleNamespace(image=mat)) is None
    assert advisory.survey["pose_ok"] is False


def test_stall_needs_a_large_error_that_is_not_closing():
    bench = _bench()
    reset = np.asarray(bench.reset_physical, np.float32)
    measured = physical_normalized_to_act(reset)
    command = reset.copy(); command[2] -= 14.0                      # elbow commanded 14 units away, arm never moves
    guards = EpisodeGuards(SCENE, bench)
    reasons = [guards.before_send(step, measured, _decision(command), None) for step in range(12)]
    assert reasons[:10] == [None] * 10 and reasons[10] == "stall:elbow_flex"
    # The same error while the joint is moving toward the command is servo lag, not a stall.
    guards.reset()
    for step in range(30):
        pose = reset.copy(); pose[2] -= 1.0 * step
        command = pose.copy(); command[2] -= 14.0
        assert guards.before_send(step, physical_normalized_to_act(pose), _decision(command), None) is None
    # A resting error under the limit (a compensated command resting 10 units past a loaded elbow) never trips.
    guards.reset()
    sag = reset.copy(); sag[2] -= 10.0
    assert all(guards.before_send(step, measured, _decision(sag), None) is None for step in range(40))


def test_runner_sends_the_measured_pose_and_stops_when_a_guard_trips():
    bench = _bench()
    start = physical_normalized_to_act(np.asarray(bench.reset_physical, dtype=np.float32))
    policy = FakePolicy(4, lambda current, k: current + np.float32(0.001) * (k + 1))

    class TripAt:
        def __init__(self, step):
            self.step, self.resets = step, 0

        def reset(self):
            self.resets += 1

        def before_send(self, step, current, decision, observation):
            return "workspace_height" if step == self.step else None

    backend = FakeBackend(start)
    guard = TripAt(5)
    result = run_episode(backend, policy, bench=bench, max_actions=40, guard=guard)
    assert result.aborted_reason == "guard:workspace_height" and result.actions == 6 and guard.resets == 1
    assert np.allclose(backend.sent[-1], act_to_physical_normalized(backend.decisions[-1].executed_act), atol=1e-4)
    assert np.allclose(backend.decisions[-1].executed_act, backend.decisions[-2].executed_act, atol=1e-6)   # held where it was
    # No guard: the loop is unchanged.
    assert run_episode(FakeBackend(start), FakePolicy(4, lambda c, k: c), bench=bench, max_actions=8).aborted_reason is None


def test_relax_reseeds_the_goal_at_the_present_pose_without_touching_torque():
    from unittest.mock import Mock
    from so_arm101_v2.contracts.coordinates import JOINT_NAMES
    from so_arm101_v2.physical.lerobot_backend import LeRobotBackend

    bench = _bench()
    robot = Mock()
    present = {name: float(v) for name, v in zip(JOINT_NAMES, [1.0, -30.0, 80.0, 60.0, 2.0, 10.0])}
    robot.bus.sync_read.return_value = present
    backend = LeRobotBackend(robot, Mock(), lens=bench.lens_model, resampler=lambda f: f)
    out = backend.relax()
    robot.bus.sync_write.assert_called_once_with("Goal_Position", present)
    robot.bus.disable_torque.assert_not_called()
    assert out.tolist() == pytest.approx(list(present.values()))


def test_runner_passes_every_policy_target_through_the_assist_before_the_gate():
    bench = _bench()
    start = physical_normalized_to_act(np.asarray(bench.reset_physical, dtype=np.float32))

    class Offset:
        def __init__(self):
            self.resets, self.seen = 0, []

        def reset(self):
            self.resets += 1

        def command(self, target, measured):
            self.seen.append(np.asarray(target).copy())
            out = np.asarray(target, np.float32).copy()
            out[0] += np.float32(0.01)
            return out

    assist = Offset()
    backend = FakeBackend(start)
    result = run_episode(backend, FakePolicy(4, lambda current, k: current.copy()), bench=bench, max_actions=6, assist=assist)
    assert assist.resets == 1 and len(assist.seen) == 6 and result.aborted_reason is None
    assert all(d.policy_act[0] == pytest.approx(s[0] + 0.01, abs=1e-6) for d, s in zip(backend.decisions, assist.seen))


# ---------------------------------------------------------------------------------------------------------------------
# The corrected scene (joint map measured_20261201_so101, 2026-12-01). Limits re-derived in notes/guard-limits-20261202.md.
CORRECTED_SCENE = REPOSITORY_ROOT / "simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml"
PROBE_COMMANDS = REPOSITORY_ROOT / "tests/data/servo_probe_20261201_run1_commands.csv"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


def _corrected():
    bench = scene_bench_config(CORRECTED_SCENE)
    assert bench.joint_map == "measured_20261201_so101"
    return bench


def test_corrected_scene_guards_pass_the_servo_probe_run_of_20261201():
    """Regression: physical/servo_probe_20261201/run_1 ran on the real arm through these guards on the corrected scene
    without a trip (640 steps: the survey move, a wiggle of every joint, the gripper). Its commands and readings."""
    import csv
    bench = _corrected()
    guards = EpisodeGuards(CORRECTED_SCENE, bench, survey_gate=False)            # as the probe runs: survey recorded, not enforced
    with PROBE_COMMANDS.open() as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 640
    for row in rows:
        measured = np.asarray([float(row[f"measured_act_{name}"]) for name in JOINTS], np.float32)
        sent = np.asarray([float(row[f"sent_physical_{name}"]) for name in JOINTS], np.float32)
        assert guards.before_send(int(row["step"]), measured, _decision(sent, held=bool(row["hold_reason"])), None) is None, guards.trip
    record = guards.record()
    assert record["trip"] is None and record["survey"]["pose_ok"]
    assert record["min_commanded_tip_height_m"] == pytest.approx(0.0524, abs=5e-4)       # the reset pose itself; run.json says 0.0524
    # The same readings through the map in use before 2026-12-01 looked 25 mm higher.
    old_scene = REPOSITORY_ROOT / "simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml"
    old = EpisodeGuards(old_scene, scene_bench_config(old_scene), survey_gate=False)
    first = np.asarray([float(rows[0][f"sent_physical_{name}"]) for name in JOINTS], np.float32)
    old.before_send(0, physical_normalized_to_act(first), _decision(first), None)
    assert old.min_tip_height_m - record["min_commanded_tip_height_m"] == pytest.approx(0.025, abs=0.002)


def test_the_probe_wiggles_stay_inside_the_corrected_joint_range_and_far_above_the_height_floor():
    from so_arm101_v2.physical.servo_probe import probe_offsets
    bench = _corrected()
    guards = EpisodeGuards(CORRECTED_SCENE, bench, survey_gate=False)
    offsets, segments = probe_offsets(bench)
    commands = np.asarray(bench.reset_physical, np.float64) + offsets
    assert np.all(np.abs(commands[:, :5]) <= 100.0) and commands[:, 1].min() >= bench.shoulder_floor
    qpos = np.asarray([bench.joint_map_object.act_to_mujoco(physical_normalized_to_act(c.astype(np.float32))) for c in commands], np.float64)
    assert np.all(qpos >= bench.mujoco_low - 1e-5) and np.all(qpos <= bench.mujoco_high + 1e-5)
    # The tightest joint is the wrist flex: the survey pose of this scene reads 83.8 units and the wiggle adds 7,
    # which the map in use before 2026-12-01 would have clipped at 76.9.
    assert commands[:, 3].max() == pytest.approx(90.8, abs=0.1)
    assert np.degrees(bench.mujoco_high[3] - qpos[:, 3].max()) == pytest.approx(3.5, abs=0.2)
    measured = physical_normalized_to_act(np.asarray(bench.reset_physical, np.float32))
    for step, command in enumerate(commands):
        assert guards.before_send(step, measured, _decision(command), None) in (None,) or guards.trip["reason"].startswith("stall")
        guards._errors.clear()                                                    # the arm is not simulated here: no stall check
    wiggles = slice(segments[1]["start"], len(commands))
    tips = np.asarray([guards.kinematics.jaw(q)[1] for q in qpos])
    assert tips[wiggles].min() > 0.09 and tips.min() == pytest.approx(0.0515, abs=1e-3)


def test_corrected_scene_guards_stop_the_table_press_of_20261004_and_an_arm_swung_out_of_the_workspace():
    bench = _corrected()
    guards = EpisodeGuards(CORRECTED_SCENE, bench)
    measured = physical_normalized_to_act(np.asarray(bench.reset_physical, np.float32))
    # Commands of physical/episode_20_20261004_pi05 (servo units are the same whatever the map): step 141, where the
    # corrected geometry first puts the jaw tips under the floor; step 240, the first press; step 427, the lowest.
    for sent, tip_mm in (([58.81, -27.84, 60.31, 71.32, 30.94, 46.89], 20.6), ([60.4, -24.05, 76.05, 55.06, 35.45, 33.03], -16.1),
                         ([64.9, -21.15, 82.1, 60.29, 37.47, 44.13], -20.2)):
        guards.reset()
        assert guards.before_send(1, measured, _decision(np.asarray(sent, np.float32)), None) == "workspace_height"
        assert guards.trip["detail"]["tip_height_m"] * 1000 == pytest.approx(tip_mm, abs=1.5)
    # The reset pose swung to the end of the pan range (100 units, 80 degrees), jaws high: outside the box, beside the
    # base. (At 80 units, 64 degrees, the jaw midpoint is still 6 mm inside the box's near edge.)
    swung = np.asarray(bench.reset_physical, np.float32).copy(); swung[0] = 100.0
    guards.reset()
    assert guards.before_send(1, measured, _decision(swung), None) == "workspace_xy"
    assert guards.trip["detail"]["tip_height_m"] > 0.05
    # The reset and survey poses of the scene are inside.
    guards.reset()
    viewing = act_to_physical_normalized(bench.joint_map_object.mujoco_to_act(np.asarray(bench.viewing_qpos, np.float32)))
    assert guards.before_send(1, measured, _decision(np.asarray(bench.reset_physical, np.float32)), None) is None
    assert guards.before_send(2, measured, _decision(viewing), None) is None


def test_the_teacher_on_the_corrected_scene_stays_inside_the_guards_at_its_lowest_and_farthest_placements():
    """The limits were re-derived on 2026-12-02 from 2400 drawn placements (tools/guard_limits_scan.py). Two of them
    here: the square where the teacher's commanded jaw tip came lowest (26.4 mm in the scan) and the farthest one."""
    from so_arm101_v2.contracts.pick_place import PickPlaceEvaluationState, evaluate_pick_place_step, load_pick_place_contract
    from so_arm101_v2.simulation.adapter import MujocoTaskAdapter
    from so_arm101_v2.simulation.bench import bench_suite
    from so_arm101_v2.simulation.privileged import PrivilegedStagedController

    bench = _corrected()
    limits = GuardLimits()
    assert (limits.min_tip_height_m, limits.workspace_side_margin_m, limits.workspace_near_margin_m, limits.workspace_far_margin_m) == (0.022, 0.06, 0.035, 0.0)
    guards = EpisodeGuards(CORRECTED_SCENE, bench)
    assert guards.box == pytest.approx((-0.2378, 0.2378, 0.0804, 0.3694), abs=1e-3) and guards.record()["joint_map"] == "measured_20261201_so101"
    contract = load_pick_place_contract("bench_pick_replace_v1", bench_config=bench)
    lowest = []
    # (square centre, yaw in degrees, cube offset on the square): draws 1887 and 18 of the scan (seed 20261202).
    for centre, yaw_deg, offset in (((0.068624, 0.335235), -9.3756, (-0.000999, -0.009863)), ((0.017501, 0.343847), 23.6445, (-0.007378, -0.002154))):
        scenario = bench_suite(bench, [offset], label="guard_test", repeats=1, square_centers=[centre], square_yaws=[float(np.deg2rad(yaw_deg))]).scenarios[0]
        adapter = MujocoTaskAdapter(CORRECTED_SCENE)
        try:
            adapter.reset(scenario)
            controller = PrivilegedStagedController()
            controller.reset(adapter)
            guards.reset()
            state = PickPlaceEvaluationState()
            for step in range(contract.max_actions):
                measured = adapter.current_act()
                command = adapter.apply_policy_command(controller.predict(None, measured, adapter))
                sent = act_to_physical_normalized(command.executed_act)
                assert guards.before_send(step, measured, _decision(sent), None) is None, (centre, step, guards.trip)
                adapter.advance_control_period()
                measurement, _ = adapter.pick_place_measurement(command)
                state, result = evaluate_pick_place_step(contract, measurement, state)
                assert not result.invalidated
                if result.terminated or result.truncated:
                    break
            assert result.success and guards.survey["pose_ok"]
            lowest.append(guards.min_tip_height_m)
        finally:
            adapter.close()
    assert lowest[0] == pytest.approx(0.0264, abs=5e-4)                                 # 4.4 mm above the floor of 22 mm
    assert min(lowest) > limits.min_tip_height_m + 0.004
