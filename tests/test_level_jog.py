"""The gated jog tools (tools/level_jog.py, tools/level_server.py, tools/level_check.py) plan in TRUE geometry.

No serial port: only the planning path (``--from-rest``), the gate, the clearance check and the read-out arithmetic.
Since 2026-12-02 these use the corrected joint map ``measured_20261201_so101``; the level check's own readings and
summary stay on the map it measured (``measured_20260908b_so101``).
"""
from __future__ import annotations

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from conftest import REPOSITORY_ROOT
from so_arm101_v2.contracts.bench import scene_bench_config
from so_arm101_v2.contracts.joint_map import load_joint_map
from so_arm101_v2.contracts.physical import act_to_physical_normalized, load_physical_calibration, physical_normalized_to_act

sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))
import level_check as LC  # noqa: E402
import level_jog as J  # noqa: E402
import level_server as S  # noqa: E402

MODELS = REPOSITORY_ROOT / "simulation_code/model"
CORRECTED_SCENE = MODELS / "bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml"
OLD_SCENE = MODELS / "bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml"
ARGS = SimpleNamespace(from_rest=True, port="/dev/null")


@pytest.fixture(autouse=True)
def _scratch_state(tmp_path, monkeypatch):
    """Never read or write the real jog state and log, and keep the default lead (main() mutates the module for --strong)."""
    monkeypatch.setattr(J, "STATE", tmp_path / "jog_state.json")
    monkeypatch.setattr(J, "LOG", tmp_path / "jog_log.jsonl")
    monkeypatch.setattr(LC, "OUT", tmp_path)
    monkeypatch.setattr(J, "LEAD_CAP", 19.5)
    monkeypatch.setattr(J, "RELATIVE", 20.0)


def _independent_lowest(physical) -> float:
    """Lowest mesh vertex of the moving links at servo readings: the corrected scene's own model and joint map."""
    import mujoco
    bench = scene_bench_config(CORRECTED_SCENE)
    assert bench.joint_map == "measured_20261201_so101"
    model = mujoco.MjModel.from_xml_path(str(CORRECTED_SCENE))
    data = mujoco.MjData(model)
    qpos = bench.joint_map_object.act_to_mujoco(physical_normalized_to_act(np.asarray(physical, np.float32)))
    for name, value in zip(("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"), qpos):
        data.qpos[model.joint(name).qposadr[0]] = float(value)
    mujoco.mj_forward(model, data)
    low = np.inf
    for g in range(model.ngeom):
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and model.body(model.geom_bodyid[g]).name in J.MOVING_BODIES:
            mesh = model.geom_dataid[g]
            vertices = model.mesh_vert[model.mesh_vertadr[mesh]:model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
            low = min(low, float((vertices @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g])[:, 2].min()))
    return low


def test_the_tools_use_the_corrected_map_and_the_level_check_keeps_the_one_it_measured():
    assert J.TRUE_MAP == LC.TRUE_MAP == "measured_20261201_so101" and J.jm().name == J.TRUE_MAP
    assert LC.JOINT_MAP == "measured_20260908b_so101"
    parser_default = {}
    for command in (["read", "--link", "wrist", "--step", "x"], ["summary"]):
        import argparse
        captured = {}
        original = argparse.ArgumentParser.parse_args

        def capture(self, argv=None, namespace=None, _o=original, _c=captured):
            _c["args"] = _o(self, argv, namespace)
            raise SystemExit(0)

        argparse.ArgumentParser.parse_args = capture
        try:
            with pytest.raises(SystemExit):
                LC.main(command)
        finally:
            argparse.ArgumentParser.parse_args = original
        parser_default[command[0]] = captured["args"].joint_map
    assert parser_default == dict(read=LC.JOINT_MAP, summary=LC.JOINT_MAP)


@pytest.mark.parametrize("step", sorted(J.POSES))
def test_every_named_pose_plans_from_rest_and_its_clearance_is_the_true_height(step):
    planned = J.do_move(ARGS, J.POSES[step], step, send_it=False)["planned"]
    assert planned["joint_map"] == "measured_20261201_so101" and planned["ramp"]["steps"] > 0
    clearance = planned["clearance"]
    assert clearance["ok"]
    # The reported end height is the lowest point of the moving links in the corrected scene (the shared function adds
    # the collision primitives to the mesh vertices, so it can only be equal or lower, by up to 6 mm where a collision box stands proud of the printed shape).
    independent = _independent_lowest(planned["target_physical"])
    assert independent - 0.008 <= clearance["end_m"] <= independent + 1e-4
    if step == "rest":
        assert clearance["rule"] == "end_at_rest"
    else:
        assert clearance["end_m"] >= J.MIN_CLEAR_M
    # Every commanded reading is one the servos have, above the shoulder floor.
    target = np.asarray(planned["target_physical"])
    assert np.all(np.abs(target[:5]) <= 100.0) and target[1] >= J.SHOULDER_FLOOR


def test_level_poses_are_level_in_true_geometry():
    mj, m, d = LC.model()

    def tilt(step, link):
        return LC.residual(LC.link_pitch_deg(mj, m, d, np.radians([0.0, *J.POSES[step], -92.0, 4.0]))[link])

    assert abs(tilt("u1", "upper_arm")) < 0.01                                   # upper arm flat forward
    assert abs(tilt("f1", "lower_arm")) < 0.01 and abs(tilt("f2", "lower_arm")) < 0.01
    assert all(abs(tilt(step, "wrist")) < 0.01 for step in ("w1", "w2", "w3"))
    # The same servo readings read through the map the level check measured are off by the errors it found.
    physical = J.physical_from_qpos(np.radians([0.0, *J.POSES["f2"], -92.0, 4.0]))
    believed = np.degrees(J.qpos_from_physical(physical, LC.JOINT_MAP))[1:4]
    assert believed == pytest.approx([-9.67, -8.35, 17.45], abs=0.03)


def test_the_two_survey_poses_and_the_rest_pose_are_the_servo_readings_they_stand_for():
    old = load_joint_map(LC.JOINT_MAP)

    def readings(joint_map, qpos):
        return np.asarray(act_to_physical_normalized(joint_map.mujoco_to_act(np.asarray(qpos, np.float32))), dtype=np.float64)

    # November's survey pose = the old scene's viewing pose, as servo readings; the ruler found the gripper 75 mm up.
    november = readings(old, scene_bench_config(OLD_SCENE).viewing_qpos)[1:4]
    assert np.asarray(J.SURVEY_NOV_PHYSICAL) == pytest.approx(november, abs=0.06)
    planned = J.do_move(ARGS, J.POSES["survey"], "survey", send_it=False)["planned"]
    assert np.asarray(planned["target_physical"])[1:4] == pytest.approx(J.SURVEY_NOV_PHYSICAL, abs=0.02)
    assert planned["clearance"]["end_m"] == pytest.approx(0.075, abs=0.003)
    assert J.min_clearance(*LC.model(), np.asarray(scene_bench_config(OLD_SCENE).viewing_qpos, dtype=np.float64)) == pytest.approx(0.103, abs=0.003)   # what the old map believed
    # The designed survey pose of the corrected scene.
    corrected = scene_bench_config(CORRECTED_SCENE)
    assert np.radians(J.POSES["survey_m1201"]) == pytest.approx(np.asarray(corrected.viewing_qpos)[1:4], abs=2e-4)
    # The rest pose is the readings the arm was parked at on 2026-12-01 (-84, 83, 67 degrees of the old map).
    assert np.asarray(J.REST_PHYSICAL) == pytest.approx(readings(old, np.radians([0.0, -84.0, 83.0, 67.0, -92.0, 4.0]))[1:4], abs=0.02)
    assert np.asarray(J.REST_START_PHYSICAL)[1:4] == pytest.approx(
        np.minimum(readings(old, np.radians([0.0, -84.5, 83.6, 67.9, -92.0, 4.0]))[1:4], 100.0), abs=0.02)


def test_the_corrected_scene_survey_pose_passes_the_gate_that_the_old_map_refused(monkeypatch):
    calibration = load_physical_calibration()
    start = np.asarray(J.REST_START_PHYSICAL, dtype=np.float64)
    target, _ = J.target_for(J.POSES["survey_m1201"], start)
    assert target[3] == pytest.approx(83.8, abs=0.1)                             # the wrist-flex reading refused on 2026-12-01
    assert J.simulate(start, target, calibration)["steps"] > 0
    monkeypatch.setattr(J, "TRUE_MAP", LC.JOINT_MAP)                             # the gate as it was: the old map's limits
    with pytest.raises(J.Refused, match="mujoco_clip:wrist_flex"):
        J.simulate(start, target, calibration)


def test_a_pose_that_drives_the_gripper_below_the_table_is_refused():
    with pytest.raises(J.Refused, match="mm of the table"):
        J.do_move(ARGS, (30.0, 60.0, 0.0), "reach_down", send_it=False)           # forearm pointing down past the table
    assert "refused" in json.loads(J.LOG.read_text().splitlines()[-1])
    # A pose 4 mm above the table is too low as well (limit 30 mm).
    low = J.path_clearance(J.qpos_from_physical(J.REST_START_PHYSICAL), np.radians([0.0, -50.0, 70.0, 60.0, -92.0, 4.0]))
    assert 0.0 < low["end_m"] < J.MIN_CLEAR_M and not low["ok"]


def test_the_rest_rule_applies_only_to_parking_at_the_rest_pose():
    rest_qpos = J.qpos_from_physical(np.asarray([0.49, *J.REST_PHYSICAL, -0.63, 12.73]))
    survey_qpos = np.radians([0.0, *J.POSES["survey"], -92.0, 4.0])
    assert J.min_clearance(*LC.model(), rest_qpos) < 0.0                         # the kinematics put the parked arm below the table
    # Parking from the survey pose: allowed, the path is lowest at its end.
    assert J.clearance_for(survey_qpos, rest_qpos, "rest", J.POSES["rest"])["ok"]
    # The same end under any other label is checked against the table and refused.
    assert not J.clearance_for(survey_qpos, rest_qpos, "survey jog elbow_flex", J.POSES["rest"])["ok"]
    # The label alone is not enough: "rest" with another pose is checked against the table.
    below = np.radians([0.0, 30.0, 60.0, 0.0, -92.0, 4.0])
    assert not J.clearance_for(survey_qpos, below, "rest", (30.0, 60.0, 0.0))["ok"]
    # A parking path that dips below the rest pose on the way is refused.
    dipping = J.path_clearance(below, rest_qpos, end_at_rest=True)
    assert dipping["start_m"] < dipping["end_m"] - 0.002 and dipping["ok"]       # starting lower is leaving low, allowed
    through = J.path_clearance(np.radians([0.0, 90.0, 60.0, 0.0, -92.0, 4.0]), rest_qpos, end_at_rest=True)
    assert (through["lowest_m"] < min(through["start_m"], through["end_m"]) - 0.002) == (not through["ok"])


def test_a_goal_saved_under_the_old_map_is_converted_to_true_degrees():
    fixed = [0.49, -90.84, 91.26, 43.64, -1.2, 13.53]
    J.STATE.write_text(json.dumps(dict(fixed_physical=fixed, goal_pitch_deg=[-84.0, 83.0, 67.0], label="rest", at=0.0)))   # as written on 2026-12-01
    state = J.load_state()
    assert state["joint_map"] == J.TRUE_MAP and state["converted_from"] == LC.JOINT_MAP
    assert state["goal_pitch_deg"] == pytest.approx([-84.0 + 9.67, 83.0 + 8.35, 67.0 - 17.45], abs=0.03)
    assert state["goal_pitch_deg"] == pytest.approx(J.POSES["rest"], abs=0.02)
    J.write_state(fixed, J.POSES["home"], "home")
    again = J.load_state()
    assert again["goal_pitch_deg"] == pytest.approx(J.POSES["home"]) and "converted_from" not in again


def test_the_server_reports_true_tilts_and_keeps_the_old_map_tilt_under_its_own_name():
    server = S.Server.__new__(S.Server)                                           # no port: only the read-out arithmetic
    physical = J.physical_from_qpos(np.radians([0.0, *J.POSES["u1"], -92.0, 4.0]))
    snapshot = dict(physical=physical, qpos=np.degrees(J.qpos_from_physical(physical)),
                    old_map_qpos=np.degrees(J.qpos_from_physical(physical, LC.JOINT_MAP)), torque=True, shoulder_load=100, hottest=30)
    brief = server.brief(snapshot)
    assert brief["joint_map"] == J.TRUE_MAP
    assert LC.residual(brief["tilt_upper"]) == pytest.approx(0.0, abs=0.02)       # the upper arm is level and reads level
    assert LC.residual(brief["old_map_tilt_upper"]) == pytest.approx(9.67, abs=0.03)
    assert brief["old_map_tilt_forearm"] - brief["tilt_forearm"] == pytest.approx(18.02, abs=0.03)
    assert brief["old_map_tilt_wrist"] - brief["tilt_wrist"] == pytest.approx(0.57, abs=0.03)


def test_a_recorded_reading_can_be_recomputed_under_the_corrected_map():
    mj, m, d = LC.model()
    # The reading of step u1 on 2026-12-01 (reading_u1_2026-12-01T152101.json): believed tilt 9.67 with the link level.
    physical = J.physical_from_qpos(np.radians([0.0, 90.0, -88.0, -70.0, -92.0, 4.0]))
    old_pitch = LC.link_pitch_deg(mj, m, d, LC.qpos_under(LC.JOINT_MAP, physical))
    reading = dict(step="u1", link="upper_arm", joint_map=LC.JOINT_MAP, physical_normalized=[float(v) for v in physical],
                   believed_tilt_deg=round(LC.residual(old_pitch["upper_arm"]), 3))
    assert reading["believed_tilt_deg"] == pytest.approx(9.67, abs=0.03)
    assert LC.under_map(reading, LC.JOINT_MAP, mj, m, d) is reading                # the record itself is never rewritten
    true = LC.under_map(reading, LC.TRUE_MAP, mj, m, d)
    assert true["believed_tilt_deg"] == pytest.approx(0.0, abs=0.02) and true["recomputed_from"] == LC.JOINT_MAP
