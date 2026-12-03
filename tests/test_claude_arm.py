"""tools/claude_arm.py (journal experiment 78) on the corrected geometry: kinematics, IK, the height floor, the dry run.

No serial port: the arm is replaced by a fake that only reports a pose.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

from conftest import REPOSITORY_ROOT

sys.path.insert(0, str(REPOSITORY_ROOT / "tools"))
import claude_arm as CA  # noqa: E402

SURVEY_NOV = np.array([0.49, -67.68, 56.04, 66.39, -1.2, 13.53])      # servo readings of November's survey pose


@pytest.fixture(scope="module")
def kin():
    return CA.Kinematics()


def test_it_uses_the_corrected_map_on_the_so101_model(kin):
    assert kin.jm.name == "measured_20261201_so101" and kin.bench.joint_map == "measured_20261201_so101"
    assert kin.arm_profile.detector_suffix == "+so101_menagerie"
    # The ruler of 2026-12-01: the lowest point of the gripper at November's survey pose is about 75 mm above the table.
    frame = kin.frame(SURVEY_NOV)
    assert frame["lowest_jaw_mm"] == pytest.approx(75.0, abs=3.0) and frame["joint_map"] == "measured_20261201_so101"
    assert frame["lowest_arm_mm"] <= frame["lowest_jaw_mm"]


def test_a_scene_on_another_map_is_refused(monkeypatch):
    monkeypatch.setattr(CA, "SCENE", REPOSITORY_ROOT / "simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30/scene_bench_pick_replace_v1.xml")
    with pytest.raises(RuntimeError, match="not measured_20261201_so101"):
        CA.Kinematics()


def test_ik_reaches_the_asked_point_in_true_geometry(kin):
    seed = kin.physical(np.asarray(kin.bench.viewing_qpos))
    for target in ((0.0, 280.0, 60.0), (100.0, 200.0, 40.0), (-120.0, 240.0, 30.0)):
        physical = kin.ik(np.array(target) / 1000, 0.0, 5.0, seed, 50.0)
        frame = kin.frame(physical)
        assert np.asarray(frame["pocket_mm"]) == pytest.approx(target, abs=1.5)
        assert CA.check_target(kin, physical, False) is None


def test_the_height_floor_is_on_the_true_lowest_point_of_the_jaws(kin):
    seed = kin.physical(np.asarray(kin.bench.viewing_qpos))
    # The grasp point at the centre height of a 20 mm cube on the 1 mm square (11 mm): the jaws reach to about 4 mm.
    grasp = kin.ik(np.array([0.0, 280.0, 13.0]) / 1000, 0.0, 5.0, seed, 50.0)
    low = kin.lowest_jaw(grasp)
    assert 0.004 < low < 0.009 and CA.check_target(kin, grasp, False) is None
    # 6 mm lower the jaws would be at the table: refused, allowed with --allow-low; lower still, never.
    lower = kin.ik(np.array([0.0, 280.0, 7.0]) / 1000, 0.0, 5.0, seed, 50.0)
    assert -0.001 <= kin.lowest_jaw(lower) < 0.004
    assert "floor" in CA.check_target(kin, lower, False) and CA.check_target(kin, lower, True) is None
    under = kin.ik(np.array([0.0, 280.0, 3.0]) / 1000, 0.0, 5.0, seed, 50.0)
    assert kin.lowest_jaw(under) < -0.001 and "floor" in CA.check_target(kin, under, True)
    # The same servo readings through the map this tool used to trust (September's) are 30 mm and more higher.
    from so_arm101_v2.contracts.joint_map import load_joint_map
    from so_arm101_v2.contracts.physical import physical_normalized_to_act
    from so_arm101_v2.physical.clearance import JAW_BODIES, lowest_point_m
    kin.set(np.asarray(load_joint_map("measured_20260908b_so101").act_to_mujoco(physical_normalized_to_act(grasp.astype(np.float32))), dtype=np.float64))
    assert lowest_point_m(kin.mj, kin.model, kin.data, JAW_BODIES) - low > 0.030
    # The shoulder floor and the servo range still come first.
    below = grasp.copy(); below[1] = -93.0
    assert "below floor" in CA.check_target(kin, below, True)


def test_the_dry_run_keeps_its_interface_and_sends_nothing(monkeypatch, capsys):
    class Bus:
        def __init__(self):
            self.writes = []

        def sync_read(self, register, normalize=True):
            return {name: 1 for name in CA.JOINT_NAMES}

        def sync_write(self, *args, **kwargs):
            self.writes.append(args)

        def enable_torque(self):
            self.writes.append("torque")

    robot = type("Robot", (), {})()
    robot.bus = Bus()
    monkeypatch.setattr(CA, "connect", lambda: robot)
    monkeypatch.setattr(CA, "disconnect", lambda r: None)
    monkeypatch.setattr(CA, "present", lambda r: SURVEY_NOV.copy())
    monkeypatch.setattr(CA, "log", lambda record: pytest.fail("a dry run must not log a move"))
    assert CA.main(["goto", "0", "280", "60", "--pitch", "5", "--grip", "50", "--dry"]) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["check"] == "ok" and plan["cmd"] == "goto" and plan["target"][5] == 50.0
    assert np.asarray(plan["target_frame"]["pocket_mm"]) == pytest.approx([0.0, 280.0, 60.0], abs=1.5)
    assert CA.main(["joints", "--delta", "shoulder_lift=50", "elbow_flex=20", "--dry"]) == 0   # the arm swung down onto the table
    assert "floor" in json.loads(capsys.readouterr().out)["check"]
    assert CA.main(["fk"]) == 0
    assert json.loads(capsys.readouterr().out)["lowest_jaw_mm"] == pytest.approx(75.0, abs=3.0)
    assert robot.bus.writes == []
