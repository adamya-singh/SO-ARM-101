"""The measured physical-to-MuJoCo joint map and its relationship to the legacy affine map."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from so_arm101_v2.contracts import act_to_mujoco_qpos, mujoco_qpos_to_act
from so_arm101_v2.contracts.coordinates import JOINT_NAMES, _MENAGERIE_MECHANICAL_HIGH, _MENAGERIE_MECHANICAL_LOW
from so_arm101_v2.contracts.joint_map import LEGACY_JOINT_MAP, load_joint_map
from so_arm101_v2.contracts.physical import load_physical_calibration, physical_normalized_to_act
from so_arm101_v2.data.resources import read_resource_bytes

MEASURED_RESOURCE_SHA256 = "6afc2d93235394f8fa27f8a188dbf1066d81cec1d18ee0788dc44f4c51e4d8be"  # measured_20260907 (hand-held zeros)
CORRECTED_RESOURCE_SHA256 = "5baf717937142bc45ea86fb3914f739a66fd6266db50dec23e4ff79650d82bb2"  # measured_20260908 (board-only zeros)
ANCHORED_RESOURCE_SHA256 = "27a9958bebd39c8686494a5b7ace02bb79a92011202ec9a873ccd00bd02f6279"  # measured_20260908b (photo-anchored zeros, the default)
# Read-only encoder readings of 2026-09-07 (artifacts/.../joint_references/).
ZERO_REFERENCE_NORMALIZED = [0.49315068493149283, -5.782918149466184, 5.13513513513513, 2.40279598077764, 52.03907203907204, 6.83526999316473]
REST_JAWS_HORIZONTAL_NORMALIZED = [0.38356164383561975, -92.08185053380782, 100.0, 43.7308868501529, -3.2478632478632505, 12.918660287081341]


def test_measured_resource_is_pinned_and_matches_the_calibration():
    assert hashlib.sha256(read_resource_bytes("physical_joint_map_20260907.json")).hexdigest() == MEASURED_RESOURCE_SHA256
    resource = json.loads(read_resource_bytes("physical_joint_map_20260907.json"))
    calibration = {j.name: j for j in load_physical_calibration().joints}
    for name, joint in resource["joints"].items():
        assert (joint["range_min"], joint["range_max"], joint["drive_mode"]) == (calibration[name].range_min, calibration[name].range_max, calibration[name].drive_mode)
    assert resource["ticks_per_turn"] == 4096 and load_joint_map("measured_20260907").resource_sha256 == MEASURED_RESOURCE_SHA256


def test_hand_held_zero_reference_maps_to_the_model_zero_pose():
    q = load_joint_map("measured_20260907").act_to_mujoco(physical_normalized_to_act(ZERO_REFERENCE_NORMALIZED))
    assert np.allclose(np.degrees(q[:5]), 0.0, atol=0.05)


def test_rest_pose_is_upper_arm_up_forearm_forward_jaws_horizontal():
    q = np.degrees(load_joint_map("measured_20260907").act_to_mujoco(physical_normalized_to_act(REST_JAWS_HORIZONTAL_NORMALIZED)))
    assert np.allclose(q[:5], [0.1, -85.3, 92.5, 41.6, -99.5], atol=0.1)
    legacy = np.degrees(LEGACY_JOINT_MAP.act_to_mujoco(physical_normalized_to_act(REST_JAWS_HORIZONTAL_NORMALIZED)))
    # The legacy map put three joints roughly a quarter turn away.
    assert abs(legacy[1] - q[1]) > 80 and abs(legacy[2] - q[2]) > 80 and abs(legacy[4] - q[4]) > 80


def test_scale_is_exactly_the_encoder_resolution():
    measured = load_joint_map("measured_20260907"); calibration = {j.name: j for j in load_physical_calibration().joints}
    for i, name in enumerate(JOINT_NAMES[:5]):
        span_ticks = calibration[name].range_max - calibration[name].range_min
        a = np.zeros(6); b = np.zeros(6); a[i] = -50; b[i] = 50  # normalized units
        delta = abs(float(measured.act_to_mujoco(physical_normalized_to_act(b))[i] - measured.act_to_mujoco(physical_normalized_to_act(a))[i]))
        assert delta == pytest.approx(0.5 * span_ticks * 2 * np.pi / 4096, rel=1e-6)


def test_round_trip_and_gripper_channel_shared_with_legacy():
    measured = load_joint_map()
    act = physical_normalized_to_act([12.3, -45.6, 78.9, -3.2, 50.1, 33.3])
    assert np.allclose(measured.mujoco_to_act(measured.act_to_mujoco(act)), act, atol=1e-6)
    assert measured.act_to_mujoco(act)[5] == LEGACY_JOINT_MAP.act_to_mujoco(act)[5]
    batch = np.stack([act, act * 0.5])
    assert measured.act_to_mujoco(batch).shape == (2, 6) and measured.act_to_mujoco(batch).dtype == np.float32


def test_legacy_map_is_bit_identical_to_the_module_functions():
    act = physical_normalized_to_act([12.3, -45.6, 78.9, -3.2, 50.1, 33.3])
    assert np.array_equal(LEGACY_JOINT_MAP.act_to_mujoco(act), act_to_mujoco_qpos(act))
    assert np.array_equal(LEGACY_JOINT_MAP.mujoco_to_act(act_to_mujoco_qpos(act)), mujoco_qpos_to_act(act_to_mujoco_qpos(act)))
    assert LEGACY_JOINT_MAP.legacy and not load_joint_map().legacy


def test_measured_bounds_are_physical_range_within_mechanical_limits():
    measured = load_joint_map("measured_20260907")
    assert np.all(measured.mujoco_low >= _MENAGERIE_MECHANICAL_LOW - 1e-6) and np.all(measured.mujoco_high <= _MENAGERIE_MECHANICAL_HIGH + 1e-6)
    # The physical elbow cannot fold past its calibrated maximum, which is the gravity-rest pose.
    assert np.degrees(measured.mujoco_high[2]) == pytest.approx(92.5, abs=0.1)
    with pytest.raises(ValueError, match="unknown joint map"):
        load_joint_map("made_up")


def test_board_only_map_is_kept_and_differs_from_the_hand_held_map_in_three_zeros():
    assert hashlib.sha256(read_resource_bytes("physical_joint_map_20260908.json")).hexdigest() == CORRECTED_RESOURCE_SHA256
    board_only = load_joint_map("measured_20260908"); hand_held = load_joint_map("measured_20260907")
    act = physical_normalized_to_act(REST_JAWS_HORIZONTAL_NORMALIZED)
    assert np.allclose(np.degrees(board_only.act_to_mujoco(act) - hand_held.act_to_mujoco(act)), [0.0, -72.25, 60.0, 20.0, 0.0, 0.0], atol=0.1)


def test_photo_anchored_map_is_default_with_flat_bars_at_rest():
    """measured_20260908b: the shoulder/elbow pair anchored by the side photo of the rest pose (both printed bars horizontal)."""
    assert hashlib.sha256(read_resource_bytes("physical_joint_map_20260908b.json")).hexdigest() == ANCHORED_RESOURCE_SHA256
    anchored = load_joint_map(); assert anchored.name == "measured_20260908b"
    hand_held = load_joint_map("measured_20260907"); act = physical_normalized_to_act(REST_JAWS_HORIZONTAL_NORMALIZED)
    assert np.allclose(np.degrees(anchored.act_to_mujoco(act) - hand_held.act_to_mujoco(act)), [0.0, -93.25, 81.0, 20.0, 0.0, 0.0], atol=0.1)
    rest = np.degrees(anchored.act_to_mujoco(act))
    assert np.allclose(rest[:5], [0.1, -178.6, 173.5, 61.6, -99.5], atol=0.15)  # upper arm flat backward, forearm flat forward, gripper down
    a = physical_normalized_to_act([0, -50, 0, 0, 0, 0]); b = physical_normalized_to_act([0, 50, 0, 0, 0, 0])
    assert anchored.act_to_mujoco(b)[1] - anchored.act_to_mujoco(a)[1] == pytest.approx(hand_held.act_to_mujoco(b)[1] - hand_held.act_to_mujoco(a)[1], rel=1e-6)


def test_level_check_map_moves_three_zeros_and_levels_the_recorded_readings():
    """Experiment 70 (2026-12-01): measured_20261201_so101 is 08b_so101 with lift, elbow and wrist-flex zeros moved."""
    import subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    assert subprocess.run([sys.executable, str(root / "tools/derive_joint_map_level_check.py"), "--check"], capture_output=True).returncode == 0
    old, new = load_joint_map("measured_20260908b_so101"), load_joint_map("measured_20261201_so101")
    act = physical_normalized_to_act([5.0, 20.0, -30.0, 10.0, 0.0, 10.0])
    delta = np.degrees(new.act_to_mujoco(act).astype(np.float64) - old.act_to_mujoco(act).astype(np.float64))
    np.testing.assert_allclose(delta, [0.0, 9.668, 8.3495, -17.446, 0.0, 0.0], atol=2e-3)
    np.testing.assert_allclose(new.mujoco_to_act(new.act_to_mujoco(act)), act, atol=1e-5)
    # Each recorded reading (servo units when the link was level) has a link tilt of about zero under the new map:
    # tilt = -(sum of the pitch joints before the link), taken to the nearest quarter turn.
    readings = {"upper_arm": ([-99.34, 78.83, -72.43, -87.59, -0.76, 8.41], 1), "lower_arm": ([-99.34, -33.54, 27.12, -17.61, -0.76, 8.41], 2),
                "wrist": ([-99.34, 8.27, -12.43, -3.01, -0.76, 8.41], 3)}      # u1, f1, w1 of 2026-12-01
    for link, (physical, joints) in readings.items():
        q = np.degrees(new.act_to_mujoco(physical_normalized_to_act(physical)).astype(np.float64))
        tilt = (-q[1:1 + joints].sum() + 45.0) % 90.0 - 45.0
        assert abs(tilt) < 1.5, (link, tilt)
