"""The wrist-camera fit recovers a known answer on the SO-101 scene (2026-12-02).

Checkerboard views are RENDERED by the simulator (software renderer, no GPU) with the camera moved and turned on its
mount and with the arm's pan and roll zeros off, then detected and fitted as real pictures are. The fit starts from
the scene's stored camera, which is the wrong one.
"""
from __future__ import annotations
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("GALLIUM_DRIVER", "llvmpipe")          # Mesa's software rasteriser: these few frames never touch the GPU
os.environ.setdefault("LIBGL_ALWAYS_SOFTWARE", "1")

from so_arm101_v2.physical import camera_fit as F

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml"
BOARD_JSON = ROOT / "tests/data/checkerboard_iphone15plus_v3_7x14.json"

TRUE_SHIFT_M = np.array([0.006, -0.004, 0.005])              # the camera moved on its mount
TRUE_TURN = np.radians([2.0, -3.0, 4.0])                     # and turned
TRUE_PAN = np.radians(1.5)                                   # the arm's real pan is this much more than its reading
TRUE_ROLL = np.radians(2.0)


def _poses(kin, K, board, cam, board_poses, rng, count):
    from so_arm101_v2.contracts.bench import scene_bench_config
    base = np.asarray(scene_bench_config(SCENE).viewing_qpos, dtype=np.float64)
    chosen = []
    for _ in range(4000):
        q = base + np.concatenate([rng.uniform(-0.35, 0.35, 1), rng.uniform(-0.25, 0.35, 3), rng.uniform(-0.6, 0.6, 1), [0.0]])
        b = len(chosen) % len(board_poses)
        if F.board_view(kin, K, np.zeros(5), board, q, *cam, board_poses[b], margin=80, jaw_box=(500, 1450, 600, 1080)) is not None:
            chosen.append((q, b))
            if len(chosen) == count:
                break
    return chosen


@pytest.fixture(scope="module")
def rendered():
    import mujoco
    try:
        board = F.load_board(BOARD_JSON)
        kin = F.Kinematics(SCENE)
        truth_boards = [F.flat_board_pose(board, (0.015, 0.275), 82.0, 0.0085), F.flat_board_pose(board, (-0.06, 0.24), 20.0, 0.0085)]
        # one scene per placement: the phone is in one place at a time
        models = [F.synthetic_model(SCENE, board, BOARD_JSON.with_suffix(".png"), [pose]) for pose in truth_boards]
        K = models[0][1]
        renderers = [mujoco.Renderer(model, 1080, 1920) for model, _ in models]
    except Exception as error:                                # no GL on this machine
        pytest.skip(f"cannot render: {error}")
    cam0 = kin.scene_camera
    true_cam = (cam0[0] + TRUE_SHIFT_M, cam0[1] @ F.rotvec_to_matrix(TRUE_TURN))
    for model, _ in models:
        cid = model.camera("wrist_camera").id
        model.cam_pos[cid] = true_cam[0]
        model.cam_quat[cid] = F.matrix_to_quat(true_cam[1])
    rng = np.random.default_rng(7)
    views = []
    # The arm's readings are ``q``; the arm really stands at q + (pan, roll) zero errors, and that is what is rendered.
    for q, b in _poses(kin, K, board, true_cam, truth_boards, rng, 28):
        actual = q.copy(); actual[0] += TRUE_PAN; actual[4] += TRUE_ROLL
        corners = F.detect_board(F.render_gray(models[b][0], actual, renderer=renderers[b]), board)
        if corners is not None:
            views.append(F.View(label=f"v{len(views):02d}", qpos=q, corners=corners, board=b))
    for renderer in renderers:
        renderer.close()
    assert len(views) >= 16, f"only {len(views)} rendered views had a detectable board"
    return dict(board=board, kin=kin, K=K, views=views, cam0=cam0, true_cam=true_cam, truth_boards=truth_boards)


def test_board_spec_matches_the_png():
    board = F.load_board(BOARD_JSON)
    assert (board.cols, board.rows) == (7, 14) and board.first_cell_dark
    # 5 px side margin + one square + half a pixel; 300 px top margin + one square, at 460 px per inch
    assert board.origin_on_screen_m[0] == pytest.approx(165 * 0.0254 / 460, abs=1e-4)
    assert board.origin_on_screen_m[1] == pytest.approx(460 * 0.0254 / 460, abs=1e-4)


def test_flat_board_pose_round_trips():
    board = F.load_board(BOARD_JSON)
    pos, R = F.flat_board_pose(board, (0.02, 0.27), 80.0, 0.0085)
    d = F.describe_board(board, pos, R)
    assert d["screen_centre_mm"] == pytest.approx([20.0, 270.0], abs=1e-6)
    assert d["height_mm"] == pytest.approx(8.5) and d["top_direction_deg"] == pytest.approx(80.0) and d["tilt_deg"] == pytest.approx(0.0, abs=1e-6)
    assert np.linalg.det(R) == pytest.approx(1.0)


def test_recovers_camera_and_pan_from_rendered_views(rendered):
    """Camera 6 mm and 5 degrees off, pan zero 1.5 degrees off, boards known by 'ruler': all come back."""
    r = rendered
    board, kin, K, views = r["board"], r["kin"], r["K"], r["views"]
    # Roll cannot be told from the camera's turn (next test), so here the readings carry the true roll.
    shifted = [F.View(v.label, v.qpos + np.array([0, 0, 0, 0, TRUE_ROLL, 0]), v.corners, v.board) for v in views]
    priors = [F.BoardPrior(pos=p, R=R, pos_sigma_m=(0.001, 0.001, 0.001), rot_sigma_deg=(0.5, 0.5, 0.5)) for p, R in r["truth_boards"]]
    init, _ = F.initial_boards(kin, K, np.zeros(5), board, shifted, *r["cam0"], 2)
    fit = F.fit_camera(kin, K, np.zeros(5), board, shifted, r["cam0"], init, board_priors=priors, fit_pan=True, pan_sigma_deg=5.0)
    assert fit.rms_px < 1.5
    assert np.linalg.norm(fit.cam_pos - r["true_cam"][0]) < 0.0015
    assert F.angle_between_deg(fit.cam_R, r["true_cam"][1]) < 0.3
    assert np.degrees(fit.pan) == pytest.approx(np.degrees(TRUE_PAN), abs=0.3)


def test_free_boards_recover_the_camera_without_a_ruler(rendered):
    """With the pan zero right and no ruler at all, the camera and both board poses are still found."""
    r = rendered
    board, kin, K = r["board"], r["kin"], r["K"]
    views = [F.View(v.label, v.qpos + np.array([TRUE_PAN, 0, 0, 0, TRUE_ROLL, 0]), v.corners, v.board) for v in r["views"]]
    init, _ = F.initial_boards(kin, K, np.zeros(5), board, views, *r["cam0"], 2)
    fit = F.fit_camera(kin, K, np.zeros(5), board, views, r["cam0"], init)
    assert fit.rms_px < 1.5
    assert np.linalg.norm(fit.cam_pos - r["true_cam"][0]) < 0.0015
    assert F.angle_between_deg(fit.cam_R, r["true_cam"][1]) < 0.3
    for (p, R), (tp, tR) in zip(fit.boards, r["truth_boards"]):
        assert np.linalg.norm(p - tp) < 0.0015 and F.angle_between_deg(R, tR) < 0.4
    # held out: fit on half the views of each placement (they alternate), score the other half
    half = F.fit_camera(kin, K, np.zeros(5), board, [v for i, v in enumerate(views) if i % 4 < 2], r["cam0"], init)
    held = F.score_views(kin, K, np.zeros(5), board, [v for i, v in enumerate(views) if i % 4 >= 2], half)
    assert max(s["px"] for s in held.values()) < 2.5


def test_roll_zero_error_is_absorbed_as_a_camera_turn_about_the_roll_axis(rendered):
    """Board views cannot tell a roll zero error from the camera turned about the roll axis: the fit, told nothing about
    roll, still fits to the pixel and returns exactly the true camera turned by the roll error."""
    r = rendered
    board, kin, K = r["board"], r["kin"], r["K"]
    views = [F.View(v.label, v.qpos + np.array([TRUE_PAN, 0, 0, 0, 0, 0]), v.corners, v.board) for v in r["views"]]
    init, _ = F.initial_boards(kin, K, np.zeros(5), board, views, *r["cam0"], 2)
    fit = F.fit_camera(kin, K, np.zeros(5), board, views, r["cam0"], init)
    assert fit.rms_px < 1.5
    axis = kin.roll_axis_in_body(views[0].qpos)
    turn = F.rotvec_to_matrix(axis * TRUE_ROLL)
    # the roll joint's axis passes through a fixed point of the camera body; find it from two roll angles
    q = views[0].qpos
    p0, R0 = kin.body_pose(q); p1, R1 = kin.body_pose(q, roll=1.0)
    # points x (body frame) with p0 + R0 x == p1 + R1 x lie on the axis
    x, *_ = np.linalg.lstsq(R0 - R1, p1 - p0, rcond=None)
    expected_pos = x + turn @ (r["true_cam"][0] - x)
    assert F.angle_between_deg(fit.cam_R, turn @ r["true_cam"][1]) < 0.3
    assert np.linalg.norm(fit.cam_pos - expected_pos) < 0.0015
    assert F.angle_between_deg(fit.cam_R, r["true_cam"][1]) > 1.5
