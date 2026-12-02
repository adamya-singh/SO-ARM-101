"""Fit the wrist camera's pose in a bench scene from checkerboard views (the SO-101 port of tools/fit_hand_eye.py).

  detect   find the phone checkerboard in saved frames and write a views file (corner pixels + joint angles)
  fit      camera pose, board poses, optional pan correction; held-out scores; comparison with the scene's camera
  plan     choose arm poses that see a board lying at a given place (servo readings for `tools/lv gotophys`)

The maths, and what board views can and cannot tell (wrist roll, pan), are in so_arm101_v2/physical/camera_fit.py.
Frames: tools/level_server.py `frame` records (`physical_normalized`) or tools/capture_checkerboard.py records
(`normalized_median`). Simulation and pictures only; this tool never touches the arm.

  P=simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml
  python tools/fit_wrist_camera.py detect --model $P --frames <dir>/calA_*.json <dir>/calB_*.json --placement calA=0 calB=1 --out views.json
  python tools/fit_wrist_camera.py fit --model $P --views views.json --ruler 0:0,280,90,8 --ruler 1:-60,240,0,8 --out fit.json
"""
from __future__ import annotations
import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CAL = ROOT / 'artifacts/so_arm101_v2/bench_pick_replace_v1/camera_calibration'
DEFAULT_BOARD = CAL / 'checkerboard_iphone15plus_v3_7x14.json'
DEFAULT_SCENE = ROOT / 'simulation_code/model/bench_pick_replace_v1_so101_servo_lift100_rel30_m1201/scene_bench_pick_replace_v1.xml'


def _scene(model_path):
    from so_arm101_v2.contracts.bench import scene_bench_config, scene_dependency_hash
    from so_arm101_v2.physical import camera_fit as F
    bench = scene_bench_config(model_path)
    lens = bench.lens
    K = np.array([[lens['fx'], 0, lens['cx']], [0, lens['fy'], lens['cy']], [0, 0, 1.0]])
    return bench, F.Kinematics(model_path), K, np.array(lens['dist'], dtype=np.float64), scene_dependency_hash(model_path)


def qpos_of(bench, physical):
    from so_arm101_v2.contracts.physical import physical_normalized_to_act
    return np.asarray(bench.joint_map_object.act_to_mujoco(physical_normalized_to_act(physical)), dtype=np.float64)


def physical_of(bench, qpos):
    from so_arm101_v2.contracts.physical import act_to_physical_normalized
    return np.asarray(act_to_physical_normalized(bench.joint_map_object.mujoco_to_act(np.asarray(qpos, dtype=np.float32))), dtype=np.float64)


def load_views(path, bench):
    from so_arm101_v2.physical import camera_fit as F
    raw = json.loads(Path(path).read_text())
    return [F.View(label=v['label'], qpos=qpos_of(bench, v['physical']), corners=np.array(v['corners_px'], dtype=np.float64), board=int(v['board'])) for v in raw['views']], raw


def cmd_detect(a):
    import cv2
    from so_arm101_v2.physical import camera_fit as F
    board = F.load_board(a.board)
    placement = dict(item.split('=') for item in a.placement)
    views, missed = [], []
    for path in sorted(Path(p) for p in a.frames):
        rec = json.loads(path.read_text())
        physical = rec.get('physical_normalized') or rec.get('normalized_median')
        frame = Path(rec['frame'])
        frame = frame if frame.is_absolute() else (ROOT / frame if (ROOT / frame).is_file() else path.with_name(frame.name))
        gray = cv2.imread(str(frame), cv2.IMREAD_GRAYSCALE)
        corners = None if gray is None else F.detect_board(gray, board)
        label = path.stem
        if corners is None:
            missed.append(label); continue
        index = next((int(v) for k, v in placement.items() if rec.get('label', label).startswith(k) or label.startswith(k)), 0)
        views.append(dict(label=label, frame=str(frame.relative_to(ROOT)) if frame.is_relative_to(ROOT) else str(frame), physical=[float(v) for v in physical],
                          board=index, corners_px=[[round(float(x), 3), round(float(y), 3)] for x, y in corners]))
    a.out.write_text(json.dumps(dict(board=str(Path(a.board).relative_to(ROOT)) if Path(a.board).is_relative_to(ROOT) else str(a.board), views=views, no_board_found=missed), indent=1) + '\n')
    print(f'{len(views)} views with a board, {len(missed)} without: {missed}')
    return 0


def _ruler_priors(a, board, count):
    from so_arm101_v2.physical import camera_fit as F
    priors = [None] * count
    for item in a.ruler:
        index, values = item.split(':')
        x, y, top, z = (float(v) for v in values.split(','))
        pos, R = F.flat_board_pose(board, (x / 1000, y / 1000), top, z / 1000)
        priors[int(index)] = F.BoardPrior(pos=pos, R=R, pos_sigma_m=(a.ruler_sigma_mm / 1000, a.ruler_sigma_mm / 1000, a.ruler_height_sigma_mm / 1000),
                                          rot_sigma_deg=(a.ruler_tilt_sigma_deg, a.ruler_tilt_sigma_deg, a.ruler_turn_sigma_deg))
    return priors


def _camera_report(F, kin, fit, qpos):
    p0, R0 = kin.scene_camera
    axis = kin.roll_axis_in_body(qpos)
    rel = F.matrix_to_rotvec(fit.cam_R @ R0.T)           # the turn from the scene's camera to the fitted one, in the body frame
    return dict(pos_m=[round(float(v), 7) for v in fit.cam_pos], quat_wxyz=[round(float(v), 7) for v in fit.cam_quat],
                moved_mm=[round(float(v) * 1000, 2) for v in fit.cam_pos - p0], moved_total_mm=round(float(np.linalg.norm(fit.cam_pos - p0)) * 1000, 2),
                turned_deg=round(F.angle_between_deg(R0, fit.cam_R), 2), turn_about_roll_axis_deg=round(float(np.degrees(rel @ axis)), 2),
                turn_across_roll_axis_deg=round(float(np.degrees(np.linalg.norm(rel - (rel @ axis) * axis))), 2),
                formal_sigma=dict(pos_mm=[round(v, 2) for v in fit.sigma['cam_pos_mm']], rot_deg=[round(v, 3) for v in fit.sigma['cam_rot_deg']]))


def cmd_fit(a):
    from so_arm101_v2.physical import camera_fit as F
    bench, kin, K, dist, scene_hash = _scene(a.model)
    views, raw = load_views(a.views, bench)
    if a.only:
        views = [v for v in views if any(v.label.startswith(p) or p in v.label for p in a.only)]
    if a.drop:
        views = [v for v in views if not any(p in v.label for p in a.drop)]
    board = F.load_board(ROOT / raw['board'] if not Path(raw['board']).is_absolute() else raw['board'])
    count = max(v.board for v in views) + 1
    cam0 = kin.scene_camera
    init, spread0 = F.initial_boards(kin, K, dist, board, views, *cam0, count)
    priors = _ruler_priors(a, board, count)
    describe = lambda pose: {k: (round(v, 2) if isinstance(v, float) else [round(x, 2) for x in v]) for k, v in F.describe_board(board, *pose).items()}
    report = dict(scene=str(Path(a.model).resolve().relative_to(ROOT)), scene_dependencies_sha256=scene_hash, joint_map=bench.joint_map, camera_body=kin.body_name,
                  views=len(views), corners=len(views) * board.cols * board.rows, placements=count,
                  scene_camera=dict(pos_m=cam0[0].tolist(), quat_wxyz=F.matrix_to_quat(cam0[1]).tolist()))

    # 0. the scene's camera as it is: boards free, camera fixed (how well does today's camera explain the views?)
    before = F.fit_camera(kin, K, dist, board, views, cam0, init, cam_pos_sigma_m=1e-7, sigma_px=1.0)
    frozen = _fit_boards_only(F, kin, K, dist, board, views, cam0, init)
    report['scene_camera_as_is'] = dict(rms_px=round(frozen.rms_px, 2), rms_mm=round(frozen.rms_mm, 2), board_centre_spread_mm_per_placement=[round(s * 1000, 1) for s in spread0],
                                        boards=[describe(b) for b in frozen.boards])
    del before

    # 1. the free fit: camera and boards, no ruler, no joint corrections
    free = F.fit_camera(kin, K, dist, board, views, cam0, init)
    report['free_fit'] = dict(rms_px=round(free.rms_px, 2), rms_mm=round(free.rms_mm, 2), per_view_px={k: round(v, 1) for k, v in free.per_view_px.items()},
                              camera=_camera_report(F, kin, free, views[0].qpos), boards=[describe(b) for b in free.boards],
                              board_formal_sigma=free.sigma['boards'])
    if any(p is not None for p in priors):
        report['free_fit']['boards_minus_ruler'] = [None if p is None else _board_difference(F, board, b, (p.pos, p.R)) for b, p in zip(free.boards, priors)]

    # 2. held out: k folds over the views (boards shared), and leave one view out for the spread of the camera itself
    folds = max(2, min(a.folds, len(views)))
    held = {}
    cams = []
    for k in range(folds):
        train = [v for i, v in enumerate(views) if i % folds != k]; test = [v for i, v in enumerate(views) if i % folds == k]
        if len({v.board for v in train}) < count:
            continue
        part = F.fit_camera(kin, K, dist, board, train, cam0, init)
        held.update(F.score_views(kin, K, dist, board, test, part)); cams.append(part)
    if held:
        px = np.array([s['px'] for s in held.values()]); mm = np.array([s['mm'] for s in held.values()])
        report['held_out_views'] = dict(folds=folds, rms_px=round(float(np.sqrt(np.mean(px ** 2))), 2), rms_mm=round(float(np.sqrt(np.mean(mm ** 2))), 2), worst_px=round(float(px.max()), 1),
                                        per_view_px={k: round(v['px'], 1) for k, v in held.items()},
                                        camera_spread_across_folds=dict(pos_mm=[round(float(v) * 1000, 2) for v in np.std([c.cam_pos for c in cams], axis=0)],
                                                                        rot_deg=round(float(np.max([F.angle_between_deg(free.cam_R, c.cam_R) for c in cams])), 3)))

    # 3. leave one placement out: fit the camera on the others, then ask where each of its views puts the board
    if count > 1:
        out = []
        for b in range(count):
            train = [F.View(v.label, v.qpos, v.corners, v.board - (v.board > b)) for v in views if v.board != b]
            part = F.fit_camera(kin, K, dist, board, train, cam0, [p for i, p in enumerate(init) if i != b])
            each = [F.locate_board(kin, K, dist, board, v, part.cam_pos, part.cam_R) for v in views if v.board == b]
            centres = np.array([p + R @ board.screen_centre for p, R in each])
            entry = dict(placement=b, views=len(each), camera_from_other_placements=describe(F.mean_pose(each)),
                         view_to_view_spread_mm=[round(float(v) * 1000, 2) for v in centres.std(axis=0)])
            if priors[b] is not None:
                entry['minus_ruler'] = _board_difference(F, board, F.mean_pose(each), (priors[b].pos, priors[b].R))
            out.append(entry)
        report['leave_one_placement_out'] = out

    # 4. pan: only with a ruler. The boards are tied to the ruler and a pan zero correction is fitted.
    if any(p is not None for p in priors):
        tied = F.fit_camera(kin, K, dist, board, views, (free.cam_pos, free.cam_R), [(p.pos, p.R) if p is not None else f for p, f in zip(priors, free.boards)],
                            board_priors=priors, fit_pan=True, pan_sigma_deg=a.pan_sigma_deg)
        tied_no_pan = F.fit_camera(kin, K, dist, board, views, (free.cam_pos, free.cam_R), [(p.pos, p.R) if p is not None else f for p, f in zip(priors, free.boards)],
                                   board_priors=priors)
        # the pan correction each placement asks for by itself: its ruler direction from the pan axis against the camera's
        report['ruler_fit'] = dict(pan_correction_deg=round(float(np.degrees(tied.pan)), 2), pan_formal_sigma_deg=round(tied.sigma['pan_deg'], 2), rms_px=round(tied.rms_px, 2),
                                   rms_px_without_pan=round(tied_no_pan.rms_px, 2), camera=_camera_report(F, kin, tied, views[0].qpos),
                                   boards=[describe(b) for b in tied.boards],
                                   note='pan is told apart from the board position only by the ruler: a 1 mm sideways ruler error at 280 mm is 0.2 deg')
    Path(a.out).write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps(report, indent=1))
    return 0


def _fit_boards_only(F, kin, K, dist, board, views, cam, init):
    """Boards free, camera held: implemented as a fit with the camera parameters pinned by a very tight prior on position and
    no freedom in rotation would need another switch, so do it directly with a tiny solver over the boards."""
    pts = board.points
    nb = len(init)

    def fn(x):
        rows = []
        for v in views:
            b_p = init[v.board][0] + x[6 * v.board:6 * v.board + 3]; b_R = init[v.board][1] @ F.rotvec_to_matrix(x[6 * v.board + 3:6 * v.board + 6])
            c, Rc = kin.camera_world(v.qpos, cam[0], cam[1])
            px, _ = F.project(K, dist, c, Rc, pts @ b_R.T + b_p)
            rows.append(np.clip(px - v.corners, -5000, 5000).ravel())
        return np.concatenate(rows)

    x, r, cost, J, n = F._lm(fn, np.zeros(6 * nb))
    boards = [(init[b][0] + x[6 * b:6 * b + 3], init[b][1] @ F.rotvec_to_matrix(x[6 * b + 3:6 * b + 6])) for b in range(nb)]
    res = r.reshape(-1, 2)
    depth = []
    for v in views:
        c, Rc = kin.camera_world(v.qpos, cam[0], cam[1])
        depth.append(F.project(K, dist, c, Rc, pts @ boards[v.board][1].T + boards[v.board][0])[1])
    mm = np.linalg.norm(res, axis=1) * np.concatenate(depth) / float(K[0, 0]) * 1000
    return F.FitResult(cam_pos=cam[0], cam_R=cam[1], pan=0.0, roll=0.0, boards=boards, rms_px=float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))), rms_mm=float(np.sqrt(np.mean(mm ** 2))),
                       per_view_px={}, residuals_px=[])


def _board_difference(F, board, pose, ruler):
    """Camera's board minus the ruler's: screen centre (world x, y, z in mm), the turn on the table and the tilt (deg)."""
    a, b = F.describe_board(board, *pose), F.describe_board(board, *ruler)
    turn = (a['top_direction_deg'] - b['top_direction_deg'] + 180) % 360 - 180
    return dict(centre_mm=[round(a['screen_centre_mm'][0] - b['screen_centre_mm'][0], 2), round(a['screen_centre_mm'][1] - b['screen_centre_mm'][1], 2)],
                height_mm=round(a['height_mm'] - b['height_mm'], 2), turn_deg=round(turn, 2), tilt_deg=round(a['tilt_deg'], 2))


def cmd_plan(a):
    """Random search near the survey pose for arm poses that see the whole board, spread over height, slant, pan and roll."""
    import mujoco
    from so_arm101_v2.physical import camera_fit as F
    bench, kin, K, dist, _ = _scene(a.model)
    board = F.load_board(a.board)
    rng = np.random.default_rng(a.seed)
    base = np.asarray(bench.viewing_qpos, dtype=np.float64)
    low, high = bench.mujoco_low, bench.mujoco_high
    model, data = kin.model, kin.data
    moving = [model.body(n).id for n in ('lower_arm', 'wrist', 'gripper', 'wrist_camera_mount', 'moving_jaw_so101_v1')]
    geoms = [g for g in range(model.ngeom) if model.geom_bodyid[g] in moving]

    def clearance(q):
        for adr, value in zip(kin.adr, q):
            data.qpos[adr] = float(value)
        mujoco.mj_forward(model, data)
        return min(float(data.geom_xpos[g][2] - model.geom_rbound[g]) for g in geoms)

    plans = {}
    for item in a.placement:
        index, values = item.split(':')
        x, y, top, z = (float(v) for v in values.split(','))
        pose = F.flat_board_pose(board, (x / 1000, y / 1000), top, z / 1000)
        found = []
        for _ in range(a.samples):
            q = base.copy()
            q[0] += rng.uniform(-a.pan_rad, a.pan_rad); q[1] += rng.uniform(-a.lift_back_rad, a.lift_forward_rad); q[2] += rng.uniform(-a.elbow_rad, a.elbow_rad)
            q[3] += rng.uniform(-a.wrist_rad, a.wrist_rad); q[4] += rng.choice([0.0, 0.0, 1.0, -1.0]) * rng.uniform(0.15, a.roll_rad) + rng.uniform(-0.05, 0.05)
            if np.any(q < low + 0.02) or np.any(q > high - 0.02):
                continue
            physical = physical_of(bench, q)
            if np.any(np.abs(physical[:5]) > 97) or physical[1] < bench.shoulder_floor + 2:
                continue
            seen = F.board_view(kin, K, dist, board, q, *kin.scene_camera, pose, margin=a.margin)
            if seen is None or seen['spacing_px'] < a.min_spacing_px or clearance(q) < a.min_clearance_m:
                continue
            found.append(dict(q=q, physical=physical, **{k: seen[k] for k in ('camera_height_m', 'slant_deg', 'spacing_px', 'distance_m')}))
        if not found:
            print(f'placement {index}: no pose sees it'); continue
        # farthest-point choice in (pan, roll, height, slant, lift) so the set spreads out
        feats = np.array([[f['q'][0] / 0.3, f['q'][4] / 0.6, f['camera_height_m'] / 0.06, f['slant_deg'] / 15.0, f['q'][1] / 0.3] for f in found])
        chosen = [int(np.argmin(np.linalg.norm(feats - feats.mean(axis=0), axis=1)))]
        while len(chosen) < min(a.count, len(found)):
            d = np.min(np.linalg.norm(feats[:, None] - feats[chosen][None], axis=2), axis=1)
            chosen.append(int(np.argmax(d)))
        order = sorted(chosen, key=lambda i: (round(found[i]['q'][4], 1), found[i]['q'][0]))
        plans[index] = [dict(physical=[round(float(v), 2) for v in found[i]['physical']], qpos_deg=[round(float(np.degrees(v)), 1) for v in found[i]['q'][:5]],
                             camera_height_mm=round(found[i]['camera_height_m'] * 1000), slant_deg=round(found[i]['slant_deg']), spacing_px=round(found[i]['spacing_px']),
                             clearance_mm=round(clearance(found[i]['q']) * 1000)) for i in order]
        print(f'placement {index}: {len(found)} candidates, {len(plans[index])} chosen')
        for p in plans[index]:
            print('  ', p)
    if a.out:
        a.out.write_text(json.dumps(plans, indent=1) + '\n')
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('detect'); d.add_argument('--frames', nargs='+', required=True); d.add_argument('--board', type=Path, default=DEFAULT_BOARD)
    d.add_argument('--placement', nargs='*', default=[], metavar='PREFIX=INDEX', help='frames whose label starts with PREFIX look at board placement INDEX (default 0)')
    d.add_argument('--out', type=Path, required=True); d.set_defaults(fn=cmd_detect)
    f = sub.add_parser('fit'); f.add_argument('--model', type=Path, default=DEFAULT_SCENE); f.add_argument('--views', type=Path, required=True)
    f.add_argument('--ruler', action='append', default=[], metavar='INDEX:X,Y,TOP,Z',
                   help='ruler measurement of a placement: phone screen centre x, y (mm, world: x to the arm\'s right seen from behind it... see the note), the direction the top of the phone points (deg, 90 = away from the base), lit surface height z (mm)')
    f.add_argument('--ruler-sigma-mm', type=float, default=2.0); f.add_argument('--ruler-height-sigma-mm', type=float, default=1.5)
    f.add_argument('--ruler-tilt-sigma-deg', type=float, default=1.0); f.add_argument('--ruler-turn-sigma-deg', type=float, default=1.5)
    f.add_argument('--pan-sigma-deg', type=float, default=5.0); f.add_argument('--folds', type=int, default=5)
    f.add_argument('--only', nargs='*', default=[]); f.add_argument('--drop', nargs='*', default=[])
    f.add_argument('--out', type=Path, required=True); f.set_defaults(fn=cmd_fit)
    pl = sub.add_parser('plan'); pl.add_argument('--model', type=Path, default=DEFAULT_SCENE); pl.add_argument('--board', type=Path, default=DEFAULT_BOARD)
    pl.add_argument('--placement', action='append', required=True, metavar='INDEX:X,Y,TOP,Z'); pl.add_argument('--count', type=int, default=10)
    pl.add_argument('--samples', type=int, default=6000); pl.add_argument('--seed', type=int, default=0); pl.add_argument('--margin', type=float, default=90.0)
    pl.add_argument('--pan-rad', type=float, default=0.35); pl.add_argument('--roll-rad', type=float, default=0.6)
    pl.add_argument('--lift-back-rad', type=float, default=0.25); pl.add_argument('--lift-forward-rad', type=float, default=0.25)
    pl.add_argument('--elbow-rad', type=float, default=0.5); pl.add_argument('--wrist-rad', type=float, default=0.6)
    pl.add_argument('--min-spacing-px', type=float, default=30.0); pl.add_argument('--min-clearance-m', type=float, default=0.06)
    pl.add_argument('--out', type=Path, default=None); pl.set_defaults(fn=cmd_plan)
    a = p.parse_args(argv)
    return a.fn(a)


if __name__ == '__main__':
    raise SystemExit(main())
