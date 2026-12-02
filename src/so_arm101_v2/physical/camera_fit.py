"""Wrist-camera pose fit from checkerboard views, for any bench scene (2026-12-02).

The camera is fitted in the frame of the body it is attached to in the scene (``model.cam_bodyid``: the gripper on the
SO-100 scenes, ``wrist_camera_mount`` on the SO-101 scenes), which is exactly what ``camera_pos`` and
``camera_quat_wxyz`` in ``bench_config.json`` mean. ``tools/fit_hand_eye.py`` assumed that body was the gripper and
that is why it fails on the SO-101 scenes: there the stored pose is relative to a mount body turned a quarter turn
from the gripper, so every start it tried was 90 degrees and several centimetres off.

What is fitted: the camera pose (6), the pose of each board placement (6 each, optionally tied to a ruler measurement
by a prior) and, optionally, a zero correction for shoulder pan and for wrist roll. The pitch-joint zeros are held at
the scene's joint map. The projection is the calibrated lens itself (OpenCV rational model), so corners are compared
in raw pixels of the 1920x1080 frame.

Two of those parameters cannot be seen by board views alone, and the code says so instead of pretending:

- **Wrist roll.** The camera rides on the body the roll joint turns, so a roll zero error is exactly the same thing as
  the camera turned about the roll axis. It is only ever fitted under a prior; what the pictures can tell is the
  camera's turn about the roll axis relative to the mount as designed (``roll_axis_turn_deg``).
- **Shoulder pan.** A pan zero error is the same thing as the board turned about the pan axis. It is identified only
  through the ruler prior on where the board is.

Board frame: origin at the first inner corner as the pattern is displayed (top left, the phone held upright), x to
the right, y down the screen, z into the screen. A phone lying screen-up has z pointing down into the table.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

FLIP = np.diag([1.0, -1.0, -1.0])     # MuJoCo camera axes (x right, y up, looking along -z) <-> OpenCV (x right, y down, z forward)


def rotvec_to_matrix(r):
    r = np.asarray(r, dtype=np.float64)
    th = float(np.linalg.norm(r))
    if th < 1e-12:
        return np.eye(3)
    k = r / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def matrix_to_rotvec(R):
    q = matrix_to_quat(R)
    if q[0] < 0:
        q = -q
    s = float(np.linalg.norm(q[1:]))
    if s < 1e-12:
        return np.zeros(3)
    return q[1:] / s * (2.0 * np.arctan2(s, q[0]))


def matrix_to_quat(R):
    q = np.empty(4)
    t = np.trace(R)
    if t > 0:
        s = np.sqrt(t + 1) * 2
        q[0] = 0.25 * s; q[1] = (R[2, 1] - R[1, 2]) / s; q[2] = (R[0, 2] - R[2, 0]) / s; q[3] = (R[1, 0] - R[0, 1]) / s
    else:
        i = int(np.argmax(np.diag(R))); j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(1 + R[i, i] - R[j, j] - R[k, k]) * 2
        v = np.empty(3); v[i] = 0.25 * s; v[j] = (R[j, i] + R[i, j]) / s; v[k] = (R[k, i] + R[i, k]) / s
        q[0] = (R[k, j] - R[j, k]) / s; q[1:] = v
    return q / np.linalg.norm(q)


def quat_to_matrix(q):
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def angle_between_deg(Ra, Rb):
    return float(np.degrees(np.linalg.norm(matrix_to_rotvec(Ra.T @ Rb))))


# ---- the board --------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Board:
    cols: int                 # inner corners across the screen
    rows: int                 # inner corners down the screen
    square_m: float
    first_cell_dark: bool     # is the square between inner corners (0,0),(0,1),(1,0),(1,1) dark? resolves the half turn
    origin_on_screen_m: tuple = (0.0, 0.0)   # the first inner corner, from the screen's top-left corner (x right, y down)
    screen_m: tuple = (0.0, 0.0)             # lit screen width and height

    @property
    def points(self):
        return np.array([[c * self.square_m, r * self.square_m, 0.0] for r in range(self.rows) for c in range(self.cols)])

    @property
    def centre(self):
        return np.array([(self.cols - 1) * self.square_m / 2, (self.rows - 1) * self.square_m / 2, 0.0])

    @property
    def screen_centre(self):
        """The middle of the lit screen (the middle of the phone, its bezels being equal), in the board frame."""
        return np.array([self.screen_m[0] / 2 - self.origin_on_screen_m[0], self.screen_m[1] / 2 - self.origin_on_screen_m[1], 0.0])


def load_board(spec_path, image_path=None):
    """The phone checkerboard from its JSON spec and its PNG (the PNG settles where the pattern sits and its colours)."""
    import cv2, json
    spec = json.loads(Path(spec_path).read_text())
    image_path = Path(image_path) if image_path else Path(spec_path).with_suffix('.png')
    gray = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(image_path)
    cols, rows = spec['inner_corners']
    px_m = 0.0254 / spec['ppi']
    grid = _ordered_grid(gray, cols, rows)
    if grid is None:
        raise ValueError(f'no {cols}x{rows} checkerboard found in {image_path}')
    if np.linalg.norm(grid[0, 0]) > np.linalg.norm(grid[-1, -1]):      # the first corner is the one nearest the top-left pixel
        grid = grid[::-1, ::-1]
    return Board(cols=cols, rows=rows, square_m=spec['square_mm'] / 1000.0, first_cell_dark=bool(_cell_value(gray, grid, 0, 0) < _cell_value(gray, grid, 0, 1)),
                 origin_on_screen_m=(float(grid[0, 0, 0] + 0.5) * px_m, float(grid[0, 0, 1] + 0.5) * px_m), screen_m=(gray.shape[1] * px_m, gray.shape[0] * px_m))


def _cell_value(gray, grid, r, c):
    centre = grid[r:r + 2, c:c + 2].reshape(-1, 2).mean(axis=0)
    x, y = int(round(centre[0])), int(round(centre[1]))
    return float(gray[max(0, y - 1):y + 2, max(0, x - 1):x + 2].mean())


def _find_corners(gray, cols, rows):
    """SB detector on the full frame, then inside the largest bright region (a lit phone in a dark frame)."""
    import cv2
    flags = cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_NORMALIZE_IMAGE
    for size in ((cols, rows), (rows, cols)):
        ok, corners = cv2.findChessboardCornersSB(gray, size, flags=flags)
        if ok:
            return corners.reshape(size[1], size[0], 2).astype(np.float64)
    white = (gray > 200).astype(np.uint8)
    n, _, st, _ = cv2.connectedComponentsWithStats(white, connectivity=8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    if st[i, cv2.CC_STAT_AREA] < 3000:
        return None
    x, y, w, h = (int(st[i, k]) for k in (cv2.CC_STAT_LEFT, cv2.CC_STAT_TOP, cv2.CC_STAT_WIDTH, cv2.CC_STAT_HEIGHT))
    m = 40; x0, y0 = max(0, x - m), max(0, y - m)
    roi = gray[y0:y + h + m, x0:x + w + m]
    for size in ((cols, rows), (rows, cols)):
        ok, corners = cv2.findChessboardCornersSB(roi, size, flags=flags)
        if ok:
            return corners.reshape(size[1], size[0], 2).astype(np.float64) + np.array([x0, y0], dtype=np.float64)
    return None


def _ordered_grid(gray, cols, rows):
    """Corners as grid[row, col] with the board's handedness as seen from the front (columns x rows = out of the image)."""
    grid = _find_corners(gray, cols, rows)
    if grid is None:
        return None
    if grid.shape[:2] == (cols, rows) and cols != rows:
        grid = grid.transpose(1, 0, 2)
    dc, dr = grid[0, -1] - grid[0, 0], grid[-1, 0] - grid[0, 0]
    if dc[0] * dr[1] - dc[1] * dr[0] < 0:       # mirrored: the detector walked the columns the other way
        grid = grid[:, ::-1]
    return np.ascontiguousarray(grid)


def detect_board(gray, board: Board):
    """The board's inner corners in the frame, in the board's own order (row by row from the first inner corner), or None.

    The detector does not know which end of the board is which; the colour of the first cell does (the pattern has an
    odd number of square rows, so a half turn swaps the colours)."""
    grid = _ordered_grid(gray, board.cols, board.rows)
    if grid is None:
        return None
    dark = _cell_value(gray, grid, 0, 0) < _cell_value(gray, grid, 0, 1)
    if dark != board.first_cell_dark:
        grid = grid[::-1, ::-1]
    return np.ascontiguousarray(grid).reshape(-1, 2)


# ---- kinematics -------------------------------------------------------------------------------------------------

class Kinematics:
    """Forward kinematics of a bench scene up to the body the wrist camera is attached to."""

    def __init__(self, model_path, camera='wrist_camera'):
        import mujoco
        from so_arm101_v2.contracts.coordinates import JOINT_NAMES
        self._mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        self.camera_id = self.model.camera(camera).id
        self.body_id = int(self.model.cam_bodyid[self.camera_id])
        self.body_name = self.model.body(self.body_id).name
        self.adr = [int(self.model.joint(name).qposadr[0]) for name in JOINT_NAMES]
        self.scene_camera = (self.model.cam_pos[self.camera_id].astype(np.float64).copy(),
                             quat_to_matrix(self.model.cam_quat[self.camera_id]))
        self._cache = {}

    def body_pose(self, qpos, pan=0.0, roll=0.0):
        """World position and rotation of the camera's body with the arm at ``qpos`` (+ zero corrections on pan, roll)."""
        key = (tuple(np.round(np.asarray(qpos, dtype=np.float64), 12)), float(pan), float(roll))
        hit = self._cache.get(key)
        if hit is None:
            q = np.asarray(qpos, dtype=np.float64).copy()
            q[0] += pan; q[4] += roll
            for adr, value in zip(self.adr, q):
                self.data.qpos[adr] = float(value)
            self._mj.mj_kinematics(self.model, self.data)
            hit = (self.data.xpos[self.body_id].copy(), self.data.xmat[self.body_id].reshape(3, 3).copy())
            if len(self._cache) > 20000:
                self._cache.clear()
            self._cache[key] = hit
        return hit

    def roll_axis_in_body(self, qpos):
        """The wrist-roll joint's axis in the frame of the camera's body (constant: the body rides on that joint)."""
        self.body_pose(qpos)
        self._cache.clear()
        jid = self.model.joint('wrist_roll').id
        _, R = self.data.xpos[self.body_id], self.data.xmat[self.body_id].reshape(3, 3)
        return R.T @ self.data.xaxis[jid]

    def camera_world(self, qpos, cam_pos, cam_R, pan=0.0, roll=0.0):
        p, R = self.body_pose(qpos, pan, roll)
        return p + R @ cam_pos, R @ cam_R


def project(K, dist, cam_pos_world, cam_R_world, points_world):
    """Raw pixels of world points through the calibrated lens; also the depth of each point along the view."""
    import cv2
    R = FLIP @ cam_R_world.T
    t = -R @ cam_pos_world
    depth = (points_world @ R.T + t)[:, 2]
    px, _ = cv2.projectPoints(np.asarray(points_world, dtype=np.float64).reshape(-1, 1, 3), cv2.Rodrigues(R)[0], t.reshape(3, 1), K, dist)
    return px.reshape(-1, 2), depth


def board_in_camera(K, dist, board: Board, corners):
    """Board pose in the camera (MuJoCo axes) from one view, by PnP."""
    import cv2
    ok, rvec, tvec = cv2.solvePnP(board.points, np.asarray(corners, dtype=np.float64), K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise ValueError('PnP failed')
    Rcv, _ = cv2.Rodrigues(rvec)
    return FLIP @ tvec.ravel(), FLIP @ Rcv


def locate_board(kin: Kinematics, K, dist, board: Board, view, cam_pos, cam_R, pan=0.0, roll=0.0):
    """Where one view alone puts the board in the world, given a camera pose: (position of the first corner, rotation)."""
    p_cb, R_cb = board_in_camera(K, dist, board, view.corners)
    c, Rc = kin.camera_world(view.qpos, cam_pos, cam_R, pan, roll)
    return c + Rc @ p_cb, Rc @ R_cb


def mean_pose(poses):
    p = np.mean([q[0] for q in poses], axis=0)
    U, _, Vt = np.linalg.svd(sum(q[1] for q in poses))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    return p, R


# ---- the fit ----------------------------------------------------------------------------------------------------

@dataclass
class View:
    label: str
    qpos: np.ndarray
    corners: np.ndarray       # (cols*rows, 2) raw pixels in the board's order
    board: int = 0            # which board placement this view looks at


@dataclass
class BoardPrior:
    """A ruler measurement of one board placement: the pose it is believed to have and how well each part is known."""
    pos: np.ndarray                                  # the first inner corner in the world (m)
    R: np.ndarray
    pos_sigma_m: tuple = (0.003, 0.003, 0.003)       # world x, y, z
    rot_sigma_deg: tuple = (1.0, 1.0, 2.0)           # about the board's x, y (tilt) and z (its turn on the table)


@dataclass
class FitResult:
    cam_pos: np.ndarray
    cam_R: np.ndarray
    pan: float
    roll: float
    boards: list
    rms_px: float
    rms_mm: float
    per_view_px: dict
    residuals_px: list
    sigma: dict = field(default_factory=dict)
    cost: float = 0.0
    iterations: int = 0

    @property
    def cam_quat(self):
        return matrix_to_quat(self.cam_R)


def _lm(fn, x0, iters=200, step=1e-6):
    x = np.asarray(x0, dtype=np.float64).copy()
    r = fn(x); cost = float(r @ r); lam = 1e-3; n = 0
    J = None
    for n in range(1, iters + 1):
        J = np.empty((len(r), len(x)))
        for k in range(len(x)):
            d = np.zeros(len(x)); d[k] = step
            J[:, k] = (fn(x + d) - fn(x - d)) / (2 * step)
        A = J.T @ J; g = J.T @ r
        improved = False
        while lam < 1e12:
            try:
                dx = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            except np.linalg.LinAlgError:
                lam *= 10; continue
            rt = fn(x + dx); ct = float(rt @ rt)
            if ct < cost:
                gain = cost - ct
                x, r, cost, lam, improved = x + dx, rt, ct, max(lam / 5, 1e-10), True
                break
            lam *= 5
        if not improved or gain < 1e-12 * max(cost, 1e-12) or float(np.abs(dx).max()) < 1e-11:
            break
    return x, r, cost, J, n


def fit_camera(kin: Kinematics, K, dist, board: Board, views, cam_init, boards_init, *, board_priors=None, fit_pan=False, pan_sigma_deg=3.0,
               fit_roll=False, roll_sigma_deg=1.0, cam_pos_sigma_m=None, sigma_px=1.0, fixed_boards=False, iters=200):
    """Least-squares camera pose (and board poses, and optional pan / roll zero corrections) from checkerboard views.

    ``cam_init``: (pos, R) in the camera body's frame. ``boards_init``: one (pos, R) per board placement.
    ``board_priors``: None, or one BoardPrior (or None) per placement. ``fixed_boards`` holds the boards at their
    initial poses (to score a camera against a known board)."""
    K = np.asarray(K, dtype=np.float64); dist = np.asarray(dist, dtype=np.float64)
    pts = board.points
    nb = len(boards_init)
    cam_p0, cam_R0 = np.asarray(cam_init[0], dtype=np.float64), np.asarray(cam_init[1], dtype=np.float64)
    boards0 = [(np.asarray(p, dtype=np.float64), np.asarray(R, dtype=np.float64)) for p, R in boards_init]
    priors = list(board_priors) if board_priors else [None] * nb
    # parameters: camera dpos (3), camera rotvec (3), pan, roll, then per board dpos (3), rotvec (3); all start at 0
    size = 8 + 6 * nb
    active = np.ones(size, dtype=bool)
    active[6] = bool(fit_pan); active[7] = bool(fit_roll)
    if fixed_boards:
        active[8:] = False
    idx = np.flatnonzero(active)

    def unpack(x):
        full = np.zeros(size); full[idx] = x
        cam_p = cam_p0 + full[0:3]; cam_R = cam_R0 @ rotvec_to_matrix(full[3:6])
        boards = [(boards0[b][0] + full[8 + 6 * b:11 + 6 * b], boards0[b][1] @ rotvec_to_matrix(full[11 + 6 * b:14 + 6 * b])) for b in range(nb)]
        return full, cam_p, cam_R, float(full[6]), float(full[7]), boards

    def pixel_residuals(cam_p, cam_R, pan, roll, boards):
        out = []
        for v in views:
            b_p, b_R = boards[v.board]
            c, Rc = kin.camera_world(v.qpos, cam_p, cam_R, pan, roll)
            px, depth = project(K, dist, c, Rc, pts @ b_R.T + b_p)
            res = px - v.corners
            if np.any(depth <= 1e-4) or not np.all(np.isfinite(res)):
                res = np.full_like(v.corners, 3000.0)
            out.append((res, depth))
        return out

    def fn(x):
        full, cam_p, cam_R, pan, roll, boards = unpack(x)
        rows = [np.clip(res, -5000, 5000).ravel() / sigma_px for res, _ in pixel_residuals(cam_p, cam_R, pan, roll, boards)]
        if fit_pan:
            rows.append([pan / np.radians(pan_sigma_deg)])
        if fit_roll:
            rows.append([roll / np.radians(roll_sigma_deg)])
        if cam_pos_sigma_m:
            rows.append(full[0:3] / cam_pos_sigma_m)
        if not fixed_boards:
            for b, prior in enumerate(priors):
                if prior is None:
                    continue
                b_p, b_R = boards[b]
                rows.append((b_p - np.asarray(prior.pos)) / np.asarray(prior.pos_sigma_m))
                rows.append(matrix_to_rotvec(np.asarray(prior.R).T @ b_R) / np.radians(prior.rot_sigma_deg))
        return np.concatenate([np.asarray(r, dtype=np.float64).ravel() for r in rows])

    x, r, cost, J, n = _lm(fn, np.zeros(len(idx)), iters=iters)
    full, cam_p, cam_R, pan, roll, boards = unpack(x)
    pix = pixel_residuals(cam_p, cam_R, pan, roll, boards)
    allres = np.concatenate([res.ravel() for res, _ in pix])
    fx = float(K[0, 0])
    mm = np.concatenate([(np.linalg.norm(res, axis=1) * depth / fx * 1000.0) for res, depth in pix])
    dof = max(len(r) - len(idx), 1)
    try:
        cov = np.linalg.inv(J.T @ J) * (cost / dof)
        std = np.sqrt(np.clip(np.diag(cov), 0, None))
    except np.linalg.LinAlgError:
        std = np.full(len(idx), np.nan)
    full_std = np.full(size, 0.0); full_std[idx] = std
    sigma = dict(cam_pos_mm=(full_std[0:3] * 1000).tolist(), cam_rot_deg=np.degrees(full_std[3:6]).tolist(),
                 pan_deg=float(np.degrees(full_std[6])), roll_deg=float(np.degrees(full_std[7])),
                 boards=[dict(pos_mm=(full_std[8 + 6 * b:11 + 6 * b] * 1000).tolist(), rot_deg=np.degrees(full_std[11 + 6 * b:14 + 6 * b]).tolist()) for b in range(nb)])
    return FitResult(cam_pos=cam_p, cam_R=cam_R, pan=pan, roll=roll, boards=boards,
                     rms_px=float(np.sqrt(np.mean(np.sum(allres.reshape(-1, 2) ** 2, axis=1)))), rms_mm=float(np.sqrt(np.mean(mm ** 2))),
                     per_view_px={v.label: float(np.sqrt(np.mean(np.sum(res ** 2, axis=1)))) for v, (res, _) in zip(views, pix)},
                     residuals_px=[res for res, _ in pix], sigma=sigma, cost=cost, iterations=n)


def score_views(kin, K, dist, board, views, result: FitResult):
    """Corner error of views that took no part in a fit, using its camera, corrections and board poses."""
    out = {}
    for v in views:
        b_p, b_R = result.boards[v.board]
        c, Rc = kin.camera_world(v.qpos, result.cam_pos, result.cam_R, result.pan, result.roll)
        px, depth = project(np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64), c, Rc, board.points @ b_R.T + b_p)
        err = np.linalg.norm(px - v.corners, axis=1)
        out[v.label] = dict(px=float(np.sqrt(np.mean(err ** 2))), mm=float(np.sqrt(np.mean((err * depth / float(K[0][0]) * 1000.0) ** 2))))
    return out


def initial_boards(kin, K, dist, board, views, cam_pos, cam_R, count):
    """Each placement's pose as the average of what its views say one by one under the given camera, with the spread."""
    poses, spread = [], []
    for b in range(count):
        each = [locate_board(kin, K, dist, board, v, cam_pos, cam_R) for v in views if v.board == b]
        if not each:
            raise ValueError(f'no view of board placement {b}')
        p, R = mean_pose(each)
        centres = np.array([q[0] + q[1] @ board.centre for q in each])
        poses.append((p, R)); spread.append(float(np.sqrt(np.mean(np.sum((centres - centres.mean(axis=0)) ** 2, axis=1)))))
    return poses, spread


def flat_board_pose(board: Board, centre_xy, top_direction_deg, z):
    """Pose of a phone lying screen-up: its screen centre at ``centre_xy`` (world m), the lit surface at height ``z``, and
    the top of the phone pointing along ``top_direction_deg`` (0 = world +x, 90 = world +y, counter-clockwise from above)."""
    a = np.radians(top_direction_deg)
    up_screen = np.array([np.cos(a), np.sin(a), 0.0])        # from the bottom of the phone to its top
    y_axis = -up_screen                                      # board y runs down the screen
    z_axis = np.array([0.0, 0.0, -1.0])                      # into the screen = down into the table
    x_axis = np.cross(y_axis, z_axis)
    R = np.stack([x_axis, y_axis, z_axis], axis=1)
    pos = np.array([centre_xy[0], centre_xy[1], z]) - R @ board.screen_centre
    return pos, R


def describe_board(board: Board, pos, R):
    """A board pose in ruler terms: where the screen centre is, how high, which way the top points, and its tilt."""
    centre = pos + R @ board.screen_centre
    top = -R[:, 1]
    return dict(screen_centre_mm=[float(v * 1000) for v in centre[:2]], height_mm=float(centre[2] * 1000),
                top_direction_deg=float(np.degrees(np.arctan2(top[1], top[0]))),
                tilt_deg=float(np.degrees(np.arccos(np.clip(-R[2, 2], -1, 1)))))


# ---- choosing views, and synthetic views with a known answer -----------------------------------------------------

JAW_BOX = (560, 1400, 640, 1080)     # where the open jaws sit in the 1920x1080 frame (x0, x1, y0, y1); corners there are hidden


def board_view(kin: Kinematics, K, dist, board: Board, qpos, cam_pos, cam_R, board_pose, *, size=(1920, 1080), margin=60, jaw_box=JAW_BOX):
    """How one arm pose would see a board: None if any corner falls outside the frame (with a margin) or behind the jaws,
    else the corner pixels, the camera height and the angle between the view direction and the board's normal."""
    c, Rc = kin.camera_world(qpos, cam_pos, cam_R)
    b_p, b_R = board_pose
    px, depth = project(np.asarray(K, dtype=np.float64), np.asarray(dist, dtype=np.float64), c, Rc, board.points @ b_R.T + b_p)
    if np.any(depth < 0.05) or not np.all(np.isfinite(px)):
        return None
    if px[:, 0].min() < margin or px[:, 0].max() > size[0] - margin or px[:, 1].min() < margin or px[:, 1].max() > size[1] - margin:
        return None
    if jaw_box is not None and np.any((px[:, 0] > jaw_box[0]) & (px[:, 0] < jaw_box[1]) & (px[:, 1] > jaw_box[2]) & (px[:, 1] < jaw_box[3])):
        return None
    spacing = float(np.median(np.linalg.norm(np.diff(px.reshape(board.rows, board.cols, 2), axis=1), axis=2)))
    slant = float(np.degrees(np.arccos(np.clip(abs((-Rc[:, 2]) @ b_R[:, 2]), 0, 1))))
    return dict(px=px, camera_height_m=float(c[2]), slant_deg=slant, spacing_px=spacing, distance_m=float(np.mean(depth)))


def synthetic_model(model_path, board: Board, board_png, board_poses, *, fovy_deg=70.0, size=(1920, 1080)):
    """The scene with the phone checkerboard drawn at each given pose (a textured slab; nothing else is changed except
    that the cube is moved out of the way at render time). Returns (model, K) for an ideal pinhole of that field of view."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(model_path))
    spec.add_texture(name='fit_board', type=mujoco.mjtTexture.mjTEXTURE_2D, file=str(Path(board_png).resolve()))
    mat = spec.add_material(name='fit_board', emission=1.0)
    tex = list(mat.textures); tex[mujoco.mjtTextureRole.mjTEXROLE_RGB] = 'fit_board'; mat.textures = tex
    w, h = board.screen_m
    th = 0.0005
    verts = [[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0], [0, 0, th], [w, 0, th], [w, h, th], [0, h, th]]   # screen frame: x right, y down, z in
    uv = [[0, 0], [1, 0], [1, 1], [0, 1]] * 2
    faces = [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6], [0, 4, 5], [0, 5, 1], [1, 5, 6], [1, 6, 2], [2, 6, 7], [2, 7, 3], [3, 7, 4], [3, 4, 0]]
    spec.add_mesh(name='fit_board', uservert=np.array(verts, dtype=np.float64).ravel(), userface=np.array(faces).ravel(), usertexcoord=np.array(uv, dtype=np.float64).ravel())
    for i, (pos, R) in enumerate(board_poses):
        corner = np.asarray(pos) - np.asarray(R) @ np.array([board.origin_on_screen_m[0], board.origin_on_screen_m[1], 0.0])
        spec.worldbody.add_geom(name=f'fit_board_{i}', type=mujoco.mjtGeom.mjGEOM_MESH, meshname='fit_board', material='fit_board', pos=corner,
                                quat=matrix_to_quat(np.asarray(R)), contype=0, conaffinity=0)
    model = spec.compile()
    model.vis.global_.offwidth, model.vis.global_.offheight = size
    cid = model.camera('wrist_camera').id
    model.cam_fovy[cid] = fovy_deg
    f = (size[1] / 2) / np.tan(np.radians(fovy_deg) / 2)
    return model, np.array([[f, 0, (size[0] - 1) / 2], [0, f, (size[1] - 1) / 2], [0, 0, 1.0]])


def render_gray(model, qpos, *, size=(1920, 1080), renderer=None):
    """One grey wrist-camera frame of a synthetic_model with the arm at ``qpos`` (the cube parked far away)."""
    import cv2, mujoco
    from so_arm101_v2.contracts.coordinates import JOINT_NAMES
    data = mujoco.MjData(model)
    for name, value in zip(JOINT_NAMES, qpos):
        data.qpos[model.joint(name).qposadr[0]] = float(value)
    block = model.body('red_block')
    data.qpos[model.jnt_qposadr[model.body_jntadr[block.id]]] = 5.0
    mujoco.mj_forward(model, data)
    own = renderer is None
    renderer = renderer or mujoco.Renderer(model, size[1], size[0])
    try:
        renderer.update_scene(data, camera=model.camera('wrist_camera').id)
        return cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY)
    finally:
        if own:
            renderer.close()
