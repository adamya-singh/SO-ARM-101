#!/usr/bin/env python3
"""Experiment 70: the bubble-level check of the real arm's joint zeros. Read only.

The user holds a small bubble level on a flat face of one link, along the arm's fore-aft direction, and moves the
link by hand (torque off) until the bubble is centred. That face is then truly level. This tool reads the six servo
positions (never writes a register, never changes torque), passes them through the joint map and the simulator's
kinematics, and reports the tilt the simulator BELIEVES that link has. The link is truly at 0, so the believed tilt
is the accumulated joint-zero error up to that link.

Every flat face used is square to its link, so the believed tilt is taken to the nearest multiple of 90 degrees:
it does not matter whether the link is held flat or upright.

  tools/level_check.py read --link upper_arm|lower_arm|wrist --step <id> [--note ..]   one reading -> JSON file + stdout
  tools/level_check.py summary                                                       joint-zero errors from all readings

Both commands work against ``JOINT_MAP``, the map the level check measured the errors OF (``measured_20260908b_so101``):
the recorded readings, ``summary.json`` and the derivation of the corrected map are defined relative to it, so that is
the default and it must stay. ``--joint-map measured_20261201_so101`` (``TRUE_MAP``, the corrected map, the real arm's
geometry since 2026-12-01) gives the same quantities under the corrected map instead: a level link then reads about
zero, and ``summary`` recomputes every recorded reading from its servo positions and writes ``summary_<map>.json``
(never ``summary.json``).
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "simulation_code/model/bench_pick_replace_v1_so101_servo_lift100/scene_bench_pick_replace_v1.xml"
OUT = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/level_check_20261130"
JOINT_MAP = "measured_20260908b_so101"      # the map the level check measured; `read` and `summary` default to it
TRUE_MAP = "measured_20261201_so101"        # the corrected map it produced: where the arm really is (tools/level_jog.py)
LINKS = ("upper_arm", "lower_arm", "wrist")
CHAIN = dict(upper_arm=("shoulder_lift",), lower_arm=("shoulder_lift", "elbow_flex"), wrist=("shoulder_lift", "elbow_flex", "wrist_flex"))


def model():
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(SCENE))
    return mujoco, m, mujoco.MjData(m)


def link_pitch_deg(mj, m, d, qpos6) -> dict[str, float]:
    """Pitch of each link's reference direction (the one that points forward and level at the model's zero pose),
    in the arm's own vertical plane, in degrees. Positive = the forward end is raised."""
    d.qpos[:] = m.qpos0
    mj.mj_forward(m, d)
    zero = {name: d.xmat[m.body(name).id].reshape(3, 3).copy() for name in LINKS}
    d.qpos[:6] = qpos6
    mj.mj_forward(m, d)
    out = {}
    for name in LINKS:
        v = d.xmat[m.body(name).id].reshape(3, 3) @ zero[name].T @ np.array([0.0, 1.0, 0.0])
        pan = d.xmat[m.body("shoulder").id].reshape(3, 3) @ zero_shoulder(mj, m).T @ np.array([0.0, 1.0, 0.0])
        forward = np.array([pan[0], pan[1], 0.0]) / np.hypot(pan[0], pan[1])
        out[name] = float(np.degrees(np.arctan2(v[2], v @ forward)))
    return out


_ZERO_SHOULDER = None


def zero_shoulder(mj, m):
    global _ZERO_SHOULDER
    if _ZERO_SHOULDER is None:
        d = mj.MjData(m)
        mj.mj_forward(m, d)
        _ZERO_SHOULDER = d.xmat[m.body("shoulder").id].reshape(3, 3).copy()
    return _ZERO_SHOULDER


def qpos_under(joint_map: str, physical_normalized) -> np.ndarray:
    """Simulator joint angles (rad) of servo readings (normalized units) under a named joint map."""
    from so_arm101_v2.contracts.joint_map import load_joint_map
    from so_arm101_v2.contracts.physical import physical_normalized_to_act
    return np.asarray(load_joint_map(joint_map).act_to_mujoco(physical_normalized_to_act(np.asarray(physical_normalized, dtype=np.float32))), dtype=float)


def residual(deg: float) -> float:
    """Distance to the nearest multiple of 90 degrees, signed."""
    return float((deg + 45.0) % 90.0 - 45.0)


def joint_signs(mj, m, d) -> dict[str, float]:
    """d(link pitch) / d(joint angle) for the three pitch joints: +1 or -1 (their axes are parallel)."""
    base = np.zeros(6)
    p0 = link_pitch_deg(mj, m, d, base)["wrist"]
    signs = {}
    for joint in ("shoulder_lift", "elbow_flex", "wrist_flex"):
        q = base.copy()
        q[m.joint(joint).id] = np.radians(1.0)
        signs[joint] = float(np.sign(link_pitch_deg(mj, m, d, q)["wrist"] - p0))
    return signs


def read_arm(port: str, samples: int):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from so_arm101_v2.contracts.coordinates import JOINT_NAMES
    from so_arm101_v2.contracts.physical_io import assert_pinned_calibration, connect_read_only, disconnect_read_only
    robot = SO101Follower(SO101FollowerConfig(id="None", port=port, cameras={}, use_degrees=False))
    assert_pinned_calibration(robot)
    rows, raws = [], []
    connect_read_only(robot)
    try:
        torque = {n: int(robot.bus.read("Torque_Enable", n, normalize=False)) for n in JOINT_NAMES}
        for _ in range(samples):
            norm = robot.bus.sync_read("Present_Position")
            raw = robot.bus.sync_read("Present_Position", normalize=False)
            rows.append([float(norm[n]) for n in JOINT_NAMES])
            raws.append([int(raw[n]) for n in JOINT_NAMES])
            time.sleep(0.05)
    finally:
        disconnect_read_only(robot)
    return list(JOINT_NAMES), np.median(rows, axis=0), np.median(raws, axis=0), np.ptp(raws, axis=0), torque


def cmd_read(args) -> int:
    names, norm, raw, spread, torque = read_arm(args.port, args.samples)
    qpos = qpos_under(args.joint_map, norm)
    mj, m, d = model()
    pitch = link_pitch_deg(mj, m, d, qpos)
    record = dict(
        experiment="70", step=args.step, link=args.link, note=args.note, timestamp=datetime.now(timezone.utc).isoformat(),
        joint_map=args.joint_map, joint_names=names, physical_normalized=[round(float(v), 4) for v in norm],
        raw_ticks=[float(v) for v in raw], raw_tick_spread=[float(v) for v in spread], moving=bool(np.any(spread > 8)),
        torque_enable=torque, mujoco_qpos_deg=[round(float(np.degrees(v)), 3) for v in qpos],
        believed_pitch_deg={k: round(v, 3) for k, v in pitch.items()},
        believed_tilt_deg=round(residual(pitch[args.link]), 3),
        meaning="the link was truly level (bubble centred); believed_tilt_deg is what the simulator thinks its tilt is",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    dest = OUT / f"reading_{args.step}_{record['timestamp'][:19].replace(':', '')}.json"
    dest.write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(dict(file=str(dest.relative_to(ROOT)), **{k: record[k] for k in (
        "step", "link", "believed_tilt_deg", "believed_pitch_deg", "mujoco_qpos_deg", "moving", "torque_enable")})))
    return 0


def summarize(readings: list[dict], signs: dict[str, float]) -> dict:
    """Joint-zero errors, in joint degrees: how much more the joint map reports than the joint truly has.
    Link tilts are accumulated errors, so each joint's error is its link's tilt minus the tilt of the link before."""
    per_link = {}
    for link in LINKS:
        values = [r["believed_tilt_deg"] for r in readings if r["link"] == link and not r.get("moving")]
        per_link[link] = dict(n=len(values), readings=values, mean=float(np.mean(values)) if values else None,
                              spread=float(np.ptp(values)) if values else None)
    joints, previous = {}, 0.0
    for link, joint in zip(LINKS, ("shoulder_lift", "elbow_flex", "wrist_flex")):
        mean = per_link[link]["mean"]
        if mean is None or previous is None:
            joints[joint], previous = None, None
            continue
        joints[joint] = round(signs[joint] * (mean - previous), 3)
        previous = mean
    worst = max((abs(v) for v in joints.values() if v is not None), default=None)
    return dict(per_link=per_link, joint_zero_error_deg=joints, signs=signs, largest_abs_deg=worst,
                within_3_deg=(worst is not None and worst <= 3.0 and all(v is not None for v in joints.values())),
                rule="all three within 3 degrees = inside the range experiment 51 randomized; larger = correct the joint map")


def under_map(reading: dict, joint_map: str, mj, m, d) -> dict:
    """The reading as it would have been recorded under ``joint_map``: same servo positions, tilt recomputed."""
    if reading["joint_map"] == joint_map:
        return reading
    pitch = link_pitch_deg(mj, m, d, qpos_under(joint_map, reading["physical_normalized"]))
    return dict(reading, joint_map=joint_map, believed_pitch_deg={k: round(v, 3) for k, v in pitch.items()},
                believed_tilt_deg=round(residual(pitch[reading["link"]]), 3), recomputed_from=reading["joint_map"])


def cmd_summary(args) -> int:
    readings = [json.loads(p.read_text()) for p in sorted(OUT.glob("reading_*.json"))]
    latest = {}
    for r in readings:                       # a step read twice keeps its last reading
        latest[r["step"]] = r
    mj, m, d = model()
    out = summarize([under_map(r, args.joint_map, mj, m, d) for r in latest.values()], joint_signs(mj, m, d))
    if args.joint_map == JOINT_MAP:          # the record the corrected map was derived from
        (OUT / "summary.json").write_text(json.dumps(out, indent=2) + "\n")
    else:
        out = dict(joint_map=args.joint_map, **out)
        (OUT / f"summary_{args.joint_map}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    r = sub.add_parser("read")
    r.add_argument("--link", required=True, choices=LINKS)
    r.add_argument("--step", required=True)
    r.add_argument("--note", default="")
    r.add_argument("--port", default="/dev/ttyACM0")
    r.add_argument("--samples", type=int, default=20)
    r.set_defaults(func=cmd_read)
    s = sub.add_parser("summary")
    for q in (r, s):
        q.add_argument("--joint-map", default=JOINT_MAP, choices=(JOINT_MAP, TRUE_MAP),
                       help=f"default {JOINT_MAP}: the map the level check measured (keep it for the record); {TRUE_MAP} = true geometry")
    s.set_defaults(func=cmd_summary)
    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
