#!/usr/bin/env python3
"""Experiment 70, motorised: hold the arm at a level-check pose and jog one joint in small steps.

The arm moves. Every command goes through the bench gate (``bench_hold_decision``: joint ranges, the shoulder floor,
the relative limit) and is ramped at 0.5 units per 1/30 s with the command never more than 10 units ahead of the
measured pose, as the runner's approach is. On top of that: a servo-voltage check, a table-clearance check of the
whole path in the simulator before anything is sent, a stall stop (no progress for 2 s), and a 40 s timeout. A
refused or stopped move re-seeds every goal to the present pose (torque stays on, the arm does not drop).

Only shoulder lift, elbow and wrist flex are commanded. Pan, wrist roll and the gripper keep the value they had when
torque was first enabled.

  tools/level_jog.py plan --step u1            what a move would do, nothing sent (works without the arm powered: --from-rest)
  tools/level_jog.py goto --step u1            enable torque if needed, move to the step's believed-level pose, hold
  tools/level_jog.py jog --joint elbow_flex --deg -0.5     move one joint by a small angle (at most 3 degrees), hold
  tools/level_jog.py status                    measured pose, goal, torque
Park with the runner's approach and tools/torque_off.py (never cut torque away from the rest pose).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import level_check as LC  # noqa: E402
from so_arm101_v2.contracts.coordinates import JOINT_NAMES  # noqa: E402
from so_arm101_v2.contracts.joint_map import load_joint_map  # noqa: E402
from so_arm101_v2.contracts.physical import (  # noqa: E402
    act_to_physical_normalized, bench_hold_decision, load_physical_calibration, physical_normalized_to_act)

STATE = LC.OUT / "jog_state.json"
LOG = LC.OUT / "jog_log.jsonl"
SHOULDER_FLOOR = -92.0
MAX_STEP, LEAD_CAP, RELATIVE = 0.5, 10.0, 10.01
HZ = 30.0
PITCH = (1, 2, 3)                               # shoulder_lift, elbow_flex, wrist_flex
MAX_JOG_DEG = 3.0
MIN_CLEAR_M = 0.030
MAX_TEMP_C = 50      # servo's own sensor. On 2026-11-30 the shoulder servo, held at 45-73% load for most of an hour with no
                     # temperature check, softened the printed part around it (PLA softens at about 55-60 C).
MOVING_BODIES = ("lower_arm", "wrist", "gripper", "wrist_camera_mount", "moving_jaw_so101_v1")
# Believed-level poses, degrees in the simulator's joints (lift, elbow, wrist flex). u: upper arm flat forward with the
# forearm up-and-forward and the gripper folded up (shortest lever). f: forearm level at three upper-arm angles.
# w: wrist block level at three forearm angles. f3 asks for a 12 degree lean, not 30: the soft shoulder sags to about 25
# under the load, and at a measured 45 on 2026-11-30 the shoulder servo cut out and the arm dropped.
POSES = dict(u1=(90, -88, -70), u2=(90, -88, -70), u3=(90, -88, -70), f1=(-35, 35, 0), f2=(0, 0, 0), f3=(12, -28, 0),
             w1=(0, 0, 0), w2=(0, -25, 25), w3=(0, 25, -25), home=(0, 0, 0),
             survey=(-64.4, 40.7, 84.4),     # the survey pose of the November live runs, for the ruler check of 2026-12-01
             rest=(-84, 83, 67))     # the folded gravity-rest pose, for parking before tools/torque_off.py
JOG_JOINT = dict(u="shoulder_lift", f="elbow_flex", w="wrist_flex")


class Refused(RuntimeError):
    pass


def jm():
    return load_joint_map(LC.JOINT_MAP)


def physical_from_qpos(qpos6) -> np.ndarray:
    return np.asarray(act_to_physical_normalized(jm().mujoco_to_act(np.asarray(qpos6, dtype=np.float64))), dtype=np.float64)


def qpos_from_physical(physical) -> np.ndarray:
    return np.asarray(jm().act_to_mujoco(physical_normalized_to_act(np.asarray(physical, dtype=np.float32))), dtype=np.float64)


def min_clearance(mj, m, d, qpos6) -> float:
    d.qpos[:] = m.qpos0
    d.qpos[:6] = qpos6
    mj.mj_forward(m, d)
    low = np.inf
    for g in range(m.ngeom):
        if m.geom_type[g] != mj.mjtGeom.mjGEOM_MESH or m.body(m.geom_bodyid[g]).name not in MOVING_BODIES:
            continue
        mid = m.geom_dataid[g]
        verts = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        low = min(low, float((verts @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].min()))
    return low


def path_clearance(start_qpos, goal_qpos, samples: int = 24, end_min: float = MIN_CLEAR_M) -> dict:
    """Lowest point of the moving links along the straight joint-space path, in the simulator."""
    mj, m, d = LC.model()
    lows = [min_clearance(mj, m, d, start_qpos + (goal_qpos - start_qpos) * s) for s in np.linspace(0.0, 1.0, samples)]
    # The rest pose itself sits close to the table; a path may start low but may never go lower than it starts,
    # and must be above the limit from the point it first clears it.
    floor = min(MIN_CLEAR_M, lows[0]) - 0.002
    return dict(start_m=round(lows[0], 4), lowest_m=round(min(lows), 4), end_m=round(lows[-1], 4), ok=bool(min(lows) >= min(floor, end_min) and lows[-1] >= end_min))


def gate(measured_act, target_physical, calibration):
    decision = bench_hold_decision(measured_act, physical_normalized_to_act(np.asarray(target_physical, dtype=np.float32)),
                                   shoulder_floor=SHOULDER_FLOOR, joint_map=jm(), max_relative_target=RELATIVE,
                                   calibration=calibration, hold_on_any_mask=True)
    if not decision.held:
        return decision
    # As the approach does: a range mask is tolerated on a joint only while it is NOT being driven further out, i.e.
    # its command equals (within a ramp step) where it already is. The relative limit is never tolerated.
    masks = decision.evaluation
    clipped = np.asarray(masks.act_clip_mask) | np.asarray(masks.physical_clip_mask) | np.asarray(masks.mujoco_clip_mask)
    measured = act_to_physical_normalized(np.asarray(measured_act, dtype=np.float32))
    untouched = np.abs(np.asarray(target_physical) - measured) <= 1.5
    # Rising from below the shoulder floor (the rest pose can sit a few units under it; rule approved 2026-11-12 for the
    # runner's approach): a command that does not go lower than the arm already is counts as untouched.
    if measured[1] < SHOULDER_FLOOR and float(np.asarray(target_physical)[1]) >= measured[1] - 0.01:
        untouched = untouched.copy(); untouched[1] = True
    if np.any(masks.relative_limit_mask) or np.any(clipped & ~untouched):
        raise Refused(f"gate refused the command: {decision.hold_reason}")
    return decision


def next_command(measured, previous, target) -> np.ndarray:
    step = np.clip(target - previous, -MAX_STEP, MAX_STEP)
    command = previous + step
    return np.clip(command, measured - LEAD_CAP, measured + LEAD_CAP)


def simulate(start_physical, target_physical, calibration) -> dict:
    """The ramp with perfect tracking, through the gate, nothing sent."""
    measured = np.asarray(start_physical, dtype=np.float64).copy()
    previous = measured.copy()
    steps = 0
    while np.max(np.abs(target_physical - previous)) > 1e-6:
        command = next_command(measured, previous, target_physical)
        gate(physical_normalized_to_act(measured.astype(np.float32)), command, calibration)
        previous = measured = command
        steps += 1
        if steps > 4000:
            raise Refused("the planned ramp does not end")
    return dict(steps=steps, seconds=round(steps / HZ, 1))


def load_state() -> dict | None:
    return json.loads(STATE.read_text()) if STATE.exists() else None


def log(record: dict) -> None:
    LC.OUT.mkdir(parents=True, exist_ok=True)
    with LOG.open("a") as handle:
        handle.write(json.dumps(dict(at=time.strftime("%Y-%m-%dT%H:%M:%S%z"), **record)) + "\n")


def connect(port: str):
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig
    from so_arm101_v2.contracts.physical_io import assert_pinned_calibration, connect_read_only
    robot = SO101Follower(SO101FollowerConfig(id="None", port=port, cameras={}, max_relative_target=20.0, use_degrees=False))
    assert_pinned_calibration(robot)
    connect_read_only(robot)
    return robot


def read_physical(robot) -> np.ndarray:
    present = robot.bus.sync_read("Present_Position")
    values = np.asarray([float(present[n]) for n in JOINT_NAMES], dtype=np.float64)
    if not np.all(np.isfinite(values)):
        raise Refused("nonfinite joint reading")
    return values


def temperatures(robot) -> dict:
    values = robot.bus.sync_read("Present_Temperature", normalize=False)
    return {n: int(values[n]) for n in JOINT_NAMES}


def torque_on(robot) -> bool:
    return all(int(robot.bus.read("Torque_Enable", n, normalize=False)) == 1 for n in JOINT_NAMES)


def seed_goals(robot, physical) -> None:
    robot.bus.sync_write("Goal_Position", {name: float(v) for name, v in zip(JOINT_NAMES, physical)})


def send(robot, physical) -> None:
    returned = robot.send_action({f"{name}.pos": float(v) for name, v in zip(JOINT_NAMES, physical)})
    sent = np.asarray([float(returned[f"{name}.pos"]) for name in JOINT_NAMES])
    if not np.allclose(sent, physical, atol=1e-5, rtol=0):
        raise Refused(f"driver modified the command {np.round(physical, 3).tolist()} -> {np.round(sent, 3).tolist()}")


def ramp(robot, target_physical, calibration, timeout_s: float = 40.0) -> dict:
    measured = read_physical(robot)
    previous = measured.copy()
    started = time.monotonic()
    best, best_at, steps = np.inf, started, 0
    try:
        while True:
            t = time.monotonic()
            measured = read_physical(robot)
            remaining = float(np.max(np.abs(target_physical - previous)))
            if remaining <= 1e-6:
                break
            error = float(np.max(np.abs(target_physical - measured)))
            if error < best - 0.3:
                best, best_at = error, t
            if t - best_at > 2.0:
                raise Refused(f"stalled: no progress for 2 s, {error:.1f} units from the target")
            if t - started > timeout_s:
                raise Refused(f"timed out after {timeout_s:.0f} s")
            command = next_command(measured, previous, target_physical)
            gate(physical_normalized_to_act(measured.astype(np.float32)), command, calibration)
            send(robot, command)
            previous = command
            steps += 1
            time.sleep(max(0.0, 1.0 / HZ - (time.monotonic() - t)))
    except Exception:
        seed_goals(robot, read_physical(robot))          # stop pushing; torque stays on
        raise
    time.sleep(0.8)
    measured = read_physical(robot)
    return dict(steps=steps, seconds=round(time.monotonic() - started, 2),
                measured_physical=[round(float(v), 2) for v in measured],
                goal_minus_measured={n: round(float(target_physical[i] - measured[i]), 2) for i, n in enumerate(JOINT_NAMES) if i in PITCH})


def target_for(qpos_pitch_deg, fixed_physical) -> tuple[np.ndarray, np.ndarray]:
    """(target in physical units, target as simulator qpos): pitch joints from the pose, the rest held where they are."""
    qpos = qpos_from_physical(fixed_physical)
    for index, deg in zip(PITCH, qpos_pitch_deg):
        qpos[index] = np.radians(deg)
    target = np.asarray(fixed_physical, dtype=np.float64).copy()
    pitched = physical_from_qpos(qpos)
    for index in PITCH:
        target[index] = pitched[index]
    return target, qpos


def do_move(args, pitch_deg, label: str, *, send_it: bool) -> dict:
    calibration = load_physical_calibration()
    state = load_state()
    robot = None
    if send_it or not args.from_rest:
        robot = connect(args.port)
    try:
        if robot is not None:
            measured = read_physical(robot)
            engaged = torque_on(robot)
        else:
            measured, engaged = physical_from_qpos(np.radians([0, -84.5, 83.6, 67.9, -92, 4])), False
        fixed = np.asarray(state["fixed_physical"], dtype=np.float64) if (state and engaged) else measured.copy()
        target, goal_qpos = target_for(pitch_deg, fixed)
        # The rest pose sits 8 mm above the table in the simulator (the folded gripper); parking may end there.
        clearance = path_clearance(qpos_from_physical(measured), goal_qpos, end_min=0.005 if label == "rest" else MIN_CLEAR_M)
        plan = dict(label=label, pitch_deg=[float(v) for v in pitch_deg], torque_was_on=engaged,
                    measured_physical=[round(float(v), 2) for v in measured], target_physical=[round(float(v), 2) for v in target],
                    clearance=clearance)
        if not clearance["ok"]:
            raise Refused(f"the path comes within {clearance['lowest_m'] * 1000:.0f} mm of the table")
        plan["ramp"] = simulate(measured, target, calibration)
        if not send_it:
            return dict(planned=plan)
        from so_arm101_v2.physical.lerobot_backend import check_servo_voltage
        plan["voltage"] = check_servo_voltage(robot)
        plan["temperature_c"] = temperatures(robot)
        if max(plan["temperature_c"].values()) >= MAX_TEMP_C and label != "rest":
            raise Refused(f"a servo is at {max(plan['temperature_c'].values())} C (limit {MAX_TEMP_C}): park the arm and let it cool")
        if not engaged:
            seed_goals(robot, measured)                   # goal = present pose, then torque: no jump
            robot.bus.enable_torque()
        result = ramp(robot, target, calibration)
        result["temperature_c"] = temperatures(robot)
        STATE.parent.mkdir(parents=True, exist_ok=True)
        STATE.write_text(json.dumps(dict(fixed_physical=[float(v) for v in fixed], goal_pitch_deg=[float(v) for v in pitch_deg],
                                         label=label, at=time.time())) + "\n")
        out = dict(moved=plan, result=result)
        log(out)
        return out
    except Refused as exc:
        log(dict(refused=str(exc), label=label))
        raise
    finally:
        if robot is not None and robot.bus.is_connected:
            robot.bus.disconnect(disable_torque=False)


def cmd_plan(args):
    return do_move(args, POSES[args.step], args.step, send_it=False)


def cmd_goto(args):
    return do_move(args, POSES[args.step], args.step, send_it=True)


def cmd_jog(args):
    if abs(args.deg) > MAX_JOG_DEG:
        raise Refused(f"a jog is at most {MAX_JOG_DEG} degrees")
    state = load_state()
    if not state:
        raise Refused("no goal to jog from: run goto first")
    pitch = list(state["goal_pitch_deg"])
    pitch[("shoulder_lift", "elbow_flex", "wrist_flex").index(args.joint)] += args.deg
    return do_move(args, pitch, f"{state['label']} jog {args.joint} {args.deg:+.2f}", send_it=True)


def cmd_status(args):
    robot = connect(args.port)
    try:
        measured = read_physical(robot)
        load = robot.bus.sync_read("Present_Load", normalize=False)
        return dict(measured_physical=[round(float(v), 2) for v in measured], torque_on=torque_on(robot), state=load_state(),
                    load={n: int(load[n]) for n in JOINT_NAMES}, temperature_c=temperatures(robot),
                    measured_qpos_deg=[round(float(v), 2) for v in np.degrees(qpos_from_physical(measured))])
    finally:
        robot.bus.disconnect(disable_torque=False)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", default="/dev/ttyACM0")
    p.add_argument("--strong", action="store_true", help="let the command lead the measured pose by up to 19.5 units (gate limit 20, the runner's own) instead of 10: more servo force, for lifting out of a stretched pose (user, 2026-11-30)")
    sub = p.add_subparsers(dest="command", required=True)
    for name, func in (("plan", cmd_plan), ("goto", cmd_goto)):
        s = sub.add_parser(name)
        s.add_argument("--step", required=True, choices=sorted(POSES))
        s.add_argument("--from-rest", action="store_true", help="plan only: assume the gravity rest pose instead of reading the arm")
        s.set_defaults(func=func)
    j = sub.add_parser("jog")
    j.add_argument("--joint", required=True, choices=("shoulder_lift", "elbow_flex", "wrist_flex"))
    j.add_argument("--deg", required=True, type=float)
    j.set_defaults(func=cmd_jog, from_rest=False)
    sub.add_parser("status").set_defaults(func=cmd_status)
    args = p.parse_args(argv)
    if args.strong:
        global LEAD_CAP, RELATIVE
        LEAD_CAP, RELATIVE = 19.5, 20.0
    try:
        print(json.dumps(args.func(args)))
        return 0
    except Refused as exc:
        print(json.dumps(dict(refused=str(exc))))
        return 3


if __name__ == "__main__":
    sys.exit(main())
