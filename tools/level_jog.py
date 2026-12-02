#!/usr/bin/env python3
"""Experiment 70, motorised: hold the arm at a named pose and jog one joint in small steps.

The arm moves. Every command goes through the bench gate (``bench_hold_decision``: joint ranges, the shoulder floor,
the relative limit) and is ramped at 0.5 units per 1/30 s with the command never more than 10 units ahead of the
measured pose (19.5 with --strong), as the runner's approach is. On top of that: a servo-voltage check, a
table-clearance check of the whole path in the simulator before anything is sent, a stall stop (no progress for 2 s),
and a 40 s timeout. A refused or stopped move re-seeds every goal to the present pose (torque stays on, the arm does
not drop).

Joint map (changed 2026-12-02). Everything here that concerns where the arm really is uses the corrected map
``measured_20261201_so101`` (``level_check.TRUE_MAP``): the gate's joint limits, the clearance check, the named poses
and every angle printed. Until then this tool used the map the level check was measuring
(``measured_20260908b_so101``), so its gate refused wrist-flex readings the arm can reach, and its clearance was
computed from geometry up to 55 mm too high (the "upper arm flat" pose it believed 70 mm above the table was 15 mm
above it). ``tools/level_check.py`` keeps the old map for its readings; ``status`` prints the old-map angles as
``old_map_qpos_deg``.

Only shoulder lift, elbow and wrist flex are commanded. Pan, wrist roll and the gripper keep the value they had when
torque was first enabled.

  tools/level_jog.py plan --step u1            what a move would do, nothing sent (works without the arm powered: --from-rest)
  tools/level_jog.py goto --step u1            enable torque if needed, move to the step's pose, hold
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
from so_arm101_v2.physical.clearance import MOVING_BODIES as CLEARANCE_BODIES, lowest_point_m  # noqa: E402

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
TRUE_MAP = LC.TRUE_MAP                          # where the arm really is: gate limits, clearance, poses, read-outs
MOVING_BODIES = CLEARANCE_BODIES
# Two poses are defined by SERVO READINGS (normalized units of lift, elbow, wrist flex), not by angles: they are where
# the arm was, whatever map was believed at the time.
#   rest: the folded pose the arm is parked in before tools/torque_off.py (on 2026-12-01: -84, 83, 67 degrees of the
#     old map). With torque off the arm lies on the table there (the gripper on a mousepad), every gear on the other
#     side of its play; the corrected map's kinematics put its lowest point 15 mm BELOW the table (notes/level-check-
#     20261201.md), so its height is not checked against the table: see path_clearance.
#   survey_nov: the survey pose of the November live runs (the old scenes' viewing pose, -64.4, 40.7, 84.4 old-map
#     degrees), where the ruler measured the gripper 75 mm above the table on 2026-12-01 (corrected map: 76 mm).
REST_PHYSICAL = (-87.52, 99.40, 49.09)
SURVEY_NOV_PHYSICAL = (-67.68, 56.04, 66.39)
REST_START_PHYSICAL = (0.493, -88.03, 100.0, 49.98, -0.634, 12.727)   # gravity rest, torque off: what --from-rest assumes


def _pitch_deg(physical_pitch) -> tuple[float, float, float]:
    """True joint angles (degrees) of lift, elbow and wrist-flex servo readings, through the corrected map."""
    physical = np.zeros(6)
    physical[1:4] = physical_pitch
    qpos = load_joint_map(TRUE_MAP).act_to_mujoco(physical_normalized_to_act(physical.astype(np.float32)))
    return tuple(round(float(v), 2) for v in np.degrees(np.asarray(qpos, dtype=np.float64)[1:4]))


# Named poses: TRUE joint angles in degrees (lift, elbow, wrist flex), i.e. simulator angles under the corrected map.
# u: upper arm flat forward (lift 90) with the forearm up-and-forward and the gripper folded up (shortest lever).
# f: forearm level at three upper-arm angles. w: wrist block level at three forearm angles. With the corrected map the
# links are level at these poses as written (to about a degree), where on 2026-12-01 the same numbers under the old map
# put the arm 9.7 / 8.3 / -17.4 degrees away and the jog found the difference. f3 asks for a 12 degree lean, not 30: the
# soft shoulder sags by about 13 under that load (so -28 on the elbow brings the forearm level), and on 2026-11-30, at a
# true lean of about 55 (45 as then believed), the shoulder servo cut out and the arm dropped.
POSES = dict(u1=(90, -88, -70), u2=(90, -88, -70), u3=(90, -88, -70), f1=(-35, 35, 0), f2=(0, 0, 0), f3=(12, -28, 0),
             w1=(0, 0, 0), w2=(0, -25, 25), w3=(0, 25, -25), home=(0, 0, 0),
             survey=_pitch_deg(SURVEY_NOV_PHYSICAL),      # the survey pose of the November live runs (-54.7, 49.0, 67.0 true)
             survey_m1201=(-64.36, 40.68, 84.44),         # the designed survey pose of the corrected scene (viewing_qpos of ..._rel30_m1201)
             rest=_pitch_deg(REST_PHYSICAL))              # the folded rest pose, for parking (-74.3, 91.3, 49.5 true)
JOG_JOINT = dict(u="shoulder_lift", f="elbow_flex", w="wrist_flex")


class Refused(RuntimeError):
    pass


def jm(name: str | None = None):
    """The corrected joint map (the real arm's geometry); another map only by name, for the level-check record."""
    return load_joint_map(name or TRUE_MAP)


def physical_from_qpos(qpos6, joint_map: str | None = None) -> np.ndarray:
    return np.asarray(act_to_physical_normalized(jm(joint_map).mujoco_to_act(np.asarray(qpos6, dtype=np.float64))), dtype=np.float64)


def qpos_from_physical(physical, joint_map: str | None = None) -> np.ndarray:
    return np.asarray(jm(joint_map).act_to_mujoco(physical_normalized_to_act(np.asarray(physical, dtype=np.float32))), dtype=np.float64)


def min_clearance(mj, m, d, qpos6) -> float:
    """Lowest point of the moving links above the table at TRUE joint angles (so101_v2.physical.clearance)."""
    d.qpos[:] = m.qpos0
    d.qpos[:6] = qpos6
    mj.mj_forward(m, d)
    return lowest_point_m(mj, m, d, MOVING_BODIES)


def path_clearance(start_qpos, goal_qpos, samples: int = 24, end_min: float = MIN_CLEAR_M, *, end_at_rest: bool = False) -> dict:
    """Lowest point of the moving links along the straight joint-space path, in the simulator (true joint angles).

    A path may start low (the rest pose) but may never go lower than it starts, and must be above the limit from the
    point it first clears it. ``end_at_rest`` is for parking: the rest pose is where the arm lies on the table with
    torque off, and the kinematics put it BELOW the table (gear play and flex under the reversed load), so its own
    height says nothing. The rule there is the mirror of leaving it: the path must be lowest at an end (nothing along
    it more than 2 mm lower than the rest pose itself, or than where it starts if that is lower still, as when the arm
    is taken from the torque-off rest to the parked rest), and the caller must be going to the rest pose.
    """
    mj, m, d = LC.model()
    lows = [min_clearance(mj, m, d, start_qpos + (goal_qpos - start_qpos) * s) for s in np.linspace(0.0, 1.0, samples)]
    out = dict(start_m=round(lows[0], 4), lowest_m=round(min(lows), 4), end_m=round(lows[-1], 4))
    if end_at_rest:
        return dict(out, rule="end_at_rest", ok=bool(min(lows) >= min(lows[0], lows[-1]) - 0.002))
    floor = min(MIN_CLEAR_M, lows[0]) - 0.002
    return dict(out, ok=bool(min(lows) >= min(floor, end_min) and lows[-1] >= end_min))


def is_rest(pitch_deg) -> bool:
    return bool(np.allclose(np.asarray(pitch_deg, dtype=np.float64), POSES["rest"], atol=0.01))


def clearance_for(start_qpos, goal_qpos, label: str, pitch_deg) -> dict:
    """The clearance rule for a move: the rest rule only for the move labelled rest that really goes to the rest pose."""
    return path_clearance(start_qpos, goal_qpos, end_at_rest=(label == "rest" and is_rest(pitch_deg)))


def gate(measured_act, target_physical, calibration, final_physical=None):
    """The bench gate on one ramp command. ``final_physical`` is where the ramp is going: with it, a joint counts as
    not driven only if the move's end is where the joint already is (added 2026-12-02: judged from the ramp command
    alone, a joint that tracks within a step and a half could be walked through its range limit, and the plan, which
    assumes perfect tracking, never saw the refusal the lagging arm then met)."""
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
    if final_physical is not None:
        untouched = untouched & (np.abs(np.asarray(final_physical) - measured) <= 1.5)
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
        gate(physical_normalized_to_act(measured.astype(np.float32)), command, calibration, target_physical)
        previous = measured = command
        steps += 1
        if steps > 4000:
            raise Refused("the planned ramp does not end")
    return dict(steps=steps, seconds=round(steps / HZ, 1))


def load_state() -> dict | None:
    """The last goal. ``goal_pitch_deg`` is always returned in TRUE degrees: a state written before 2026-12-02 (no
    ``joint_map`` key, old-map degrees) is converted through the servo readings it stood for, so the goal is the same
    physical pose and a jog from it moves by the angle asked."""
    if not STATE.exists():
        return None
    state = json.loads(STATE.read_text())
    written_under = state.get("joint_map", LC.JOINT_MAP)
    if written_under != TRUE_MAP:
        qpos = qpos_from_physical(state["fixed_physical"], written_under)
        qpos[1:4] = np.radians(state["goal_pitch_deg"])
        true_qpos = qpos_from_physical(physical_from_qpos(qpos, written_under))
        state = dict(state, goal_pitch_deg=[float(v) for v in np.degrees(true_qpos[1:4])], joint_map=TRUE_MAP, converted_from=written_under)
    return state


def write_state(fixed_physical, pitch_deg, label: str) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(dict(fixed_physical=[float(v) for v in fixed_physical], goal_pitch_deg=[float(v) for v in pitch_deg],
                                     label=label, joint_map=TRUE_MAP, at=time.time())) + "\n")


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
            gate(physical_normalized_to_act(measured.astype(np.float32)), command, calibration, target_physical)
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
            measured, engaged = np.asarray(REST_START_PHYSICAL, dtype=np.float64), False
        fixed = np.asarray(state["fixed_physical"], dtype=np.float64) if (state and engaged) else measured.copy()
        target, goal_qpos = target_for(pitch_deg, fixed)
        clearance = clearance_for(qpos_from_physical(measured), goal_qpos, label, pitch_deg)
        plan = dict(label=label, joint_map=TRUE_MAP, pitch_deg=[float(v) for v in pitch_deg], torque_was_on=engaged,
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
        write_state(fixed, pitch_deg, label)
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
                    joint_map=TRUE_MAP,
                    measured_qpos_deg=[round(float(v), 2) for v in np.degrees(qpos_from_physical(measured))],
                    old_map_qpos_deg=[round(float(v), 2) for v in np.degrees(qpos_from_physical(measured, LC.JOINT_MAP))])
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
