#!/usr/bin/env python3
"""Experiment 70: one process that stays connected to the arm, so a nudge takes a second instead of ten.

Same gate, ramp, clearance check, load and temperature limits as tools/level_jog.py (it calls that module). Commands
are single lines written to a FIFO; each answer is one JSON line in the answers file. Use tools/lv:

Since 2026-12-02 the gate, the clearance check, the named poses and the angles and tilts in every answer use the
corrected joint map (measured_20261201_so101): ``lift``/``elbow``/``wrist`` and ``tilt_*`` are TRUE, and a level link
reads about 0 (or a multiple of 90). The tilt the old map believes is reported next to them as ``old_map_tilt_*``; a
level-check reading (``read``) is still recorded under the old map, as tools/level_check.py defines it, with the true
tilt added as ``true_tilt_deg``.

  tools/lv goto f1                 move to a step's pose (enables torque if needed)
  tools/lv seek elbow_flex 19      jog that joint until its link's TRUE tilt is the target (deg)
  tools/lv nudge elbow_flex 1      raise the far end of that joint's link by 1 degree of MEASURED movement (negative lowers)
  tools/lv read lower_arm f1 note  record a level-check reading (tools/level_check.py format)
  tools/lv status
  tools/lv rest                    drive to the rest pose and cut torque
  tools/lv quit                    rest, then exit

Idle for IDLE_S with torque on, or any servo at the temperature limit: the server parks the arm by itself.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
import traceback

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import level_check as LC  # noqa: E402
import level_jog as J  # noqa: E402
from so_arm101_v2.contracts.coordinates import JOINT_NAMES  # noqa: E402
from so_arm101_v2.contracts.physical import load_physical_calibration  # noqa: E402

FIFO = LC.OUT / "server.fifo"
ANSWERS = LC.OUT / "server_answers.jsonl"
IDLE_S = 300.0
MAX_SHOULDER_LOAD = 650
PITCH_JOINTS = ("shoulder_lift", "elbow_flex", "wrist_flex")
REST_MAX_LIFT, REST_MIN_ELBOW = -85.0, 85.0          # as tools/torque_off.py


class Server:
    def __init__(self, port: str) -> None:
        J.LEAD_CAP, J.RELATIVE = 19.5, 20.0            # the --strong setting: needed to lift this arm at 5 V
        self.calibration = load_physical_calibration()
        self.robot = J.connect(port)
        self.fixed = None
        self.pitch = None
        self.label = "start"
        self.last = time.monotonic()
        self.mj = LC.model()
        state = J.load_state()
        if state and J.torque_on(self.robot):             # taken over from tools/level_jog.py with the arm holding a pose
            self.fixed = np.asarray(state["fixed_physical"], dtype=np.float64)
            self.pitch = [float(v) for v in state["goal_pitch_deg"]]
            self.label = str(state["label"]).split(" ")[0]

    # ---- reading --------------------------------------------------------------------------------------------
    def snapshot(self) -> dict:
        physical = J.read_physical(self.robot)
        qpos = np.degrees(J.qpos_from_physical(physical))                                # true angles (corrected map)
        old_map_qpos = np.degrees(J.qpos_from_physical(physical, LC.JOINT_MAP))          # what the level check measured against
        load = self.robot.bus.sync_read("Present_Load", normalize=False)
        temps = J.temperatures(self.robot)
        return dict(physical=physical, qpos=qpos, old_map_qpos=old_map_qpos, torque=J.torque_on(self.robot), shoulder_load=abs(int(load["shoulder_lift"])),
                    hottest=max(temps.values()), temps=temps)

    @staticmethod
    def tilt(qpos, joint: str) -> float:
        return float(-np.sum(qpos[1:2 + PITCH_JOINTS.index(joint)]))

    def brief(self, s: dict) -> dict:
        old = s["old_map_qpos"]
        return dict(lift=round(float(s["qpos"][1]), 2), elbow=round(float(s["qpos"][2]), 2), wrist=round(float(s["qpos"][3]), 2),
                    tilt_upper=round(self.tilt(s["qpos"], "shoulder_lift"), 2), tilt_forearm=round(self.tilt(s["qpos"], "elbow_flex"), 2),
                    tilt_wrist=round(self.tilt(s["qpos"], "wrist_flex"), 2),
                    old_map_tilt_upper=round(self.tilt(old, "shoulder_lift"), 2), old_map_tilt_forearm=round(self.tilt(old, "elbow_flex"), 2),
                    old_map_tilt_wrist=round(self.tilt(old, "wrist_flex"), 2), joint_map=J.TRUE_MAP,
                    torque=s["torque"], shoulder_load=s["shoulder_load"], hottest_c=s["hottest"])

    # ---- moving ---------------------------------------------------------------------------------------------
    def move(self, pitch_deg, label: str) -> dict:
        s = self.snapshot()
        if s["hottest"] >= J.MAX_TEMP_C and label != "rest":
            raise J.Refused(f"a servo is at {s['hottest']} C (limit {J.MAX_TEMP_C})")
        if not s["torque"] or self.fixed is None:
            self.fixed = s["physical"].copy()
        target, goal_qpos = J.target_for(pitch_deg, self.fixed)
        clearance = J.clearance_for(J.qpos_from_physical(s["physical"]), goal_qpos, label, pitch_deg)
        if not clearance["ok"]:
            raise J.Refused(f"the path comes within {clearance['lowest_m'] * 1000:.0f} mm of the table")
        if not s["torque"]:
            from so_arm101_v2.physical.lerobot_backend import check_servo_voltage
            check_servo_voltage(self.robot)
            J.seed_goals(self.robot, s["physical"])
            self.robot.bus.enable_torque()
        result = J.ramp(self.robot, target, self.calibration)
        self.pitch, self.label = [float(v) for v in pitch_deg], label
        J.write_state(self.fixed, self.pitch, label)
        J.log(dict(server=True, label=label, pitch_deg=self.pitch, result=result))
        return result

    def move_physical(self, physical, label: str) -> dict:
        """Gated ramp of all six joints to servo readings; the pitch joints stay jog-able afterwards."""
        s = self.snapshot()
        if s["hottest"] >= J.MAX_TEMP_C:
            raise J.Refused(f"a servo is at {s['hottest']} C (limit {J.MAX_TEMP_C})")
        target = np.asarray(physical, dtype=np.float64)
        if target.shape != (6,) or not np.all(np.isfinite(target)) or np.any(np.abs(target) > 100):
            raise J.Refused("six servo readings between -100 and 100 are needed")
        goal_qpos = J.qpos_from_physical(target)
        clearance = J.path_clearance(J.qpos_from_physical(s["physical"]), goal_qpos)
        if not clearance["ok"]:
            raise J.Refused(f"the path comes within {clearance['lowest_m'] * 1000:.0f} mm of the table")
        if not s["torque"]:
            from so_arm101_v2.physical.lerobot_backend import check_servo_voltage
            check_servo_voltage(self.robot)
            J.seed_goals(self.robot, s["physical"])
            self.robot.bus.enable_torque()
        result = J.ramp(self.robot, target, self.calibration)
        self.fixed = target.copy()
        self.pitch, self.label = [float(v) for v in np.degrees(goal_qpos[1:4])], label
        J.write_state(self.fixed, self.pitch, label)
        J.log(dict(server=True, label=label, target_physical=[float(v) for v in target], result=result))
        return dict(pose="physical", measured_physical=result["measured_physical"], **self.brief(self.snapshot()))

    def frame(self, label: str) -> dict:
        import cv2
        from so_arm101_v2.physical.camera import FrameGrabber
        grabber = FrameGrabber(device=0, warmup=30)
        try:
            time.sleep(0.5)
            _, stamp, bgr = grabber.latest()
            bgr = bgr.copy()
            s = self.snapshot()
        finally:
            grabber.close()
        folder = LC.OUT / "frames"
        folder.mkdir(parents=True, exist_ok=True)
        name = f"{label}_{time.strftime('%Y%m%dT%H%M%S')}"
        cv2.imwrite(str(folder / f"{name}.png"), bgr)
        (folder / f"{name}.json").write_text(json.dumps(dict(label=label, frame=f"{name}.png", frame_unix=stamp, size=list(bgr.shape[:2][::-1]),
                                                             physical_normalized=[float(v) for v in s["physical"]], torque=s["torque"],
                                                             temperature_c=s["temps"]), indent=1) + "\n")
        return dict(frame=f"frames/{name}.png", physical=[round(float(v), 2) for v in s["physical"]])

    def seek(self, joint: str, target_tilt: float, tol: float = 0.35, max_jogs: int = 14) -> dict:
        if self.pitch is None:
            raise J.Refused("no goal yet: goto a step first")
        index = PITCH_JOINTS.index(joint)
        trail = []
        for _ in range(max_jogs):
            s = self.snapshot()
            if not s["torque"]:
                raise J.Refused("torque is off on a servo")
            if s["shoulder_load"] > MAX_SHOULDER_LOAD:
                raise J.Refused(f"shoulder load {s['shoulder_load']} of 1000")
            if s["hottest"] >= J.MAX_TEMP_C:
                raise J.Refused(f"a servo is at {s['hottest']} C")
            now = self.tilt(s["qpos"], joint)
            remaining = now - target_tilt                 # positive: the joint angle must go down... see signs below
            trail.append(round(now, 2))
            if abs(remaining) < tol:
                return dict(reached=True, tilt=round(now, 2), trail=trail, **self.brief(s))
            pitch = list(self.pitch)
            pitch[index] += float(np.clip(remaining, -J.MAX_JOG_DEG, J.MAX_JOG_DEG))     # tilt = -(sum of joint angles)
            self.move(pitch, f"{self.label.split(' ')[0]} seek {joint}")
        s = self.snapshot()
        return dict(reached=False, tilt=round(self.tilt(s["qpos"], joint), 2), trail=trail, **self.brief(s))

    def rest(self) -> dict:
        s = self.snapshot()
        if s["torque"]:
            self.move(J.POSES["rest"], "rest")
            s = self.snapshot()
            if s["physical"][1] > REST_MAX_LIFT or s["physical"][2] < REST_MIN_ELBOW:
                raise J.Refused(f"not at rest after parking ({np.round(s['physical'][:3], 1).tolist()}); torque left on")
            self.robot.bus.disable_torque()
            time.sleep(1.0)
        self.fixed, self.pitch, self.label = None, None, "rest"
        return dict(parked=True, **self.brief(self.snapshot()))

    def read(self, link: str, step: str, note: str) -> dict:
        s = self.snapshot()
        rows = []
        for _ in range(15):
            raw = self.robot.bus.sync_read("Present_Position", normalize=False)
            rows.append([int(raw[n]) for n in JOINT_NAMES])
            time.sleep(0.04)
        spread = np.ptp(rows, axis=0)
        mj, m, d = self.mj
        # The level-check record is defined under the map being measured (LC.JOINT_MAP), not the corrected one.
        pitch = LC.link_pitch_deg(mj, m, d, np.radians(s["old_map_qpos"]))
        true_pitch = LC.link_pitch_deg(mj, m, d, np.radians(s["qpos"]))
        from datetime import datetime, timezone
        record = dict(experiment="70", step=step, link=link, note=note, timestamp=datetime.now(timezone.utc).isoformat(),
                      joint_map=LC.JOINT_MAP, joint_names=list(JOINT_NAMES), physical_normalized=[round(float(v), 4) for v in s["physical"]],
                      raw_ticks=[float(v) for v in np.median(rows, axis=0)], raw_tick_spread=[float(v) for v in spread],
                      moving=bool(np.any(spread > 8)), torque_enable={n: int(s["torque"]) for n in JOINT_NAMES},
                      mujoco_qpos_deg=[round(float(v), 3) for v in s["old_map_qpos"]], temperature_c=s["temps"],
                      believed_pitch_deg={k: round(v, 3) for k, v in pitch.items()}, believed_tilt_deg=round(LC.residual(pitch[link]), 3),
                      true_map=J.TRUE_MAP, true_qpos_deg=[round(float(v), 3) for v in s["qpos"]],
                      true_tilt_deg=round(LC.residual(true_pitch[link]), 3),
                      meaning="the link was truly level (bubble centred); believed_tilt_deg is what the simulator thinks its tilt is")
        dest = LC.OUT / f"reading_{step}_{record['timestamp'][:19].replace(':', '')}.json"
        dest.write_text(json.dumps(record, indent=2) + "\n")
        return dict(step=step, link=link, tilt=record["believed_tilt_deg"], true_tilt=record["true_tilt_deg"], moving=record["moving"], file=dest.name, hottest_c=s["hottest"])

    # ---- commands -------------------------------------------------------------------------------------------
    def handle(self, line: str) -> dict:
        parts = line.split()
        cmd, args = parts[0], parts[1:]
        if cmd == "status":
            return self.brief(self.snapshot())
        if cmd == "goto":
            self.move(J.POSES[args[0]], args[0])
            return dict(pose=args[0], **self.brief(self.snapshot()))
        if cmd == "seek":
            return self.seek(args[0], float(args[1]), float(args[2]) if len(args) > 2 else 0.35)
        if cmd == "nudge":                                # raise the far end by args[1] measured degrees
            now = self.tilt(self.snapshot()["qpos"], args[0])
            return self.seek(args[0], now + float(args[1]), 0.3, 8)
        if cmd == "read":
            return self.read(args[0], args[1], " ".join(args[2:]))
        if cmd == "gotophys":                             # all six joints to given servo readings (pan included)
            return self.move_physical([float(v) for v in args[:6]], "physical")
        if cmd == "frame":                                # one wrist-camera frame with the joint reading at that instant
            return self.frame(args[0])
        if cmd in ("rest", "quit"):
            return self.rest()
        raise J.Refused(f"unknown command {cmd}")

    def idle_check(self) -> None:
        try:
            s = self.snapshot()
        except Exception:
            return
        if s["torque"] and (time.monotonic() - self.last > IDLE_S or s["hottest"] >= J.MAX_TEMP_C):
            why = f"idle {time.monotonic() - self.last:.0f} s" if s["hottest"] < J.MAX_TEMP_C else f"{s['hottest']} C"
            try:
                answer = dict(auto_parked=why, **self.rest())
            except Exception as exc:
                answer = dict(auto_park_failed=str(exc))
            with ANSWERS.open("a") as handle:
                handle.write(json.dumps(dict(id="auto", at=time.time(), **answer)) + "\n")


def main() -> int:
    LC.OUT.mkdir(parents=True, exist_ok=True)
    if FIFO.exists():
        FIFO.unlink()
    os.mkfifo(FIFO)
    server = Server(sys.argv[1] if len(sys.argv) > 1 else "/dev/ttyACM0")
    fd = os.open(FIFO, os.O_RDONLY | os.O_NONBLOCK)
    buffer = b""
    print("level_server ready", flush=True)
    try:
        while True:
            try:
                chunk = os.read(fd, 4096)
            except BlockingIOError:
                chunk = b""
            if not chunk:
                time.sleep(0.05)
                if int(time.monotonic() * 20) % 400 == 0:           # about every 20 s
                    server.idle_check()
                    time.sleep(0.06)
                continue
            buffer += chunk
            while b"\n" in buffer:
                raw, buffer = buffer.split(b"\n", 1)
                line = raw.decode().strip()
                if not line:
                    continue
                ident, _, command = line.partition(" ")
                started = time.monotonic()
                try:
                    answer = dict(ok=True, **server.handle(command))
                except J.Refused as exc:
                    answer = dict(ok=False, refused=str(exc))
                except Exception as exc:
                    answer = dict(ok=False, error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-600:])
                server.last = time.monotonic()
                with ANSWERS.open("a") as handle:
                    handle.write(json.dumps(dict(id=ident, command=command, seconds=round(time.monotonic() - started, 2), at=time.time(), **answer), default=float) + "\n")
                if command.split()[0] == "quit":
                    return 0
    finally:
        os.close(fd)
        if server.robot.bus.is_connected:
            server.robot.bus.disconnect(disable_torque=False)
        if FIFO.exists():
            FIFO.unlink()


if __name__ == "__main__":
    sys.exit(main())
