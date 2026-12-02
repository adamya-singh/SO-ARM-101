#!/usr/bin/env python3
"""Derive the SO-101 joint map corrected by the bubble-level check of 2026-12-01 (experiment 70).

The level check (tools/level_check.py, readings in experiments/level_check_20261130/, taken on the arm with the
reprinted shoulder part) found that with a link truly level, measured_20260908b_so101 believes it is tilted: upper arm
9.67, forearm 18.02, wrist block 0.57 degrees (means of 3, 2 and 2 readings). A link's tilt is minus the sum of the
pitch-joint angles before it, so the joint angles the map reports are short of the true ones by
    shoulder lift 9.67,  elbow 18.02 - 9.67 = 8.35,  wrist flex 0.57 - 18.02 = -17.45  degrees.
With q = sign * (ticks - zero) * 2 pi / 4096 and sign +1 for all three, adding d degrees to q is zero -= d * 4096/360.
Pan and wrist roll cannot be checked with a level and are carried over unchanged, as is the gripper.

  PYTHONNOUSERSITE=1 ~/miniforge3/envs/lerobot/bin/python tools/derive_joint_map_level_check.py [--check]
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESOURCES = ROOT / "src/so_arm101_v2/data/resources"
SOURCE = RESOURCES / "physical_joint_map_20260908b_so101.json"
TARGET = RESOURCES / "physical_joint_map_20261201_so101.json"
SUMMARY = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/level_check_20261130/summary.json"
LINK_OF = dict(shoulder_lift="upper_arm", elbow_flex="lower_arm", wrist_flex="wrist")
# The means the map was derived from, pinned here so the resource does not move if the artifacts folder changes.
LINK_TILT_DEG = dict(upper_arm=9.668, lower_arm=18.0175, wrist=0.5715)
READINGS = dict(upper_arm=[9.668, 10.635, 8.701], lower_arm=[18.193, 17.842], wrist=[0.879, 0.264])


def derive() -> dict:
    raw = json.loads(SOURCE.read_text())
    per_degree = int(raw["ticks_per_turn"]) / 360.0
    joints, previous = {}, 0.0
    for name, source in raw["joints"].items():
        if name not in LINK_OF:
            joints[name] = {**source, "verification": source["verification"] + " | 2026-12-01: not covered by the level check, carried over"}
            continue
        if int(source["sign"]) != 1:
            raise SystemExit(f"{name}: the derivation assumes sign +1")
        tilt = LINK_TILT_DEG[LINK_OF[name]]
        shift = tilt - previous                      # degrees the true joint angle exceeds the reported one
        previous = tilt
        joints[name] = {**source, "model_zero_ticks": round(float(source["model_zero_ticks"]) - shift * per_degree, 6),
                        "verification": source["verification"] + f" | 2026-12-01: zero moved by {shift:+.2f} deg of joint angle from the "
                        f"bubble-level check (link {LINK_OF[name]} read {READINGS[LINK_OF[name]]} deg when truly level)"}
    return {
        "name": "measured_20261201_so101", "schema_version": 1, "ticks_per_turn": raw["ticks_per_turn"], "model": raw["model"],
        "description": ("measured_20260908b_so101 with the shoulder-lift, elbow and wrist-flex zeros moved to what a bubble level "
                        "measured on 2026-12-01 (experiment 70, notes/level-check-20261201.md), on the arm with the reprinted "
                        "shoulder part. Derived by tools/derive_joint_map_level_check.py."),
        "derived_from": {"name": raw["name"], "sha256": hashlib.sha256(SOURCE.read_bytes()).hexdigest()},
        "level_check": {"link_tilt_deg": LINK_TILT_DEG, "readings_deg": READINGS,
                        "folder": "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/level_check_20261130",
                        "accuracy": "upper arm about +-1 deg (readings spread 1.9), forearm and wrist block within 0.6"},
        "gripper": raw["gripper"], "joints": joints, "references": raw.get("references", {}),
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--check", action="store_true")
    args = p.parse_args(argv)
    text = json.dumps(derive(), indent=2) + "\n"
    if args.check:
        same = TARGET.is_file() and TARGET.read_text() == text
        print("current" if same else "differs")
        return 0 if same else 1
    TARGET.write_text(text)
    print(TARGET)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
