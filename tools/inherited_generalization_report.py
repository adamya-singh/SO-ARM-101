#!/usr/bin/env python
"""Read the inherited-generalization test (2026-11-27, notes/inherited-generalization-20261127.md).

Hypothesis: a skill built on another works wherever the one underneath works, success_B(x) = c * success_A(x).
A = bring the open jaws around the cube (actions 0..249), B = the whole pick-and-replace. Every policy is run on the 100
probe placements (tools/feature_probes.py, the unprobed control episode) on the stiff-servo scene (so101, where B was
trained) and on the measured soft-servo scene (so101_servo, where the test policy only ever saw A).

  A success   the jaw-to-cube offset at action 250 is within 10 mm of the teacher's on the same placement and scene
  pickups     strict pickup completed;  successes  the whole task
  c           pickups / A successes on the stiff scene;  predicted pickups on the soft scene = c * A successes there

  tools/inherited_generalization_report.py [--root DIR] [--probe-root DIR] [--out FILE]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments"
CLOSURE_STEP = 250          # simulation/probes.CLOSURE_STEP: the row just before the jaws close
A_TOLERANCE_M = 0.010       # registered: an approach counts when it ends within this of the teacher's closing pose
SUPPORTED, REFUTED = 38, 20  # registered, successes of 100 on the soft scene at execute 30, mean over seeds
SCENES = ("so101", "so101_servo")
GROUPS = (   # label, cell names (seeds), what it was trained on
    ("floor", ("base_act",), "7,200 whole demonstrations, stiff servos only"),
    ("control", ("control_s202", "control_s101"), "2,400 whole + 4,800 approach-only, all stiff servos"),
    ("test", ("test_s202", "test_s101"), "2,400 whole on stiff servos + 4,800 approach-only across servo strengths"),
    ("test_all", ("test_all_s202",), "7,200 whole on stiff servos + 7,143 approach-only across servo strengths (one seed, not in the decision)"),
    ("ceiling", ("physv2_act",), "7,143 whole demonstrations across servo strengths"),
)


def load(cell: Path) -> dict | None:
    rows, trace = cell / "rows_control.json", cell / "trace_control.npz"
    if not rows.exists() or not trace.exists():
        return None
    t = np.load(trace)
    out = {}
    for i, r in enumerate(json.loads(rows.read_text())):
        out[r["scenario_id"]] = dict(offset=t["jaw"][i, CLOSURE_STEP] - t["cube"][i, CLOSURE_STEP], pickup=bool(r["pickup_completed"]),
                                     success=bool(r["success"]), unsafe=int(r.get("unsafe_frames", 0)), limit=int(r.get("limit_frames", 0)))
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=EXPERIMENTS / "inherited_generalization_20261127")
    p.add_argument("--probe-root", type=Path, default=EXPERIMENTS / "feature_probes_20261118")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)

    def find(name: str, scene: str) -> dict | None:
        for root in (args.root, args.probe_root):
            got = load(root / "cells" / f"{name}__{scene}")
            if got is not None:
                return got
        return None

    teacher = {scene: find("teacher", scene) for scene in SCENES}
    table, summary = [], {}
    for label, names, trained in GROUPS:
        for execute in (30, 90):
            per_scene: dict[str, list[dict]] = {scene: [] for scene in SCENES}
            for name in names:
                cells = {scene: find(name + ("_exec30" if execute == 30 else ""), scene) for scene in SCENES}
                if any(c is None for c in cells.values()) or any(teacher[s] is None for s in SCENES):
                    continue
                row = dict(group=label, policy=name, execute=execute)
                for scene, cell in cells.items():
                    ids = [k for k in cell if k in teacher[scene]]
                    error = np.array([np.linalg.norm(cell[k]["offset"] - teacher[scene][k]["offset"]) for k in ids])
                    a = error <= A_TOLERANCE_M
                    pick = np.array([cell[k]["pickup"] for k in ids])
                    m = dict(placements=len(ids), a=int(a.sum()), pickups=int(pick.sum()), successes=int(sum(cell[k]["success"] for k in ids)),
                             pickups_given_a=float(pick[a].mean()) if a.any() else None, approach_error_mm_median=float(np.median(error) * 1e3),
                             unsafe_frames=int(sum(cell[k]["unsafe"] for k in ids)), limit_frames=int(sum(cell[k]["limit"] for k in ids)))
                    row[scene] = m
                    per_scene[scene].append(m)
                n, o = row["so101"], row["so101_servo"]
                row["c"] = n["pickups"] / n["a"] if n["a"] else None
                row["predicted_soft_pickups"] = None if row["c"] is None else row["c"] * o["a"]
                table.append(row)
            if per_scene["so101_servo"]:
                mean = lambda scene, key: float(np.mean([m[key] for m in per_scene[scene]]))
                summary[f"{label}_exec{execute}"] = dict(trained=trained, seeds=len(per_scene["so101_servo"]),
                                                         **{f"{scene}_{key}": mean(scene, key) for scene in SCENES for key in ("a", "pickups", "successes")})

    test, control = summary.get("test_exec30"), summary.get("control_exec30")
    decision = None
    if test and control and test["seeds"] == 2 and control["seeds"] == 2:
        t, c = test["so101_servo_successes"], control["so101_servo_successes"]
        decision = "SUPPORTED" if t >= SUPPORTED and c < REFUTED else "REFUTED" if t < REFUTED else "PARTIAL"
    out = dict(a_tolerance_m=A_TOLERANCE_M, closure_step=CLOSURE_STEP, supported_at=SUPPORTED, refuted_below=REFUTED, table=table, summary=summary, decision=decision)
    target = args.out or args.root / "report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")

    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"INHERITED GENERALIZATION (of 100 placements; A = approach within {A_TOLERANCE_M * 1e3:.0f} mm of the teacher's closing pose)")
    print(f"  {'group':<9}{'policy':<16}{'exec':>5} | stiff: {'A':>4}{'pick':>6}{'succ':>6} | soft: {'A':>4}{'pick':>6}{'succ':>6} | {'c':>5} {'c x A(soft)':>12} {'P(pick|A) soft':>15}")
    for r in table:
        n, o = r["so101"], r["so101_servo"]
        print(f"  {r['group']:<9}{r['policy']:<16}{r['execute']:>5} |        {n['a']:>4}{n['pickups']:>6}{n['successes']:>6} |       {o['a']:>4}{o['pickups']:>6}{o['successes']:>6} | "
              f"{fmt(r['c']):>5} {fmt(r['predicted_soft_pickups']):>12} {fmt(o['pickups_given_a']):>15}")
    for key, s in summary.items():
        print(f"MEAN {key:<18} seeds {s['seeds']}  soft scene: A {s['so101_servo_a']:.1f}, pickups {s['so101_servo_pickups']:.1f}, successes {s['so101_servo_successes']:.1f}"
              f"   stiff scene successes {s['so101_successes']:.1f}")
    print(f"DECISION (execute 30, soft scene successes, mean of 2 seeds; supported: test >= {SUPPORTED} and control < {REFUTED}; refuted: test < {REFUTED}): "
          f"{decision or 'not all runs finished'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
