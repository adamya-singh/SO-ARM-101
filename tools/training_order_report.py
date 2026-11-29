#!/usr/bin/env python
"""Read the training-order test (2026-11-27, notes/training-order-20261127.md).

Same data in every arm (4,800 approach-only demonstrations across servo strengths = A, 2,400 whole demonstrations on
stiff servos = B), 20,000 steps in two halves; the arms differ in what the first half saw. Every policy is run on the
100 probe placements on the stiff scene (so101) and the measured soft-servo scene (so101_servo), replanning every 30.

  tools/training_order_report.py [--root DIR] [--reference-root DIR] [--probe-root DIR] [--out FILE]

``--layout redo`` reads the redo (experiment 63, 2026-11-28, notes/training-order-redo-20261128.md): the stiff whole
demonstrations come from a capture stored every 30 actions like the rest, three seeds, replanning every 30 and every 90,
pickups at a 15 mm lift bar next to the contract's 20 mm (inherited_generalization_report.lift_holds), and the reference
is experiment 62's test arm. The decision rule is the same, at replanning every 30. Without the flag the output for
experiment 59 is unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inherited_generalization_report import (A_TOLERANCE_M, EXPERIMENTS, REDO_SEEDS, SCENES, SECOND_BAR_M, lift_holds, load,  # noqa: E402
                                             peak_lift, pickup_rule, spread)

MARGIN = 10      # registered: successes of 100, mean over seeds
FLOOR = 20       # registered: if every decision arm is under this on the soft scene, the stiff scene is read instead
SEEDS = (202, 101)
ARMS = (   # label, first half, second half, in the decision
    ("low_first", "A", "A + B", True),
    ("high_first", "B", "A + B", True),
    ("mixed", "A + B", "A + B", True),
    ("low_then_high", "A", "B", False),
    ("reference", "A + B, 40,000 steps in one run (experiment 58, test)", "", False),
)
CELL = {"reference": "test"}   # the reference cells are experiment 58's test_s<seed>_exec30
REDO_REFERENCE = "A + B, the full step count in one run (experiment 62, test)"


def redo(args) -> int:
    rule = pickup_rule()

    def cell_dir(name: str, scene: str) -> Path | None:
        for root in (args.root, args.reference_root, args.probe_root):
            d = root / "cells" / f"{name}__{scene}"
            if (d / "rows_control.json").exists() and (d / "trace_control.npz").exists():
                return d
        return None

    teacher = {scene: (load(cell_dir("teacher", scene)) if cell_dir("teacher", scene) else None) for scene in SCENES}
    table, summary, check = [], {}, []
    for label, first, second, decides in ARMS:
        if label == "reference":
            first = REDO_REFERENCE
        for execute in (30, 90):
            rows_of_arm = []
            for seed in REDO_SEEDS:
                name = f"{CELL.get(label, label)}_s{seed}"
                dirs = {scene: cell_dir(name + ("_exec30" if execute == 30 else ""), scene) for scene in SCENES}
                if any(d is None for d in dirs.values()) or any(teacher[s] is None for s in SCENES):
                    continue
                row = dict(arm=label, policy=name, seed=seed, execute=execute)
                for scene, d in dirs.items():
                    cell, at_contract, at_second, peak = load(d), lift_holds(d, rule["bar_m"], rule), lift_holds(d, SECOND_BAR_M, rule), peak_lift(d)
                    ids = [k for k in cell if k in teacher[scene]]
                    error = np.array([np.linalg.norm(cell[k]["offset"] - teacher[scene][k]["offset"]) for k in ids])
                    check.append(dict(cell=d.name, stored=int(sum(c["pickup"] for c in cell.values())), recomputed=int(sum(at_contract.values())),
                                      placements_that_disagree=[k for k in cell if cell[k]["pickup"] != at_contract[k]]))
                    row[scene] = dict(placements=len(ids), a=int((error <= A_TOLERANCE_M).sum()), pickups=int(sum(cell[k]["pickup"] for k in ids)),
                                      pickups_15mm=int(sum(at_second[k] for k in ids)), successes=int(sum(cell[k]["success"] for k in ids)),
                                      approach_error_mm_median=float(np.median(error) * 1e3),
                                      peak_lift_mm_median=float(np.median([peak[k] for k in ids]) * 1e3),
                                      unsafe_frames=int(sum(cell[k]["unsafe"] for k in ids)), limit_frames=int(sum(cell[k]["limit"] for k in ids)))
                table.append(row)
                rows_of_arm.append(row)
            if rows_of_arm:
                summary[f"{label}_exec{execute}"] = dict(
                    first_half=first, second_half=second, in_decision=decides, seeds=len(rows_of_arm), seed_list=[r["seed"] for r in rows_of_arm],
                    **{f"{scene}_{key}": spread([r[scene][key] for r in rows_of_arm])
                       for scene in SCENES for key in ("a", "pickups", "pickups_15mm", "successes", "peak_lift_mm_median")})

    decision, read_on = None, None
    arms = [summary.get(f"{k}_exec30") for k in ("low_first", "high_first", "mixed")]
    if all(a and a["seeds"] == len(REDO_SEEDS) for a in arms):
        read_on = "so101" if all(a["so101_servo_successes"]["mean"] < FLOOR for a in arms) else "so101_servo"
        low, high, mixed = (a[f"{read_on}_successes"]["mean"] for a in arms)
        decision = "ORDER HELPS" if low >= mixed + MARGIN and low >= high + MARGIN else "ORDER HURTS" if low <= mixed - MARGIN else "NO ORDER EFFECT"
    bad = [c for c in check if c["stored"] != c["recomputed"] or c["placements_that_disagree"]]
    out = dict(layout="redo", a_tolerance_m=A_TOLERANCE_M, margin=MARGIN, floor=FLOOR, seeds=list(REDO_SEEDS), pickup_rule=rule,
               second_lift_bar_m=SECOND_BAR_M, table=table, summary=summary, decision=decision, decision_read_on=read_on,
               recomputation_check=dict(cells=len(check), cells_that_disagree=bad))
    target = args.out or args.root / "report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")

    print(f"TRAINING ORDER, REDO (of 100 placements; A = approach within {A_TOLERANCE_M * 1e3:.0f} mm of the teacher's closing pose; "
          f"pick = the contract's {rule['bar_m'] * 1e3:.0f} mm lift bar, p15 = the same rule at {SECOND_BAR_M * 1e3:.0f} mm)")
    print(f"  {'arm':<15}{'policy':<22}{'exec':>5} | stiff: {'A':>4}{'pick':>6}{'p15':>5}{'succ':>6} | soft: {'A':>4}{'pick':>6}{'p15':>5}{'succ':>6}{'lift mm':>9}")
    for r in table:
        n, o = r["so101"], r["so101_servo"]
        print(f"  {r['arm']:<15}{r['policy']:<22}{r['execute']:>5} |        {n['a']:>4}{n['pickups']:>6}{n['pickups_15mm']:>5}{n['successes']:>6} |"
              f"       {o['a']:>4}{o['pickups']:>6}{o['pickups_15mm']:>5}{o['successes']:>6}{o['peak_lift_mm_median']:>9.1f}")
    seeds = lambda v: "mean {m:.1f} ({per}; sd {sd})".format(m=v["mean"], per=", ".join(f"{x:.0f}" for x in v["per_seed"]),
                                                             sd="-" if v["sd"] is None else f"{v['sd']:.2f}")
    for key, s in summary.items():
        print(f"MEAN {key:<22} seeds {s['seeds']}  soft scene: A {seeds(s['so101_servo_a'])}, pickups {seeds(s['so101_servo_pickups'])}, "
              f"at 15 mm {seeds(s['so101_servo_pickups_15mm'])}, successes {seeds(s['so101_servo_successes'])}")
        print(f"     {'':<22}          stiff scene: pickups {seeds(s['so101_pickups'])}, successes {seeds(s['so101_successes'])}")
    print(f"RECOMPUTATION at {rule['bar_m'] * 1e3:.0f} mm against the stored pickup_completed: {len(check) - len(bad)} of {len(check)} cells agree on every placement"
          + "".join(f"\n  DISAGREES {c['cell']}: stored {c['stored']}, recomputed {c['recomputed']}, placements {c['placements_that_disagree']}" for c in bad))
    scene_words = {"so101": "stiff scene (every arm was under 20 on the soft scene)", "so101_servo": "soft scene", None: "soft scene"}[read_on]
    print(f"DECISION (replanning every 30, successes, mean of {len(REDO_SEEDS)} seeds, margin {MARGIN}; read on the {scene_words}): {decision or 'not all runs finished'}")
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", choices=("original", "redo"), default="original",
                   help="original: experiment 59 (two seeds, replanning every 30, reference from experiment 58). redo: experiment 63")
    p.add_argument("--root", type=Path, default=None, help="default: the experiment folder of the layout")
    p.add_argument("--reference-root", type=Path, default=None, help="default: experiment 58's folder, or experiment 62's with --layout redo")
    p.add_argument("--probe-root", type=Path, default=EXPERIMENTS / "feature_probes_20261118")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    redo_layout = args.layout == "redo"
    if args.root is None:
        args.root = EXPERIMENTS / ("training_order_redo_20261128" if redo_layout else "training_order_20261127")
    if args.reference_root is None:
        args.reference_root = EXPERIMENTS / ("inherited_generalization_redo_20261128" if redo_layout else "inherited_generalization_20261127")
    if redo_layout:
        return redo(args)

    def find(name: str, scene: str) -> dict | None:
        for root in (args.root, args.reference_root, args.probe_root):
            got = load(root / "cells" / f"{name}__{scene}")
            if got is not None:
                return got
        return None

    teacher = {scene: find("teacher", scene) for scene in SCENES}
    table, summary = [], {}
    for label, first, second, decides in ARMS:
        per_scene: dict[str, list[dict]] = {scene: [] for scene in SCENES}
        for seed in SEEDS:
            name = f"{CELL.get(label, label)}_s{seed}"
            cells = {scene: find(f"{name}_exec30", scene) for scene in SCENES}
            if any(c is None for c in cells.values()) or any(teacher[s] is None for s in SCENES):
                continue
            row = dict(arm=label, policy=name)
            for scene, cell in cells.items():
                ids = [k for k in cell if k in teacher[scene]]
                error = np.array([np.linalg.norm(cell[k]["offset"] - teacher[scene][k]["offset"]) for k in ids])
                m = dict(placements=len(ids), a=int((error <= A_TOLERANCE_M).sum()), pickups=int(sum(cell[k]["pickup"] for k in ids)),
                         successes=int(sum(cell[k]["success"] for k in ids)), approach_error_mm_median=float(np.median(error) * 1e3),
                         unsafe_frames=int(sum(cell[k]["unsafe"] for k in ids)), limit_frames=int(sum(cell[k]["limit"] for k in ids)))
                row[scene] = m
                per_scene[scene].append(m)
            table.append(row)
        if per_scene["so101_servo"]:
            summary[label] = dict(first_half=first, second_half=second, in_decision=decides, seeds=len(per_scene["so101_servo"]),
                                  **{f"{scene}_{key}": float(np.mean([m[key] for m in per_scene[scene]]))
                                     for scene in SCENES for key in ("a", "pickups", "successes")})

    decision, read_on = None, None
    arms = [summary.get(k) for k in ("low_first", "high_first", "mixed")]
    if all(a and a["seeds"] == len(SEEDS) for a in arms):
        read_on = "so101" if all(a["so101_servo_successes"] < FLOOR for a in arms) else "so101_servo"
        low, high, mixed = (a[f"{read_on}_successes"] for a in arms)
        decision = "ORDER HELPS" if low >= mixed + MARGIN and low >= high + MARGIN else "ORDER HURTS" if low <= mixed - MARGIN else "NO ORDER EFFECT"
    out = dict(a_tolerance_m=A_TOLERANCE_M, margin=MARGIN, floor=FLOOR, table=table, summary=summary, decision=decision, decision_read_on=read_on)
    target = args.out or args.root / "report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")

    print(f"TRAINING ORDER (of 100 placements, replanning every 30; A = approach within {A_TOLERANCE_M * 1e3:.0f} mm of the teacher's closing pose)")
    print(f"  {'arm':<15}{'policy':<22} | stiff: {'A':>4}{'pick':>6}{'succ':>6} | soft: {'A':>4}{'pick':>6}{'succ':>6}")
    for r in table:
        n, o = r["so101"], r["so101_servo"]
        print(f"  {r['arm']:<15}{r['policy']:<22} |        {n['a']:>4}{n['pickups']:>6}{n['successes']:>6} |       {o['a']:>4}{o['pickups']:>6}{o['successes']:>6}")
    for key, s in summary.items():
        print(f"MEAN {key:<14} seeds {s['seeds']}  soft scene: A {s['so101_servo_a']:.1f}, pickups {s['so101_servo_pickups']:.1f}, successes {s['so101_servo_successes']:.1f}"
              f"   stiff scene successes {s['so101_successes']:.1f}")
    scene_words = {"so101": "stiff scene (every arm was under 20 on the soft scene)", "so101_servo": "soft scene", None: "soft scene"}[read_on]
    print(f"DECISION (successes, mean of {len(SEEDS)} seeds, margin {MARGIN}; read on the {scene_words}): {decision or 'not all runs finished'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
