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

``--layout redo`` reads the redo (experiment 61, 2026-11-28, notes/inherited-generalization-redo-20261128.md): every
capture stored a frame every 30 actions, every arm has three seeds, and the floor and the ceiling are this experiment's
own runs (floor_s<seed>, ceiling_s<seed>, with floor_matched and ceiling_matched on 2,400 demonstrations). Next to the
contract's pickups (20 mm) it counts pickups at a second lift bar of 15 mm, recomputed from each cell's
trace_control.npz with the contract's own rule (``lift_holds``), and it checks that the same recomputation at 20 mm
gives back the stored pickup_completed of every cell. Without the flag the output for experiment 58 is unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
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
REDO_SEEDS = (202, 101, 303)
REDO_GROUPS = (   # label, what it was trained on; the cells are <label>_s<seed>
    ("floor", "7,200 whole demonstrations, stiff servos only"),
    ("floor_matched", "2,400 whole demonstrations, stiff servos only"),
    ("control", "2,400 whole + 4,800 approach-only, all stiff servos"),
    ("test", "2,400 whole on stiff servos + 4,800 approach-only across servo strengths"),
    ("test_all", "7,200 whole on stiff servos + every approach-only demonstration across servo strengths (not in the decision)"),
    ("ceiling_matched", "2,400 whole demonstrations across servo strengths"),
    ("ceiling", "every whole demonstration across servo strengths"),
)
SECOND_BAR_M = 0.015        # the second lift bar, read next to the contract's
FLAG_STRICT, FLAG_LIMIT, FLAG_CLIP, FLAG_UNSAFE = 1, 2, 4, 8   # simulation/probes.py: the bits of a trace's ``flags``


def pickup_rule() -> dict:
    """The contract's pickup rule (contracts/task.py, evaluate_task_step): lift bar, hold frames, the pickup's own horizon."""
    sys.path.insert(0, str(ROOT / "src"))
    from so_arm101_v2.contracts.pick_place import load_pick_place_contract
    pickup = load_pick_place_contract("fixed_cube_pick_place_v3").pickup   # the bench contract keeps these three values
    return dict(bar_m=float(pickup.success.minimum_height_gain_m), hold_frames=int(pickup.success.hold_frames),
                max_actions=int(pickup.episode.max_actions))


def lift_holds(cell: Path, bar_m: float, rule: dict) -> dict | None:
    """Per placement: was the pickup completed if the lift bar were ``bar_m``. The contract's rule on the stored trace:
    ``hold_frames`` consecutive actions, inside the pickup's horizon, each with a strict grasp, a height gain of at
    least the bar, and no limiter, command-bound or unsafe-contact frame at or before it (an invalidation is for good).
    A non-finite command also invalidates but is not in the trace; no stored cell has needed it."""
    rows, trace = cell / "rows_control.json", cell / "trace_control.npz"
    if not rows.exists() or not trace.exists():
        return None
    t = np.load(trace)
    flags, height = t["flags"][:, :rule["max_actions"]], t["height"][:, :rule["max_actions"]]
    invalidated = np.cumsum((flags & (FLAG_LIMIT | FLAG_CLIP | FLAG_UNSAFE)) > 0, axis=1) > 0
    frame = ~invalidated & ((flags & FLAG_STRICT) > 0) & (height >= bar_m)
    run, best = np.zeros(len(frame), dtype=np.int64), np.zeros(len(frame), dtype=np.int64)
    for a in range(frame.shape[1]):
        run = np.where(frame[:, a], run + 1, 0)
        best = np.maximum(best, run)
    return {r["scenario_id"]: bool(best[i] >= rule["hold_frames"]) for i, r in enumerate(json.loads(rows.read_text()))}


def peak_lift(cell: Path) -> dict | None:
    """Per placement: the highest the cube got above its start, in metres."""
    rows, trace = cell / "rows_control.json", cell / "trace_control.npz"
    if not rows.exists() or not trace.exists():
        return None
    height = np.load(trace)["height"]
    return {r["scenario_id"]: float(height[i].max()) for i, r in enumerate(json.loads(rows.read_text()))}


def spread(values: list[float]) -> dict:
    """Mean over the seeds with the per-seed values, their range and their standard deviation (n - 1)."""
    v = np.asarray(values, dtype=np.float64)
    return dict(mean=float(v.mean()), per_seed=[float(x) for x in v], min=float(v.min()), max=float(v.max()),
                sd=float(v.std(ddof=1)) if len(v) > 1 else None)


def redo(args) -> int:
    rule = pickup_rule()
    roots = (args.root, args.probe_root)

    def cell_dir(name: str, scene: str) -> Path | None:
        for root in roots:
            d = root / "cells" / f"{name}__{scene}"
            if (d / "rows_control.json").exists() and (d / "trace_control.npz").exists():
                return d
        return None

    teacher = {scene: (load(cell_dir("teacher", scene)) if cell_dir("teacher", scene) else None) for scene in SCENES}
    table, summary, check = [], {}, []
    for label, trained in REDO_GROUPS:
        for execute in (30, 90):
            rows_of_group = []
            for seed in REDO_SEEDS:
                name = f"{label}_s{seed}"
                dirs = {scene: cell_dir(name + ("_exec30" if execute == 30 else ""), scene) for scene in SCENES}
                if any(d is None for d in dirs.values()) or any(teacher[s] is None for s in SCENES):
                    continue
                row = dict(group=label, policy=name, seed=seed, execute=execute)
                for scene, d in dirs.items():
                    cell, at_contract, at_second, peak = load(d), lift_holds(d, rule["bar_m"], rule), lift_holds(d, SECOND_BAR_M, rule), peak_lift(d)
                    ids = [k for k in cell if k in teacher[scene]]
                    error = np.array([np.linalg.norm(cell[k]["offset"] - teacher[scene][k]["offset"]) for k in ids])
                    a = error <= A_TOLERANCE_M
                    pick = np.array([cell[k]["pickup"] for k in ids])
                    pick15 = np.array([at_second[k] for k in ids])
                    disagree = [k for k in cell if cell[k]["pickup"] != at_contract[k]]
                    check.append(dict(cell=d.name, stored=int(sum(c["pickup"] for c in cell.values())), recomputed=int(sum(at_contract.values())),
                                      placements_that_disagree=disagree))
                    row[scene] = dict(placements=len(ids), a=int(a.sum()), pickups=int(pick.sum()), pickups_15mm=int(pick15.sum()),
                                      successes=int(sum(cell[k]["success"] for k in ids)),
                                      pickups_given_a=float(pick[a].mean()) if a.any() else None,
                                      pickups_15mm_given_a=float(pick15[a].mean()) if a.any() else None,
                                      approach_error_mm_median=float(np.median(error) * 1e3),
                                      peak_lift_mm_median=float(np.median([peak[k] for k in ids]) * 1e3),
                                      unsafe_frames=int(sum(cell[k]["unsafe"] for k in ids)), limit_frames=int(sum(cell[k]["limit"] for k in ids)))
                n, o = row["so101"], row["so101_servo"]
                row["c"] = n["pickups"] / n["a"] if n["a"] else None
                row["predicted_soft_pickups"] = None if row["c"] is None else row["c"] * o["a"]
                row["c_15mm"] = n["pickups_15mm"] / n["a"] if n["a"] else None
                row["predicted_soft_pickups_15mm"] = None if row["c_15mm"] is None else row["c_15mm"] * o["a"]
                table.append(row)
                rows_of_group.append(row)
            if rows_of_group:
                s = dict(trained=trained, seeds=len(rows_of_group), seed_list=[r["seed"] for r in rows_of_group])
                for scene in SCENES:
                    for key in ("a", "pickups", "pickups_15mm", "successes", "peak_lift_mm_median"):
                        s[f"{scene}_{key}"] = spread([r[scene][key] for r in rows_of_group])
                for key in ("c", "predicted_soft_pickups", "c_15mm", "predicted_soft_pickups_15mm"):
                    got = [r[key] for r in rows_of_group]
                    s[key] = None if any(g is None for g in got) else spread(got)
                summary[f"{label}_exec{execute}"] = s

    test, control = summary.get("test_exec30"), summary.get("control_exec30")
    decision = None
    if test and control and test["seeds"] == len(REDO_SEEDS) and control["seeds"] == len(REDO_SEEDS):
        t, c = test["so101_servo_successes"]["mean"], control["so101_servo_successes"]["mean"]
        decision = "SUPPORTED" if t >= SUPPORTED and c < REFUTED else "REFUTED" if t < REFUTED else "PARTIAL"
    bad = [c for c in check if c["stored"] != c["recomputed"] or c["placements_that_disagree"]]
    out = dict(layout="redo", a_tolerance_m=A_TOLERANCE_M, closure_step=CLOSURE_STEP, supported_at=SUPPORTED, refuted_below=REFUTED,
               seeds=list(REDO_SEEDS), pickup_rule=rule, second_lift_bar_m=SECOND_BAR_M, table=table, summary=summary, decision=decision,
               recomputation_check=dict(cells=len(check), cells_that_disagree=bad))
    target = args.out or args.root / "report.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2) + "\n")

    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"INHERITED GENERALIZATION, REDO (of 100 placements; A = approach within {A_TOLERANCE_M * 1e3:.0f} mm of the teacher's closing pose; "
          f"pick = the contract's {rule['bar_m'] * 1e3:.0f} mm lift bar, p15 = the same rule at {SECOND_BAR_M * 1e3:.0f} mm)")
    print(f"  {'group':<16}{'policy':<22}{'exec':>5} | stiff: {'A':>4}{'pick':>6}{'p15':>5}{'succ':>6} | soft: {'A':>4}{'pick':>6}{'p15':>5}{'succ':>6}{'lift mm':>9} | "
          f"{'c':>5} {'c x A(soft)':>12} {'at 15 mm':>9}")
    for r in table:
        n, o = r["so101"], r["so101_servo"]
        print(f"  {r['group']:<16}{r['policy']:<22}{r['execute']:>5} |        {n['a']:>4}{n['pickups']:>6}{n['pickups_15mm']:>5}{n['successes']:>6} |"
              f"       {o['a']:>4}{o['pickups']:>6}{o['pickups_15mm']:>5}{o['successes']:>6}{o['peak_lift_mm_median']:>9.1f} | "
              f"{fmt(r['c']):>5} {fmt(r['predicted_soft_pickups']):>12} {fmt(r['predicted_soft_pickups_15mm']):>9}")
    seeds = lambda s: "mean {mean:.1f} ({per}; sd {sd})".format(mean=s["mean"], per=", ".join(f"{v:.0f}" for v in s["per_seed"]), sd=fmt(s["sd"]))
    for key, s in summary.items():
        print(f"MEAN {key:<24} seeds {s['seeds']}  soft scene: A {seeds(s['so101_servo_a'])}, pickups {seeds(s['so101_servo_pickups'])}, "
              f"at 15 mm {seeds(s['so101_servo_pickups_15mm'])}, successes {seeds(s['so101_servo_successes'])}")
        print(f"     {'':<24}          stiff scene: successes {seeds(s['so101_successes'])}; predicted soft pickups c x A: "
              f"{'-' if s['predicted_soft_pickups'] is None else format(s['predicted_soft_pickups']['mean'], '.1f')}, at 15 mm "
              f"{'-' if s['predicted_soft_pickups_15mm'] is None else format(s['predicted_soft_pickups_15mm']['mean'], '.1f')}")
    print(f"RECOMPUTATION at {rule['bar_m'] * 1e3:.0f} mm against the stored pickup_completed: {len(check) - len(bad)} of {len(check)} cells agree on every placement"
          + "".join(f"\n  DISAGREES {c['cell']}: stored {c['stored']}, recomputed {c['recomputed']}, placements {c['placements_that_disagree']}" for c in bad))
    print(f"DECISION (execute 30, soft scene successes, mean of {len(REDO_SEEDS)} seeds; supported: test >= {SUPPORTED} and control < {REFUTED}; refuted: test < {REFUTED}): "
          f"{decision or 'not all runs finished'}")
    return 0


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
    p.add_argument("--layout", choices=("original", "redo"), default="original",
                   help="original: experiment 58 (two seeds, floor and ceiling from the feature-probe cells). redo: experiment 61")
    p.add_argument("--root", type=Path, default=None, help="default: the experiment folder of the layout")
    p.add_argument("--probe-root", type=Path, default=EXPERIMENTS / "feature_probes_20261118")
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args(argv)
    if args.root is None:
        args.root = EXPERIMENTS / ("inherited_generalization_redo_20261128" if args.layout == "redo" else "inherited_generalization_20261127")
    if args.layout == "redo":
        return redo(args)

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
