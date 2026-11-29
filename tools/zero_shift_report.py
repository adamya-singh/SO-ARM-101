"""Report for the joint-zero start-pose test (2026-11-29, notes/zero-shift-20261129.md). CPU only.

Reads the 27 new cells under ``--dir``/evals and each policy's two controls already on disk (no offset, readings-only
offset), prints pickups and successes per policy and regime, pairs every rollout with its no-offset twin, and applies
the decision rule written in the note. Writes ``--dir``/report.json.

  PYTHONNOUSERSITE=1 ~/miniforge3/envs/lerobot/bin/python tools/zero_shift_report.py --dir <experiment dir>

The rerun after the floor-check fix (2026-11-29) is read with ``--evals evals_floorfix --out report_floorfix.json``;
the controls still come from the folders of the earlier experiments.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments"
DOSES = ("1p5deg", "3deg", "5deg")
REGIMES = ("real_like_v1", "real_like_offset_v1") + tuple(f"real_like_zero_shift_{d}_v1" for d in DOSES)
FIFTY_ONE = tuple(f"{arm}_s{seed}" for arm in ("base", "off", "prev", "offprev") for seed in (202, 101))
POLICIES = ("lift_act_ft",) + FIFTY_ONE


def cell_dir(root: Path, policy: str, regime: str, evals: str = "evals") -> Path:
    if "zero_shift" in regime:
        return root / evals / f"{policy}_exec30__servo_{regime}"
    if policy == "lift_act_ft":
        return (E / "high_lift_20261112/evals/lift_act_ft_exec30__servo_real_like_v1" if regime == "real_like_v1"
                else E / "offset_prevcmd_20261118/evals/ref_lift_act_ft_exec30__servo_real_like_offset_v1")
    return E / "offset_prevcmd_20261118/evals" / f"{policy}_exec30__servo_{regime}"


def read(path: Path):
    f = path / "result.json"
    if not f.is_file():
        return None
    d = json.loads(f.read_text())
    rows = {r["scenario_id"]: bool(r["pickup_completed"]) for r in json.loads(Path(d["report"]).read_text())["rollouts"]}
    c = d.get("closure", {})
    return dict(pickups=int(d["pickups"]), successes=int(d["successes"]), rollouts=int(d["rollouts"]),
                safety_frames=int(d["safety_frames"]), lateral_median_mm=c.get("lateral_median_mm"),
                dz_median_mm=c.get("dz_median_mm"), not_descended=c.get("not_descended"), picked=rows)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", type=Path, required=True)
    p.add_argument("--evals", default="evals", help="folder under --dir with the zero-shift cells (evals_floorfix for the rerun)")
    p.add_argument("--out", default="report.json", help="file name under --dir, or an absolute path")
    p.add_argument("--teacher-ceiling", type=int, nargs=5, default=(27, 27, 27, 26, 23), metavar="N",
                   help="the scripted teacher's admitted rollouts of 30, in regime order (no offset, readings only, 1.5, 3, 5 degrees)")
    args = p.parse_args(argv)
    cells = {pol: {reg: read(cell_dir(args.dir, pol, reg, args.evals)) for reg in REGIMES} for pol in POLICIES}
    print(f"{'pickups/30 (successes)':<24}" + "".join(f"{r.replace('real_like_', ''):>20}" for r in REGIMES))
    for pol in POLICIES:
        print(f"{pol:<24}" + "".join(f"{'-' if c is None else str(c['pickups']) + ' (' + str(c['successes']) + ')':>20}"
                                     for c in (cells[pol][r] for r in REGIMES)))
    def pooled(policies, regime, key="pickups"):
        got = [cells[pol][regime] for pol in policies]
        return None if any(c is None for c in got) else sum(c[key] for c in got)
    def paired(policies, regime):       # rollouts picked up without an offset and lost with it, and the reverse
        lost = gained = 0
        for pol in policies:
            a, b = cells[pol]["real_like_v1"], cells[pol][regime]
            if a is None or b is None:
                return None
            lost += sum(a["picked"][k] and not b["picked"].get(k, False) for k in a["picked"])
            gained += sum(b["picked"].get(k, False) and not a["picked"][k] for k in a["picked"])
        return dict(lost=lost, gained=gained)
    pool = {reg: dict(pickups=pooled(FIFTY_ONE, reg), successes=pooled(FIFTY_ONE, reg, "successes")) for reg in REGIMES}
    by_arm = {arm: {reg: pooled([f"{arm}_s202", f"{arm}_s101"], reg) for reg in REGIMES} for arm in ("base", "off", "prev", "offprev")}
    print(f"{'51 pooled /240':<24}" + "".join(f"{str(pool[r]['pickups']):>20}" for r in REGIMES))
    lift = {reg: (cells["lift_act_ft"][reg] or {}).get("pickups") for reg in REGIMES}
    three, five = lift["real_like_zero_shift_3deg_v1"], lift["real_like_zero_shift_5deg_v1"]
    pool3 = pool["real_like_zero_shift_3deg_v1"]["pickups"]
    if three is None or five is None:
        verdict = "incomplete"
    elif three <= 14 and five <= three:
        verdict = "zero_error_hurts"
    elif three >= 17 and five >= 17:
        verdict = "zero_error_does_not_hurt"
    elif pool3 is None:
        verdict = "incomplete"
    else:
        verdict = "zero_error_hurts" if pool3 <= 129 else "unclear"
    report = dict(
        note="notes/zero-shift-20261129.md", read_on="pickups", rule=dict(
            hurts="high-lift ACT <= 14/30 at 3 deg and no more at 5 deg than at 3", does_not="high-lift ACT >= 17/30 at 3 and 5 deg",
            otherwise="pooled eight of experiment 51: hurts if <= 129/240 at 3 deg (153 without an offset)"),
        teacher_ceiling_of_30=dict(zip(REGIMES, (int(v) for v in args.teacher_ceiling))),
        verdict=verdict, high_lift_act_pickups=lift, experiment_51_pooled=pool, experiment_51_by_arm_pickups_of_60=by_arm,
        paired_vs_no_offset={reg: dict(high_lift_act=paired(["lift_act_ft"], reg), experiment_51=paired(FIFTY_ONE, reg)) for reg in REGIMES[1:]},
        cells={pol: {reg: (None if c is None else {k: v for k, v in c.items() if k != "picked"}) for reg, c in regs.items()} for pol, regs in cells.items()})
    (args.dir / args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"VERDICT {verdict}; paired vs no offset: " + json.dumps(report["paired_vs_no_offset"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
