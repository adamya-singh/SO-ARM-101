#!/usr/bin/env python3
"""Experiment 75: the ACT retrained on the corrected joint map. Reads the three seeds' evaluation cells under --root
and writes report.json and report.md: successes and pickups per seed and cell, pooled, the seed proposed as the
real-arm candidate (most pooled successes; ties to pickups), and the comparison written down beforehand with
experiment 61's base arm on the old scene (same recipe, same cells, 100 placements each).

  tools/corrected_map_report.py --root <results folder> [--seeds 202 101 303] [--rollouts 100] [--allow-missing]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

CELLS = ("servo", "servo_real_like_v1", "servo_bench_physics_v2")
ROOT = Path(__file__).resolve().parents[1]
MATRIX61 = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128/matrix.json"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[202, 101, 303])
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()
    seeds, missing = {}, []
    for seed in args.seeds:
        name, row = f"act_s{seed}", {}
        for cell in CELLS:
            path = root / "evals" / f"{name}__{cell}" / "result.json"
            try:
                r = json.loads(path.read_text())
            except (OSError, ValueError):
                missing.append(str(path.relative_to(root)))
                continue
            if int(r["rollouts"]) != args.rollouts:
                missing.append(f"{path.relative_to(root)} has {r['rollouts']} rollouts, not {args.rollouts}")
                continue
            row[cell] = dict(successes=int(r["successes"]), pickups=int(r["pickups"]), rollouts=int(r["rollouts"]))
        source = root / "runs" / name / "settings_source.txt"
        seeds[str(seed)] = dict(cells=row, settings=source.read_text().strip() if source.is_file() else None,
                                successes=sum(c["successes"] for c in row.values()), pickups=sum(c["pickups"] for c in row.values()),
                                complete=len(row) == len(CELLS))
    if missing and not args.allow_missing:
        print(f"corrected_map_report: {len(missing)} missing or wrong items; nothing was written. Pass --allow-missing to report what is whole.", file=sys.stderr)
        for m in missing:
            print(f"  MISSING {m}", file=sys.stderr)
        return 2
    whole = [s for s, v in seeds.items() if v["complete"]]
    pooled = {cell: dict(successes=sum(seeds[s]["cells"][cell]["successes"] for s in whole), pickups=sum(seeds[s]["cells"][cell]["pickups"] for s in whole),
                         rollouts=args.rollouts * len(whole)) for cell in CELLS}
    candidate = max(whole, key=lambda s: (seeds[s]["successes"], seeds[s]["pickups"])) if whole else None
    # Experiment 61's base arm on the old scene, on the same three cells, when its matrix exists.
    old = None
    try:
        base = json.loads(MATRIX61.read_text())["arms"]["base"]["per_cell"]
        old = {cell: dict(successes=int(base[cell]["successes"]), rollouts=int(base[cell]["rollouts"])) for cell in CELLS}
    except (OSError, KeyError, ValueError, TypeError):
        pass
    comparison = None
    if old and whole:
        a, na = sum(c["successes"] for c in pooled.values()), sum(c["rollouts"] for c in pooled.values())
        b, nb = sum(c["successes"] for c in old.values()), sum(c["rollouts"] for c in old.values())
        pa, pb = a / na, b / nb
        se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
        comparison = dict(new_rate=round(pa, 4), old_rate=round(pb, 4), difference=round(pa - pb, 4), se=round(se, 4),
                          within_two_se=bool(abs(pa - pb) <= 2 * se), old_source=str(MATRIX61.relative_to(ROOT)))
    record = dict(experiment="75", seeds=seeds, pooled=pooled, candidate_seed=candidate, complete=not missing, missing=missing,
                  comparison_with_experiment_61_base=comparison, cells=list(CELLS), rollouts_per_cell=args.rollouts,
                  rule="the candidate is the seed with the most successes pooled over the three cells (ties: pickups); the retrain is "
                       "accepted for a live trial if its pooled success rate is within two standard errors of experiment 61's base arm "
                       "on the old scene, or above it", written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    lines = ["# Experiment 75: the ACT retrained on the corrected joint map", "",
             f"Successes of {args.rollouts} per cell (pickups in brackets).", "",
             "| Seed | " + " | ".join(CELLS) + " | All |", "|---|" + "---|" * (len(CELLS) + 1)]
    for s, v in seeds.items():
        cells = [f"{v['cells'][c]['successes']} ({v['cells'][c]['pickups']})" if c in v["cells"] else "missing" for c in CELLS]
        lines.append(f"| {s}{' (candidate)' if s == candidate else ''} | " + " | ".join(cells) + f" | {v['successes']} ({v['pickups']}) |")
    if whole:
        lines.append("| pooled | " + " | ".join(f"{pooled[c]['successes']} of {pooled[c]['rollouts']}" for c in CELLS) + " | |")
    if comparison:
        lines += ["", f"Pooled success rate {comparison['new_rate']:.3f} against {comparison['old_rate']:.3f} for experiment 61's base arm on the old "
                      f"scene (difference {comparison['difference']:+.3f}, standard error {comparison['se']:.3f}): "
                      + ("within two standard errors." if comparison["within_two_se"] else "NOT within two standard errors.")]
    if missing:
        lines += ["", f"**Incomplete: {len(missing)} items are missing.**"]
    (root / "report.json").write_text(json.dumps(record, indent=2) + "\n")
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
