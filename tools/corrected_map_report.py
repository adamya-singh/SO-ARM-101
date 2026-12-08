#!/usr/bin/env python3
"""Key 9013 (formerly Experiment 77): compact no-VAE ACT retrained on the corrected joint map (2026-12-07 redesign).
Reads evaluation cells for each arm (default: bb1e5, bb3e5) and seed (default: 202, 101, 303) under --root
and writes report.json and report.md: successes and pickups per arm/seed/cell, pooled per arm, arm comparison
(bb3e5 vs bb1e5), candidate run for the live trial, and the pre-registered comparison with Experiment 63's
base arm on the old scene across the same four cells.

  tools/corrected_map_report.py --root <results folder> [--arms bb1e5 bb3e5] [--seeds 202 101 303] [--rollouts 100] [--allow-missing]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

CELLS = ("servo", "servo_real_like_v1", "servo_real_like_offset_v1", "servo_bench_physics_v2")
ROOT = Path(__file__).resolve().parents[1]
MATRIX63 = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128/matrix.json"


def _two_prop(a: int, na: int, b: int, nb: int) -> dict:
    pa, pb = a / na, b / nb
    se = math.sqrt(pa * (1 - pa) / na + pb * (1 - pb) / nb)
    return dict(
        rate_a=round(pa, 4),
        rate_b=round(pb, 4),
        difference=round(pa - pb, 4),
        se=round(se, 4),
        within_two_se=bool(abs(pa - pb) <= 2 * se),
        a_not_worse_than_b=bool(pa >= pb - 2 * se),
    )


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["bb1e5", "bb3e5"])
    p.add_argument("--seeds", type=int, nargs="+", default=[202, 101, 303])
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()

    arms_data, missing = {}, []
    all_whole_runs: list[tuple[str, str, int, int]] = []

    for arm in args.arms:
        seeds_data = {}
        for seed in args.seeds:
            name = f"act_{arm}_s{seed}"
            row = {}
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
            succ = sum(c["successes"] for c in row.values())
            pick = sum(c["pickups"] for c in row.values())
            complete = len(row) == len(CELLS)
            seeds_data[str(seed)] = dict(
                run=name,
                cells=row,
                settings=source.read_text().strip() if source.is_file() else None,
                successes=succ,
                pickups=pick,
                complete=complete,
            )
            if complete:
                all_whole_runs.append((arm, str(seed), succ, pick))

        whole_seeds = [s for s, v in seeds_data.items() if v["complete"]]
        pooled = {
            cell: dict(
                successes=sum(seeds_data[s]["cells"][cell]["successes"] for s in whole_seeds),
                pickups=sum(seeds_data[s]["cells"][cell]["pickups"] for s in whole_seeds),
                rollouts=args.rollouts * len(whole_seeds),
            )
            for cell in CELLS
        }
        total_succ = sum(c["successes"] for c in pooled.values())
        total_pick = sum(c["pickups"] for c in pooled.values())
        total_roll = sum(c["rollouts"] for c in pooled.values())
        best_seed = max(whole_seeds, key=lambda s: (seeds_data[s]["successes"], seeds_data[s]["pickups"])) if whole_seeds else None
        seed_spread = (
            max(seeds_data[s]["successes"] for s in whole_seeds) - min(seeds_data[s]["successes"] for s in whole_seeds)
            if len(whole_seeds) >= 2
            else 0
        )
        arms_data[arm] = dict(
            seeds=seeds_data,
            pooled=pooled,
            total_successes=total_succ,
            total_pickups=total_pick,
            total_rollouts=total_roll,
            seed_spread=seed_spread,
            best_seed=best_seed,
            complete=len(whole_seeds) == len(args.seeds),
        )

    if missing and not args.allow_missing:
        print(
            f"corrected_map_report: {len(missing)} missing or wrong items; nothing was written. Pass --allow-missing to report what is whole.",
            file=sys.stderr,
        )
        for m in missing:
            print(f"  MISSING {m}", file=sys.stderr)
        return 2

    # Experiment 63's base arm on the old scene across the same four cells.
    old = None
    try:
        base = json.loads(MATRIX63.read_text())["arms"]["base"]["per_cell"]
        old = {cell: dict(successes=int(base[cell]["successes"]), rollouts=int(base[cell]["rollouts"])) for cell in CELLS}
    except (OSError, KeyError, ValueError, TypeError):
        pass

    comparisons_vs_exp63 = {}
    if old:
        b = sum(c["successes"] for c in old.values())
        nb = sum(c["rollouts"] for c in old.values())
        for arm, adata in arms_data.items():
            na = adata["total_rollouts"]
            if na > 0:
                c = _two_prop(adata["total_successes"], na, b, nb)
                comparisons_vs_exp63[arm] = dict(
                    new_rate=c["rate_a"],
                    old_rate=c["rate_b"],
                    difference=c["difference"],
                    se=c["se"],
                    within_two_se=c["within_two_se"],
                    accepted_for_live_trial=c["a_not_worse_than_b"],
                    old_source=str(MATRIX63.relative_to(ROOT)),
                )

    arm_comparison = None
    if "bb3e5" in arms_data and "bb1e5" in arms_data:
        na, nb = arms_data["bb3e5"]["total_rollouts"], arms_data["bb1e5"]["total_rollouts"]
        if na > 0 and nb > 0:
            arm_comparison = dict(
                arm_a="bb3e5",
                arm_b="bb1e5",
                **_two_prop(arms_data["bb3e5"]["total_successes"], na, arms_data["bb1e5"]["total_successes"], nb),
            )

    complete_arms = [a for a, v in arms_data.items() if v["total_rollouts"] > 0]
    winning_arm = max(complete_arms, key=lambda a: (arms_data[a]["total_successes"], arms_data[a]["total_pickups"])) if complete_arms else None
    candidate_tuple = max(all_whole_runs, key=lambda x: (x[2], x[3])) if all_whole_runs else None
    candidate_run = f"act_{candidate_tuple[0]}_s{candidate_tuple[1]}" if candidate_tuple else None
    accepted = comparisons_vs_exp63.get(winning_arm, {}).get("accepted_for_live_trial") if winning_arm else None

    record = dict(
        experiment="9013",
        architecture="d256_ff1024_e2_novae",
        arms=arms_data,
        winning_arm=winning_arm,
        candidate_run=candidate_run,
        accepted_for_live_trial=accepted,
        complete=not missing,
        missing=missing,
        comparisons_vs_experiment_63_base=comparisons_vs_exp63,
        bb3e5_vs_bb1e5=arm_comparison,
        cells=list(CELLS),
        rollouts_per_cell=args.rollouts,
        rule="candidate is the individual run (arm, seed) with the most successes pooled over the four cells (ties: pickups); "
             "the retrain is accepted for a live trial if the winning arm's pooled success rate is within two standard errors "
             "of Experiment 63's base arm on the old scene, or above it",
        written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    )

    lines = [
        "# Key 9013 (formerly Experiment 77): compact no-VAE ACT retrained on the corrected joint map",
        "",
        f"Architecture: `d256_ff1024_e2_novae` (14.0M). Successes of {args.rollouts} per cell (pickups in brackets).",
        "",
        "| Arm / Seed | " + " | ".join(CELLS) + " | All |",
        "|---|" + "---|" * (len(CELLS) + 1),
    ]
    for arm, adata in arms_data.items():
        for s, v in adata["seeds"].items():
            tag = " (candidate)" if v["run"] == candidate_run else ""
            cells = [
                f"{v['cells'][c]['successes']} ({v['cells'][c]['pickups']})" if c in v["cells"] else "missing"
                for c in CELLS
            ]
            lines.append(f"| `{v['run']}`{tag} | " + " | ".join(cells) + f" | {v['successes']} ({v['pickups']}) |")
        if adata["total_rollouts"] > 0:
            pooled_cells = " | ".join(
                f"{adata['pooled'][c]['successes']}/{adata['pooled'][c]['rollouts']}" for c in CELLS
            )
            lines.append(
                f"| **{arm} pooled** | {pooled_cells} | **{adata['total_successes']}/{adata['total_rollouts']}** ({adata['total_pickups']}) |"
            )
    if comparisons_vs_exp63:
        lines.append("")
        for arm, comp in comparisons_vs_exp63.items():
            verdict = "ACCEPTED (>= old - 2 SE)." if comp["accepted_for_live_trial"] else "NOT ACCEPTED (< old - 2 SE)."
            lines.append(
                f"- `{arm}` vs Exp 63 base (old scene, 4 cells): {comp['new_rate']:.3f} vs {comp['old_rate']:.3f} "
                f"(diff {comp['difference']:+.3f}, SE {comp['se']:.3f}) -> {verdict}"
            )
    if arm_comparison:
        lines.append(
            f"- `bb3e5` vs `bb1e5`: {arm_comparison['rate_a']:.3f} vs {arm_comparison['rate_b']:.3f} "
            f"(diff {arm_comparison['difference']:+.3f}, SE {arm_comparison['se']:.3f})"
        )
    if missing:
        lines += ["", f"**Incomplete: {len(missing)} items are missing.**"]

    (root / "report.json").write_text(json.dumps(record, indent=2) + "\n")
    (root / "report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(main())
