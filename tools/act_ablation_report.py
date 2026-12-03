"""Report for ACT architecture/speed ablations against the shared 52M VAE baseline (2026-12-02).

Compares one or more ACT arms (e.g., ``no_vae``, ``no_vae_lr3e-4`` or ``d256_ff1024_e4``, ``d256_ff1024_e2``,
``d128_ff512_e2``, ``d256_ff1024_e2_novae``) against the full 52M VAE baseline (``lr1e-4_bb1e-5_kl10_steps40000``)
using the exact same pooled 4-cell x 3-seed (1,200 rollouts) 2-SE rule as ``tools/act_baseline_select.py``:

    D       = sum_s a_s - sum_s b_s
    SE_seed = sqrt(n * v_A + n * v_B)
    SE_bin  = sqrt(N_A p_A (1 - p_A) + N_B p_B (1 - p_B))
    SE(D)   = max(SE_seed, SE_bin)

An arm holds accuracy if it does not diverge on any seed (non-finite held-out loss or final held-out start-90 > 10x
its minimum) and does not lose to the baseline by more than 2 * SE(D). Also reports per-cell comparisons, 95% CIs
in percentage points, parameter counts, held-out start-90 MSE, median closure error, and measured training speed.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from act_baseline_select import CELLS, SEEDS, compare  # noqa: E402


def _finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def _read_curve_diverged(curve_path: Path, final_val) -> tuple[bool, float | None]:
    if not _finite(final_val):
        return True, None
    final_f = float(final_val)
    vals = []
    if curve_path.exists():
        for line in curve_path.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            v = row.get("heldout_start_90")
            if not _finite(v):
                return True, None
            vals.append(float(v))
    mn = min(vals) if vals else final_f
    return (final_f > 10.0 * mn if mn > 0 else False), mn


def _read_speed(run_dir: Path) -> dict:
    tlog = run_dir / "train.log"
    sps = []
    if tlog.exists():
        txt = tlog.read_text(encoding="utf-8", errors="replace")
        sps = [float(m.group(1)) for m in re.finditer(r"VLA step \d+/\d+ .*? (\d+\.\d+) samples/s", txt)]
    med_sps = sorted(sps)[len(sps) // 2] if sps else None
    prog = run_dir / "progress.json"
    wall_min = None
    if prog.exists():
        p = json.loads(prog.read_text(encoding="utf-8"))
        if p.get("started_at") and p.get("updated_at"):
            wall_min = round((float(p["updated_at"]) - float(p["started_at"])) / 60.0, 1)
    return dict(median_samples_per_s=round(med_sps, 1) if med_sps is not None else None, wall_minutes=wall_min)


def _load_arm(
    arm_name: str,
    run_root: Path,
    run_prefix: str,
    seeds: list[int],
    cells: list[str],
    expected_rollouts: int,
) -> tuple[dict, list[str]]:
    missing = []
    per_seed = {}
    for seed in seeds:
        rname = f"{run_prefix}_s{seed}"
        rdir = run_root / "runs" / rname
        rpath = rdir / "result.json"
        if not rpath.exists():
            missing.append(str(rpath))
            continue
        res = json.loads(rpath.read_text(encoding="utf-8"))
        final_ho = res.get("final", {}).get("heldout_start_90")
        div, min_ho = _read_curve_diverged(rdir / "heldout_curve.jsonl", final_ho)
        speed = _read_speed(rdir)
        cell_rows = {}
        for cell in cells:
            cpath = run_root / "evals" / f"{rname}__{cell}" / "result.json"
            if not cpath.exists():
                missing.append(str(cpath))
                continue
            cr = json.loads(cpath.read_text(encoding="utf-8"))
            got_n = int(cr.get("rollouts", 0))
            if got_n != expected_rollouts:
                missing.append(f"{cpath} (has {got_n} rollouts, expected {expected_rollouts})")
                continue
            cell_rows[cell] = dict(
                successes=int(cr["successes"]),
                pickups=int(cr["pickups"]),
                rollouts=got_n,
                closure_median_mm=cr.get("closure", {}).get("lateral_median_mm"),
            )
        if len(cell_rows) == len(cells):
            per_seed[str(seed)] = dict(
                run=rname,
                params_total=int(res.get("info", {}).get("parameters_total", 0)),
                heldout_start_90=float(final_ho) if _finite(final_ho) else "nan",
                min_heldout_start_90=min_ho,
                diverged=div,
                speed=speed,
                cells=cell_rows,
                total_successes=sum(c["successes"] for c in cell_rows.values()),
                total_pickups=sum(c["pickups"] for c in cell_rows.values()),
                total_rollouts=sum(c["rollouts"] for c in cell_rows.values()),
            )
    complete = len(per_seed) == len(seeds)
    seed_totals = [per_seed[str(s)]["total_successes"] for s in seeds if str(s) in per_seed]
    n_roll = sum(per_seed[str(s)]["total_rollouts"] for s in seeds if str(s) in per_seed)
    n_succ = sum(seed_totals)
    n_pick = sum(per_seed[str(s)]["total_pickups"] for s in seeds if str(s) in per_seed)
    diverged_seeds = [s for s in seeds if str(s) in per_seed and per_seed[str(s)]["diverged"]]
    ho_vals = [per_seed[str(s)]["heldout_start_90"] for s in seeds if str(s) in per_seed and _finite(per_seed[str(s)]["heldout_start_90"])]
    sps_vals = [per_seed[str(s)]["speed"]["median_samples_per_s"] for s in seeds if str(s) in per_seed and per_seed[str(s)]["speed"]["median_samples_per_s"] is not None]
    wall_vals = [per_seed[str(s)]["speed"]["wall_minutes"] for s in seeds if str(s) in per_seed and per_seed[str(s)]["speed"]["wall_minutes"] is not None]
    params_vals = [per_seed[str(s)]["params_total"] for s in seeds if str(s) in per_seed and per_seed[str(s)]["params_total"]]
    per_cell = {}
    for cell in cells:
        cs = [per_seed[str(s)]["cells"][cell]["successes"] for s in seeds if str(s) in per_seed]
        cp = [per_seed[str(s)]["cells"][cell]["pickups"] for s in seeds if str(s) in per_seed]
        cr = [per_seed[str(s)]["cells"][cell]["rollouts"] for s in seeds if str(s) in per_seed]
        per_cell[cell] = dict(
            per_seed_successes={str(s): per_seed[str(s)]["cells"][cell]["successes"] for s in seeds if str(s) in per_seed},
            pooled_successes=sum(cs),
            pooled_pickups=sum(cp),
            pooled_rollouts=sum(cr),
        )
    summary = dict(
        arm=arm_name,
        complete=complete,
        diverged=bool(diverged_seeds),
        diverged_seeds=diverged_seeds,
        params_total=params_vals[0] if params_vals else None,
        pooled_successes=n_succ,
        pooled_pickups=n_pick,
        pooled_rollouts=n_roll,
        per_seed_totals={str(s): per_seed[str(s)]["total_successes"] for s in seeds if str(s) in per_seed},
        mean_heldout_start_90=(sum(ho_vals) / len(ho_vals)) if ho_vals else None,
        median_samples_per_s=(sum(sps_vals) / len(sps_vals)) if sps_vals else None,
        mean_wall_minutes=(sum(wall_vals) / len(wall_vals)) if wall_vals else None,
        per_cell=per_cell,
        seeds=per_seed,
    )
    return summary, missing


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, required=True, help="experiment results folder")
    p.add_argument("--baseline-root", type=Path, required=True, help="results folder holding the shared 52M VAE baseline")
    p.add_argument("--baseline-prefix", default="lr1e-4_bb1e-5_kl10_steps40000", help="baseline run prefix before _s<seed>")
    p.add_argument("--arms", nargs="+", required=True, help="arm run prefixes before _s<seed>")
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    p.add_argument("--rollouts", type=int, default=100)
    p.add_argument("--title", default="ACT ablation report")
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)

    missing = []
    base, m_base = _load_arm("base", args.baseline_root, args.baseline_prefix, args.seeds, args.cells, args.rollouts)
    missing.extend(m_base)
    arms = {"base": base}
    for arm in args.arms:
        data, m = _load_arm(arm, args.root, arm, args.seeds, args.cells, args.rollouts)
        arms[arm] = data
        missing.extend(m)

    if missing and not args.allow_missing:
        for item in missing:
            print(f"act_ablation_report: missing {item}", file=sys.stderr)
        return 2

    base_totals = [base["per_seed_totals"][str(s)] for s in args.seeds if str(s) in base["per_seed_totals"]]
    base_sps = base.get("median_samples_per_s")
    comparisons = {}
    for arm in args.arms:
        a = arms[arm]
        a_totals = [a["per_seed_totals"][str(s)] for s in args.seeds if str(s) in a["per_seed_totals"]]
        pooled_cmp = compare(a_totals, base_totals, a["pooled_rollouts"], base["pooled_rollouts"]) if (a_totals and base_totals) else None
        holds = None
        ci95_pp = None
        if pooled_cmp is not None and pooled_cmp["se"] is not None and base["pooled_rollouts"] > 0:
            d = pooled_cmp["difference"]
            se = pooled_cmp["se"]
            holds = (not a["diverged"]) and (d >= -2.0 * se)
            n = base["pooled_rollouts"]
            ci95_pp = [round(100.0 * (d - 1.96 * se) / n, 2), round(100.0 * (d + 1.96 * se) / n, 2)]
        per_cell_cmp = {}
        for cell in args.cells:
            ac = [a["per_cell"][cell]["per_seed_successes"][str(s)] for s in args.seeds if str(s) in a["per_cell"][cell]["per_seed_successes"]]
            bc = [base["per_cell"][cell]["per_seed_successes"][str(s)] for s in args.seeds if str(s) in base["per_cell"][cell]["per_seed_successes"]]
            if ac and bc:
                per_cell_cmp[cell] = compare(ac, bc, a["per_cell"][cell]["pooled_rollouts"], base["per_cell"][cell]["pooled_rollouts"])
        speedup = round(a["median_samples_per_s"] / base_sps, 2) if (a.get("median_samples_per_s") and base_sps) else None
        comparisons[arm] = dict(
            pooled=pooled_cmp,
            holds_accuracy=holds,
            ci95_pp=ci95_pp,
            speedup_vs_base=speedup,
            per_cell=per_cell_cmp,
        )

    payload = dict(
        title=args.title,
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        complete=not missing,
        missing=missing,
        seeds=args.seeds,
        cells=args.cells,
        rollouts_per_cell=args.rollouts,
        baseline=dict(root=str(args.baseline_root), prefix=args.baseline_prefix),
        arms=arms,
        comparisons=comparisons,
    )

    lines = [f"# {args.title}", "", f"Generated {payload['generated_at']}. Complete: {payload['complete']}.", ""]
    lines.append("| Arm | Params | Speed (samples/s) | Speedup | Pooled successes | Pickups | Held-out start-90 | Diff vs base (2 SE) | Holds? |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for name in ["base", *args.arms]:
        a = arms[name]
        pt = f"{a['params_total']/1e6:.1f}M" if a["params_total"] else "-"
        sp = f"{a['median_samples_per_s']:.1f}" if a["median_samples_per_s"] else "-"
        ho = f"{a['mean_heldout_start_90']:.2e}" if a["mean_heldout_start_90"] is not None else "-"
        succ = f"{a['pooled_successes']} / {a['pooled_rollouts']}"
        pick = str(a["pooled_pickups"])
        if name == "base":
            lines.append(f"| {name} | {pt} | {sp} | 1.00x | {succ} | {pick} | {ho} | baseline | baseline |")
        else:
            c = comparisons[name]
            su = f"{c['speedup_vs_base']:.2f}x" if c["speedup_vs_base"] is not None else "-"
            pc = c["pooled"]
            if pc and pc["threshold"] is not None:
                src = "b" if pc["se_source"] == "binomial" else "s"
                diff_s = f"{pc['difference']:+.0f} ({pc['threshold']:.1f} {src})"
            else:
                diff_s = "-"
            verdict = "DIVERGED" if a["diverged"] else ("HOLDS" if c["holds_accuracy"] else ("DROPS" if c["holds_accuracy"] is False else "-"))
            lines.append(f"| {name} | {pt} | {sp} | {su} | {succ} | {pick} | {ho} | {diff_s} | {verdict} |")

    lines.append("")
    lines.append("## Per-cell pooled successes")
    lines.append("")
    lines.append("| Arm | " + " | ".join(args.cells) + " |")
    lines.append("|---|" + "|".join(["---:"] * len(args.cells)) + "|")
    for name in ["base", *args.arms]:
        a = arms[name]
        row = [f"{a['per_cell'][c]['pooled_successes']}/{a['per_cell'][c]['pooled_rollouts']}" for c in args.cells]
        lines.append(f"| {name} | " + " | ".join(row) + " |")
    md = "\n".join(lines) + "\n"

    args.root.mkdir(parents=True, exist_ok=True)
    (args.root / "report.json").write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")
    (args.root / "report.md").write_text(md, encoding="utf-8")
    print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
