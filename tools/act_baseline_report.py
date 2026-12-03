"""The arms of experiment 63 on the chosen ACT settings and length (2026-11-28).

Reads ``selection.json`` (tools/act_baseline_select.py, both stages) for the chosen setting and length, then the
arms' runs and evaluation cells under ``--root``:

  base      capture_v2                               the chosen setting's own runs from the sweep or the length check
  prev      capture_v2, --prev-commands 3            the last three commands as an input

It was a two-by-two until 2026-11-29: the arms off and offprev (capture_v3, joint offsets on the readings only) were
withdrawn before they ran, because experiment 60 showed that case is not the real arm's (the note says what replaces them).

and writes ``matrix.json`` and ``matrix.md``: successes and pickups per arm and cell, per seed and pooled over the
seeds, the final held-out start-90 loss per seed, and each arm against base.

The rule for "helps" (notes/act-baseline-redo-20261128.md): an arm helps in a cell if its pooled successes there beat
base's by more than 2 standard errors of the difference. SE(D) is the larger of the seed-spread value
sqrt(n * v_arm + n * v_base) (v = sample variance of the per-seed successes in that cell, n = number of seeds) and the
binomial value sqrt(N p_arm (1 - p_arm) + N p_base (1 - p_base)) (N = that cell's rollouts pooled over the seeds). It
is the same function as tools/act_baseline_select.py; "all" applies it to the totals over the four cells.

A missing run or evaluation is an error (exit 2, every missing item named) unless ``--allow-missing``.

  tools/act_baseline_report.py --root <results folder>
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act_baseline_select as S  # noqa: E402

# off and offprev (capture_v3, readings-only joint offsets) were withdrawn on 2026-11-29 before they ran; see the note.
ARM_SPEC = dict(base=dict(prev_commands=0, capture="capture_v2"), prev=dict(prev_commands=3, capture="capture_v2"))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=S.DEFAULT_ROOT)
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=list(S.SEEDS))
    p.add_argument("--cells", nargs="+", default=list(S.CELLS))
    p.add_argument("--rollouts", type=int, default=S.ROLLOUTS_PER_CELL)
    p.add_argument("--prev-commands", type=int, default=3)
    args = p.parse_args(argv)
    root = args.root.resolve()
    try:
        chosen = json.loads((root / "selection.json").read_text())["chosen"]
        setting, steps = chosen["name"], int(chosen["steps"])
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"act_baseline_report: {root / 'selection.json'} holds no final choice ({type(exc).__name__}: {exc}); "
              f"run act_baseline_select.py --stage sweep, then --stage length", file=sys.stderr)
        return 2
    arms = {}
    for arm, spec in ARM_SPEC.items():
        arms[arm] = S.summarize(root, setting, steps, args.seeds, cells=args.cells, rollouts=args.rollouts, arm=arm,
                                prev_commands=args.prev_commands if spec["prev_commands"] else 0, capture=spec["capture"])
    problems = [q for a in arms.values() for q in a["problems"]]
    if problems and not args.allow_missing:
        print(f"act_baseline_report: {len(problems)} missing or wrong items; nothing was written. Pass --allow-missing to report what is whole.",
              file=sys.stderr)
        for q in problems:
            print(f"  MISSING {q}", file=sys.stderr)
        return 2
    seeds = [str(s) for s in args.seeds]
    against_base = {}
    base = arms["base"]
    for arm, a in arms.items():
        if arm == "base" or not (a["complete"] and base["complete"]):
            continue
        rows = {}
        for cell in list(args.cells) + ["all"]:
            mine = a["per_seed_successes"] if cell == "all" else a["per_cell"][cell]["per_seed_successes"]
            theirs = base["per_seed_successes"] if cell == "all" else base["per_cell"][cell]["per_seed_successes"]
            n = (a["pooled_rollouts"] if cell == "all" else a["per_cell"][cell]["rollouts"])
            c = S.compare([mine[s] for s in seeds], [theirs[s] for s in seeds], n, n)
            rows[cell] = dict(difference=c["difference"], se=c["se"], threshold=c["threshold"], helps=c["wins"], se_seed_spread=c["se_seed_spread"],
                              se_binomial=c["se_binomial"], se_source=c["se_source"],
                              arm_per_seed=c["a_per_seed"], base_per_seed=c["b_per_seed"])
        against_base[arm] = rows
    record = dict(experiment="61", setting=setting, steps=steps, seeds=args.seeds, cells=list(args.cells), rollouts_per_cell=args.rollouts,
                  complete=not problems, missing=problems, rule="an arm helps in a cell if D > 2 * SE(D), SE(D) = the larger of the seed-spread value "
                  "sqrt(n * v_arm + n * v_base) and the binomial value over that cell's pooled rollouts", arms=arms, against_base=against_base,
                  written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    lines = [f"# Experiment 63: the arms on {setting} at {steps} steps", "",
             f"Successes of {args.rollouts} per cell and seed (seeds {', '.join(seeds)}), then pooled; pickups pooled in brackets.", "",
             "| Arm | " + " | ".join(args.cells) + " | All cells | Held-out start 90 per seed | Diverged |", "|---|" + "---|" * (len(args.cells) + 3)]
    for arm, a in arms.items():
        if not a["complete"]:
            lines.append(f"| {arm} | " + " | ".join(["incomplete"] * (len(args.cells) + 3)) + " |")
            continue
        cells = [" / ".join(str(a["per_cell"][c]["per_seed_successes"][s]) for s in seeds)
                 + f" = {a['per_cell'][c]['successes']} / {a['per_cell'][c]['rollouts']} [{a['per_cell'][c]['pickups']}]" for c in args.cells]
        lines.append(f"| {arm} | " + " | ".join(cells) + f" | {' / '.join(str(a['per_seed_successes'][s]) for s in seeds)} = {a['pooled_successes']} / "
                     f"{a['pooled_rollouts']} [{a['pooled_pickups']}] | " + " / ".join(S._fmt(a["per_seed_heldout"][s]) for s in seeds)
                     + f" | {'yes, seeds ' + str(a['diverged_seeds']) if a['diverged'] else 'no'} |")
    lines += ["", "Against base: difference in pooled successes; in brackets 2 SE and which standard error was the larger "
              "(s = seed spread, b = binomial); HELPS when the difference is larger.", "",
              "| Arm | " + " | ".join(args.cells) + " | All cells |", "|---|" + "---|" * (len(args.cells) + 1)]
    for arm, rows in against_base.items():
        lines.append(f"| {arm} | " + " | ".join(f"{rows[c]['difference']:+.0f} ({S._fmt(rows[c]['threshold'], '{:.1f}')} {(rows[c]['se_source'] or '-')[0]})"
                                                + (" HELPS" if rows[c]["helps"] else "") for c in list(args.cells) + ["all"]) + " |")
    if problems:
        lines += ["", f"**Incomplete (--allow-missing): {len(problems)} items are missing.**"]
    for path, text in ((root / "matrix.json", json.dumps(S.json_safe(record), indent=2, allow_nan=False) + "\n"),
                       (root / "matrix.md", "\n".join(lines) + "\n")):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
