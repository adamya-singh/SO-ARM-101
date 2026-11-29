"""Choose the settings and training length of the SmolVLA and pi0.5 baselines, by experiment 61's rules (2026-11-29).

The two big pretrained models get the treatment the ACT got in experiment 61 (notes/act-baseline-redo-20261128.md):
every setting of a small grid trained to full length on seeds 202, 101 and 303, every policy scored on the same four
cells of 100 unseen placements, the setting and then the length chosen by a rule written before any run. This tool
reads the runs and applies those rules; it trains and evaluates nothing. The rule, the divergence test and the
standard error are tools/act_baseline_select.py's, imported from there, so the three models are judged alike.

``--model smolvla`` (notes/smolvla-baseline-20261129.md): learning rate {3e-5, 1e-4, 3e-4} x batch {32, 64}, named
``lr1e-4_b32``; 60,000 steps, length check at 120,000; current settings ``lr1e-4_b32`` (experiment 56's).
``--model pi05`` (notes/pi05-baseline-20261129.md): learning rate {1e-5, 2.5e-5, 6e-5} x what is trained {lora,
expert}, named ``lr2.5e-5_lora``; ``lora`` trains the action expert and rank-16 LoRA adapters in the vision-language
model (adapter learning rate four times the expert's), ``expert`` trains the action expert alone; 20,000 steps,
length check at 40,000; current settings ``lr2.5e-5_lora`` (experiment 56's).

Layout under ``--root`` (written by simulation_code/queue_vla_baselines_20261129.sh):

  runs/<setting>_steps<N>_s<seed>/{result.json | pi05_result.json}, heldout_curve.jsonl    the model's trainer
  evals/<run name>__<cell>/result.json                                                     tools/eval_policy.py
  selection.json, selection.md, report.json, report.md                                     this tool

  tools/vla_baseline_select.py --model smolvla --root <folder> --stage sweep | length | report
  tools/vla_baseline_select.py --model smolvla --root <folder> --print sweep | final
  tools/vla_baseline_select.py --model smolvla --flags <setting>      the trainer's flags for a setting (queue script)
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import act_baseline_select as abs_  # noqa: E402

EXPERIMENTS = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments"
ACT_ROOT = EXPERIMENTS / "act_baseline_redo_20261128"
SEEDS = (202, 101, 303)
CELLS = abs_.CELLS
LORA_LR_FACTOR = 4.0        # experiment 56's ratio: adapters at 1e-4 beside an expert at 2.5e-5

MODELS = {
    "smolvla": dict(title="SmolVLA", folder="smolvla_baseline_20261129", axis=("b", ("32", "64")), rates=("3e-5", "1e-4", "3e-4"),
                    current="lr1e-4_b32", steps=60000, long_steps=120000, result="result.json", checkpoint="smolvla.pt"),
    "pi05": dict(title="pi0.5", folder="pi05_baseline_20261129", axis=("", ("lora", "expert")), rates=("1e-5", "2.5e-5", "6e-5"),
                 current="lr2.5e-5_lora", steps=20000, long_steps=40000, result="pi05_result.json", checkpoint="pi05.pt"),
}


def settings(model: str) -> tuple[str, ...]:
    spec = MODELS[model]
    prefix, values = spec["axis"]
    return tuple(f"lr{lr}_{prefix}{v}" for lr in spec["rates"] for v in values)


def parse_setting(model: str, name: str) -> dict:
    """``lr1e-4_b64`` (SmolVLA) or ``lr2.5e-5_lora`` (pi0.5) -> its values, or ValueError."""
    parts = name.split("_")
    prefix, values = MODELS[model]["axis"]
    if len(parts) != 2 or not parts[0].startswith("lr") or not parts[1].startswith(prefix) or parts[1][len(prefix):] not in values:
        raise ValueError(f"{name!r} is not a {model} setting name like {MODELS[model]['current']}")
    out = dict(name=name, lr=float(parts[0][2:]))
    if model == "smolvla":
        out["batch"] = int(parts[1][1:])
    else:
        out["scope"] = "expert_lora" if parts[1] == "lora" else "expert"
        out["lora_lr"] = LORA_LR_FACTOR * out["lr"] if parts[1] == "lora" else None
    return out


def trainer_flags(model: str, name: str) -> str:
    s = parse_setting(model, name)
    lr = name.split("_")[0][2:]
    if model == "smolvla":
        return f"--lr {lr} --batch {s['batch']} --micro 32"       # batch 64 is two micro-batches of 32, so memory does not change
    if s["scope"] == "expert_lora":
        return f"--lr {lr} --scope expert_lora --lora-lr {s['lora_lr']:g} --lora-rank 16"
    return f"--lr {lr} --scope expert"


def run_name(setting: str, steps: int, seed: int) -> str:
    return f"{setting}_steps{int(steps)}_s{int(seed)}"


def _load(path: Path):
    return json.loads(path.read_text())


def read_run(model: str, root: Path, name: str, *, setting: str, steps: int, seed: int, cells=CELLS, rollouts: int = 100) -> dict:
    """One trained policy and its evaluation cells; ``problems`` lists everything that is missing or wrong."""
    spec, problems = MODELS[model], []
    row = dict(run=name, seed=int(seed), problems=problems, heldout_final=None, heldout_min=None, heldout_min_step=None,
               diverged=None, diverged_reason=None, cells={}, successes=None, pickups=None, rollouts=None)
    result_path, curve_path = root / "runs" / name / spec["result"], root / "runs" / name / "heldout_curve.jsonl"
    if not result_path.exists():
        problems.append(f"training run missing: {result_path}")
    else:
        result = _load(result_path)
        config, want = result["identity"]["config"], parse_setting(model, setting)
        expected = dict(learning_rate=want["lr"], max_steps=int(steps), seed=int(seed))
        if model == "smolvla":
            expected["batch_size"] = want["batch"]
        else:
            expected["train_scope"] = want["scope"]
            if want["lora_lr"] is not None:
                expected["lora_learning_rate"] = want["lora_lr"]
        got = {k: config.get(k) for k in expected}
        same = all((got[k] == v) if isinstance(v, str) else (got[k] is not None and math.isclose(float(got[k]), float(v), rel_tol=1e-9))
                   for k, v in expected.items())
        if not same:
            problems.append(f"{result_path} was trained with {got}, its name says {expected}")
        manifests = [str(m) for m in result["identity"].get("train_manifests", [])]
        if not all("/capture_v2/" in m for m in manifests):
            problems.append(f"{result_path} was trained on {manifests}, expected the capture capture_v2")
        final = float(result["final"]["heldout_start_90"])
        row["heldout_final"] = final
        if not curve_path.exists():
            problems.append(f"held-out curve missing: {curve_path}")
        else:
            curve = abs_.read_curve(curve_path)
            values = [v for _, v in curve] + [final]
            finite = [(s, v) for s, v in curve + [(int(steps), final)] if math.isfinite(v)]
            if finite:
                row["heldout_min_step"], row["heldout_min"] = min(finite, key=lambda sv: sv[1])
            if not all(math.isfinite(v) for v in values):
                row["diverged"], row["diverged_reason"] = True, "a held-out loss is not finite"
            elif final > abs_.DIVERGED_FACTOR * row["heldout_min"]:
                row["diverged"] = True
                row["diverged_reason"] = (f"final held-out loss {final:.3g} is {final / row['heldout_min']:.1f}x its minimum "
                                          f"{row['heldout_min']:.3g} (step {row['heldout_min_step']})")
            else:
                row["diverged"] = False
            # Is the curve still falling when the run ends? Reported beside the counts; it decides nothing by itself.
            tail = [v for s, v in curve if s >= 0.75 * int(steps)]
            if len(tail) >= 2 and all(math.isfinite(v) for v in tail):
                row["heldout_last_quarter_change"] = tail[-1] / tail[0] - 1.0
    for cell in cells:
        path = root / "evals" / f"{name}__{cell}" / "result.json"
        if not path.exists():
            problems.append(f"evaluation missing: {path}")
            continue
        r = _load(path)
        identity = r.get("identity") or {}
        if int(r["rollouts"]) != int(rollouts):
            problems.append(f"{path} has {r['rollouts']} rollouts, expected {rollouts}")
        if not str(identity.get("checkpoint", "")).endswith(f"runs/{name}/model/{spec['checkpoint']}"):
            problems.append(f"{path} evaluated {identity.get('checkpoint')}, not this run's checkpoint")
        if int(identity.get("execute", -1)) != abs_.EXECUTE:
            problems.append(f"{path} was run at execute {identity.get('execute')}, expected {abs_.EXECUTE}")
        row["cells"][cell] = dict(successes=int(r["successes"]), pickups=int(r["pickups"]), rollouts=int(r["rollouts"]),
                                  safety_frames=r.get("safety_frames"), lateral_median_mm=(r.get("closure") or {}).get("lateral_median_mm"))
    if len(row["cells"]) == len(cells):
        for key in ("successes", "pickups", "rollouts"):
            row[key] = sum(c[key] for c in row["cells"].values())
    return row


def summarize(model: str, root: Path, setting: str, steps: int, seeds, *, cells=CELLS, rollouts: int = 100) -> dict:
    """A setting at one length over its seeds, in the shape tools/act_baseline_select.py's ``decide`` and ``table`` read."""
    runs = [read_run(model, root, run_name(setting, steps, seed), setting=setting, steps=steps, seed=seed, cells=cells, rollouts=rollouts)
            for seed in seeds]
    problems = [p for r in runs for p in r["problems"]]
    whole = not problems
    out = dict(parse_setting(model, setting), steps=int(steps), complete=whole, problems=problems, runs=runs,
               diverged=any(r["diverged"] for r in runs), diverged_seeds=[r["seed"] for r in runs if r["diverged"]],
               per_seed_successes={str(r["seed"]): r["successes"] for r in runs}, per_seed_pickups={str(r["seed"]): r["pickups"] for r in runs},
               per_seed_heldout={str(r["seed"]): r["heldout_final"] for r in runs},
               per_seed_last_quarter_change={str(r["seed"]): r.get("heldout_last_quarter_change") for r in runs})
    finals = [r["heldout_final"] for r in runs if r["heldout_final"] is not None]
    out["mean_heldout"] = sum(finals) / len(finals) if finals else None
    if whole:
        out["pooled_successes"] = sum(r["successes"] for r in runs)
        out["pooled_pickups"] = sum(r["pickups"] for r in runs)
        out["pooled_rollouts"] = sum(r["rollouts"] for r in runs)
        out["per_cell"] = {c: dict(successes=sum(r["cells"][c]["successes"] for r in runs), pickups=sum(r["cells"][c]["pickups"] for r in runs),
                                   rollouts=sum(r["cells"][c]["rollouts"] for r in runs),
                                   per_seed_successes={str(r["seed"]): r["cells"][c]["successes"] for r in runs}) for c in cells}
    else:
        out.update(pooled_successes=None, pooled_pickups=None, pooled_rollouts=None, per_cell=None)
    return out


def fail_missing(problems: list[str], stage: str) -> None:
    print(f"vla_baseline_select --stage {stage}: {len(problems)} missing or wrong items; nothing was written. "
          f"Finish them, or pass --allow-missing to rank only what is whole.", file=sys.stderr)
    for p in problems:
        print(f"  MISSING {p}", file=sys.stderr)
    raise SystemExit(2)


def _write(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def write_selection(args, record: dict) -> None:
    spec = MODELS[args.model]
    record["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    lines = [f"# Experiment {args.experiment}: selection of the {spec['title']} baseline's settings and length", "",
             f"Written by tools/vla_baseline_select.py at {record['written_at']}. Rule (experiment 61's): {abs_.RULE}. A setting is diverged if "
             f"any seed has a held-out loss that is not finite or a final held-out loss more than {abs_.DIVERGED_FACTOR:g} times its minimum.", ""]
    for stage in ("sweep", "length"):
        block = record.get(stage)
        if not block:
            continue
        order = {name: i + 1 for i, name in enumerate(block["decision"]["ranking"])}
        rows = sorted(block["candidates"], key=lambda r: (order.get(r["name_key"], 10 ** 6), r["name_key"]))
        lines += abs_.table([(order.get(r["name_key"], "-"), r) for r in rows], block["seeds"],
                            f"Sweep: {block['steps']:,}-step runs" if stage == "sweep" else "Length: the chosen setting at two lengths")
        lines += abs_.comparison_lines(block["decision"])
        if stage == "length":
            falling = block.get("still_falling")
            if falling is not None:
                lines += [f"Held-out loss over the last quarter of the longer runs changed by {', '.join(f'{v:+.0%}' for v in falling['changes'])} "
                          f"(per seed). {'It was still falling by more than 10% on every seed: the longer length may not be the end of it.' if falling['all_falling'] else 'It was not still falling by more than 10% on every seed.'}", ""]
        if not block["complete"]:
            lines += [f"**This stage is incomplete (--allow-missing): {len(block['missing'])} items are missing.**", ""]
    final = record.get("chosen")
    if final:
        lines += [f"Final choice: {final['name']} at {final['steps']} steps ({'changed from' if final['changed'] else 'the same as'} "
                  f"the previous {spec['current']} at {spec['steps']:,} steps).", ""]
    _write(args.root / "selection.json", json.dumps(abs_.json_safe(record), indent=2, allow_nan=False) + "\n")
    _write(args.root / "selection.md", "\n".join(lines))
    print("\n".join(lines))


def stage_sweep(args) -> dict:
    candidates = [summarize(args.model, args.root, s, args.steps, args.seeds, cells=args.cells, rollouts=args.rollouts) for s in args.settings]
    for c in candidates:
        c["name_key"] = c["name"]
    problems = [p for c in candidates for p in c["problems"]]
    if problems and not args.allow_missing:
        fail_missing(problems, "sweep")
    decision = abs_.decide(candidates, args.current, "settings")
    block = dict(stage="sweep", rule=abs_.RULE, steps=args.steps, seeds=list(args.seeds), cells=list(args.cells), rollouts_per_cell=args.rollouts,
                 complete=not problems, missing=problems, candidates=candidates, decision=decision, chosen=parse_setting(args.model, decision["chosen"]))
    return dict(experiment=str(args.experiment), model=args.model, sweep=block)     # a new sweep choice drops any earlier length block


def stage_length(args) -> dict:
    path = args.root / "selection.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run --stage sweep first")
    record = _load(path)
    setting = record["sweep"]["chosen"]["name"]
    candidates = []
    for steps in (args.steps, args.long_steps):
        c = summarize(args.model, args.root, setting, steps, args.seeds, cells=args.cells, rollouts=args.rollouts)
        c["name_key"] = c["name"] = f"{setting} at {steps} steps"
        c["setting"] = setting
        candidates.append(c)
    problems = [p for c in candidates for p in c["problems"]]
    if problems and not args.allow_missing:
        fail_missing(problems, "length")
    short, long_ = candidates
    if not short["complete"] or short["diverged"]:
        raise SystemExit(f"the chosen setting {setting} at {args.steps} steps is not whole or diverged; the sweep stage cannot have chosen it")
    decision = abs_.decide([long_, short], short["name"], "length")
    steps = args.long_steps if decision["chosen"] == long_["name"] else args.steps
    changes = [v for v in long_["per_seed_last_quarter_change"].values() if v is not None]
    still = dict(changes=changes, all_falling=bool(changes) and all(v < -0.10 for v in changes)) if changes else None
    record["length"] = dict(stage="length", rule=abs_.RULE, setting=setting, steps=[args.steps, args.long_steps], seeds=list(args.seeds),
                            cells=list(args.cells), rollouts_per_cell=args.rollouts, complete=not problems, missing=problems,
                            candidates=candidates, decision=decision, chosen_steps=steps, still_falling=still)
    spec = MODELS[args.model]
    final = dict(parse_setting(args.model, setting), steps=int(steps), runs={str(seed): run_name(setting, steps, seed) for seed in args.seeds})
    final["changed"] = bool(setting != spec["current"] or final["steps"] != spec["steps"])
    record["chosen"] = final
    return record


def act_reference(act_root: Path, cells, seeds) -> dict | None:
    """Experiment 61's chosen ACT at its chosen length, pooled per cell, if that experiment has got that far."""
    try:
        record = _load(act_root / "selection.json")
        name, steps = record["chosen"]["name"], int(record["chosen"]["steps"])
        block = record["length"]
        row = next(c for c in block["candidates"] if c["steps"] == steps)
        if not row["complete"]:
            return None
        return dict(name=f"ACT {name} at {steps} steps (experiment 61)", per_seed_successes=row["per_seed_successes"],
                    pooled_successes=row["pooled_successes"], pooled_pickups=row["pooled_pickups"], pooled_rollouts=row["pooled_rollouts"],
                    per_cell={c: dict(successes=row["per_cell"][c]["successes"], pickups=row["per_cell"][c]["pickups"],
                                      rollouts=row["per_cell"][c]["rollouts"]) for c in cells}, mean_heldout=row["mean_heldout"])
    except (OSError, KeyError, StopIteration, TypeError, ValueError):
        return None


def stage_report(args) -> None:
    spec = MODELS[args.model]
    record = _load(args.root / "selection.json")
    if "chosen" not in record:
        raise SystemExit("the length has not been selected: no report")
    name, steps = record["chosen"]["name"], int(record["chosen"]["steps"])
    ours = summarize(args.model, args.root, name, steps, args.seeds, cells=args.cells, rollouts=args.rollouts)
    if not ours["complete"]:
        fail_missing(ours["problems"], "report")
    act = act_reference(args.act_root, args.cells, args.seeds)
    comparison = None
    if act is not None:
        seeds = [str(s) for s in args.seeds]
        comparison = abs_.compare([ours["per_seed_successes"][s] for s in seeds], [act["per_seed_successes"][s] for s in seeds],
                                  ours["pooled_rollouts"], act["pooled_rollouts"])
        comparison.update(a=f"{spec['title']} {name}", b=act["name"])
        # "wins" is our side beating ACT; ACT beating us is the mirror image of the same test
        comparison["act_wins"] = bool(comparison["se"] is not None and -comparison["difference"] > comparison["threshold"])
    report = dict(experiment=str(args.experiment), model=args.model, chosen=dict(name=name, steps=steps), ours=ours, act=act, comparison=comparison,
                  written_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    head = "| Policy | " + " | ".join(args.cells) + " | Pooled successes | Pickups | Held-out start 90, mean |"
    lines = [f"# Experiment {args.experiment}: the {spec['title']} baseline against the ACT baseline", "",
             f"Written by tools/vla_baseline_select.py at {report['written_at']}. Successes of 100 unseen placements per cell, summed over seeds "
             f"{', '.join(str(s) for s in args.seeds)}; replanning every {abs_.EXECUTE} actions.", "", head, "|---|" + "---|" * (len(args.cells) + 3)]

    def line(label, row):
        return (f"| {label} | " + " | ".join(f"{row['per_cell'][c]['successes']} / {row['per_cell'][c]['rollouts']}" for c in args.cells)
                + f" | {row['pooled_successes']} / {row['pooled_rollouts']} | {row['pooled_pickups']} | {abs_._fmt(row['mean_heldout'])} |")
    lines.append(line(f"{spec['title']} {name} at {steps} steps (ours)", ours))
    if act is not None:
        lines += [line(act["name"] + " (baseline)", act), "",
                  f"Difference in pooled successes ({spec['title']} minus ACT): {comparison['difference']:.0f}; 2 SE = {abs_._fmt(comparison['threshold'], '{:.1f}')} "
                  f"({comparison['se_source'] or '-'}). "
                  + ("The ACT is ahead by more than two standard errors." if comparison["act_wins"] else
                     f"{spec['title']} is ahead by more than two standard errors." if comparison["wins"] else
                     "Neither is ahead by more than two standard errors.")]
    else:
        lines += ["", f"Experiment 61's chosen ACT is not available yet ({args.act_root / 'selection.json'}), so there is no baseline row."]
    _write(args.root / "report.json", json.dumps(abs_.json_safe(report), indent=2, allow_nan=False) + "\n")
    _write(args.root / "report.md", "\n".join(lines) + "\n")
    print("\n".join(lines))


def print_choice(root: Path, which: str) -> int:
    path = root / "selection.json"
    try:
        record = _load(path)
        if which == "sweep":
            print(record["sweep"]["chosen"]["name"])
        else:
            print(record["chosen"]["name"], int(record["chosen"]["steps"]))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"vla_baseline_select --print {which}: {path} does not hold that choice yet ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True, choices=tuple(MODELS))
    p.add_argument("--root", type=Path, default=None)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=("sweep", "length", "report"))
    group.add_argument("--print", dest="show", choices=("sweep", "final"), help="print a choice already made, for the queue script")
    group.add_argument("--flags", metavar="SETTING", help="print the trainer's flags for a setting")
    group.add_argument("--list", action="store_true", help="print the setting names of the grid")
    p.add_argument("--experiment", default="", help="the experiment's number in the journal, for the headings")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--settings", nargs="+", default=None, help="default: the model's whole grid")
    p.add_argument("--current", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--long-steps", type=int, default=None)
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    p.add_argument("--rollouts", type=int, default=100, help="rollouts every evaluation cell must have")
    p.add_argument("--act-root", type=Path, default=ACT_ROOT, help="experiment 61's results folder, for the baseline row of the report")
    args = p.parse_args(argv)
    spec = MODELS[args.model]
    if args.list:
        print(" ".join(settings(args.model)))
        return 0
    if args.flags:
        print(trainer_flags(args.model, args.flags))
        return 0
    args.root = (args.root or EXPERIMENTS / spec["folder"]).resolve()
    if args.show:
        return print_choice(args.root, args.show)
    args.settings = args.settings or list(settings(args.model))
    args.current = args.current or spec["current"]
    args.steps = args.steps or spec["steps"]
    args.long_steps = args.long_steps or spec["long_steps"]
    for s in args.settings + [args.current]:
        parse_setting(args.model, s)
    if args.stage == "report":
        stage_report(args)
        return 0
    write_selection(args, stage_sweep(args) if args.stage == "sweep" else stage_length(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
