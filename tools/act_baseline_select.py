"""Choose the ACT baseline's settings and training length from experiment 63's runs (2026-11-28).

Experiment 63 (notes/act-baseline-redo-20261128.md) trains every combination of learning rate {3e-5, 1e-4, 3e-4},
backbone learning rate {1e-5, 3e-5, 1e-4} and KL weight {1, 10} for 40,000 steps on seeds 202, 101 and 303, and
scores every policy on four cells of 100 unseen placements. This tool reads those runs and applies the rules that
were written before any of them started. It trains and evaluates nothing.

Layout under ``--root`` (written by simulation_code/queue_act_baseline_redo_20261128.sh):

  runs/<setting>_steps<N>[_<arm>]_s<seed>/result.json, heldout_curve.jsonl     tools/vla_finetune.py
  evals/<run name>__<cell>/result.json                                          tools/eval_policy.py
  selection.json, selection.md                                                  this tool

A setting is named ``lr<learning rate>_bb<backbone rate>_kl<KL weight>``, for example ``lr1e-4_bb1e-5_kl10``.

The rules
---------
Diverged: a setting is out if, on ANY seed, a held-out start-90 loss in ``heldout_curve.jsonl`` or the final one in
``result.json`` is not finite, or the final one is more than 10 times the smallest value on that run's curve.

Ranking: the settings that did not diverge are ranked by pooled successes, the sum over the cells and the seeds
(4 x 100 x 3 = 1,200 rollouts). Ties go to more pooled pickups, then to the lower mean final held-out loss, then to
the name. The held-out loss decides nothing else.

Replacement: write a_s for the top setting's successes on seed s summed over its cells (of 400), and b_s for the
current settings' (lr 1e-4, backbone 1e-5, KL 10). With n seeds each,

    D     = sum_s a_s - sum_s b_s                      the difference in pooled successes
    v_A   = sum_s (a_s - mean(a))^2 / (n - 1)          sample variance of the per-seed totals; v_B likewise
    SE_seed = sqrt(n * v_A + n * v_B)                  a sum of n independent seed totals has variance n * v
    SE_bin  = sqrt(N_A p_A (1 - p_A) + N_B p_B (1 - p_B))   binomial, in counts: N = rollouts pooled, p = successes / N
    SE(D)   = max(SE_seed, SE_bin)

With three seeds SE_seed is a noisy estimate and can be near zero by luck, which would let a tiny lead replace the
settings; the binomial value is the floor (lead's decision, 2026-11-28, before any run). Both values and the one used
are printed and recorded. The top setting replaces the current one only if D > 2 * SE(D). Otherwise the current settings stay. The seeds are
treated as unpaired: seed 202 under one learning rate and seed 202 under another share an initialization and a data
order but are different trainings. The spread over seeds is the only noise in this formula. Every policy runs the
same placements and the same physics draws, so placement luck is common to both sides and is not in it. With fewer
than two seeds on either side the seed-spread standard error does not exist and nothing is replaced. If the current settings
themselves diverged they cannot stay, and the top setting that did not diverge replaces them; the output says so.

``--stage sweep`` picks the setting among the 40,000-step runs. ``--stage length`` then compares the chosen setting
at ``--steps`` (40,000) with the same setting at ``--long-steps`` (80,000) by the same rule: the long run replaces
the short one only if it wins by more than 2 standard errors and did not diverge.

Missing work: if a run, a curve or an evaluation the stage needs is missing, has the wrong number of rollouts or was
made with other settings than its name says, the tool prints every such item and exits 2 without writing anything.
``--allow-missing`` ranks the settings that are whole and records ``"complete": false``; tools/act_baseline_gate.py
refuses an incomplete selection unless it is given the same flag.

  tools/act_baseline_select.py --root <results folder> --stage sweep
  tools/act_baseline_select.py --root <results folder> --stage length
  tools/act_baseline_select.py --root <results folder> --print sweep     prints "<setting>"
  tools/act_baseline_select.py --root <results folder> --print final     prints "<setting> <steps>"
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
DEFAULT_ROOT = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128"
LEARNING_RATES = ("3e-5", "1e-4", "3e-4")
BACKBONE_RATES = ("1e-5", "3e-5", "1e-4")
KL_WEIGHTS = ("1", "10")
SETTINGS = tuple(f"lr{lr}_bb{bb}_kl{kl}" for lr in LEARNING_RATES for bb in BACKBONE_RATES for kl in KL_WEIGHTS)
CURRENT = "lr1e-4_bb1e-5_kl10"
SEEDS = (202, 101, 303)
STEPS, LONG_STEPS = 40000, 80000
CELLS = ("servo", "servo_real_like_v1", "servo_real_like_offset_v1", "servo_bench_physics_v2")
ROLLOUTS_PER_CELL = 100
EXECUTE = 30
DIVERGED_FACTOR = 10.0
ARMS = ("base", "prev")   # off and offprev withdrawn 2026-11-29 (readings-only offsets)
RULE = ("rank the settings that did not diverge by pooled successes; the top one replaces the current one only if "
        "D > 2 * SE(D), D = difference in pooled successes, SE(D) = the larger of the seed-spread value "
        "sqrt(n * v_A + n * v_B) (v = sample variance, n - 1 in the denominator, of a setting's per-seed totals, n = number "
        "of seeds) and the binomial value sqrt(N_A p_A (1 - p_A) + N_B p_B (1 - p_B)) (N = rollouts pooled, p = successes / N)")


def parse_setting(name: str) -> dict:
    """``lr1e-4_bb1e-5_kl10`` -> the three values as floats, or ValueError."""
    parts = name.split("_")
    if len(parts) != 3 or not (parts[0].startswith("lr") and parts[1].startswith("bb") and parts[2].startswith("kl")):
        raise ValueError(f"{name!r} is not a setting name like {CURRENT}")
    return dict(name=name, lr=float(parts[0][2:]), backbone_lr=float(parts[1][2:]), kl_weight=float(parts[2][2:]))


def run_name(setting: str, steps: int, seed: int, arm: str | None = None) -> str:
    return f"{setting}_steps{int(steps)}" + (f"_{arm}" if arm and arm != "base" else "") + f"_s{int(seed)}"


def _load(path: Path):
    return json.loads(path.read_text())


def read_curve(path: Path) -> list[tuple[int, float]]:
    """(step, held-out start-90 loss) in step order; a step logged twice (a resumed run) keeps its last value."""
    by_step: dict[int, float] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            by_step[int(row["step"])] = float(row["heldout_start_90"])
    return sorted(by_step.items())


def read_run(root: Path, name: str, *, setting: str, steps: int, seed: int, cells=CELLS, rollouts: int = ROLLOUTS_PER_CELL,
             prev_commands: int = 0, capture: str | None = None) -> dict:
    """One trained policy and its evaluation cells. ``problems`` lists everything that is missing or wrong."""
    problems: list[str] = []
    row = dict(run=name, seed=int(seed), problems=problems, heldout_final=None, heldout_min=None, heldout_min_step=None,
               diverged=None, diverged_reason=None, cells={}, successes=None, pickups=None, rollouts=None)
    result_path, curve_path = root / "runs" / name / "result.json", root / "runs" / name / "heldout_curve.jsonl"
    if not result_path.exists():
        problems.append(f"training run missing: {result_path}")
    else:
        result = _load(result_path)
        config, want = result["identity"]["config"], parse_setting(setting)
        got = dict(lr=config["learning_rate"], backbone_lr=config["backbone_learning_rate"], kl_weight=config["kl_weight"],
                   steps=config["max_steps"], seed=config["seed"], prev_commands=int((config.get("extra") or {}).get("prev_commands", 0)))
        expected = dict(lr=want["lr"], backbone_lr=want["backbone_lr"], kl_weight=want["kl_weight"], steps=int(steps), seed=int(seed),
                        prev_commands=int(prev_commands))
        if any(not math.isclose(float(got[k]), float(expected[k]), rel_tol=1e-9) for k in expected):
            problems.append(f"{result_path} was trained with {got}, its name says {expected}")
        manifests = [str(m) for m in result["identity"].get("train_manifests", [])]
        if capture is not None and not all(f"/{capture}/" in m for m in manifests):
            problems.append(f"{result_path} was trained on {manifests}, expected the capture {capture}")
        final = float(result["final"]["heldout_start_90"])
        row["heldout_final"] = final
        row["trainer_rollouts"] = {k: dict(successes=v.get("successes"), pickups=v.get("pickups"), rollouts=v.get("rollouts"))
                                   for k, v in (result.get("rollouts") or {}).items() if isinstance(v, dict)}
        if not curve_path.exists():
            problems.append(f"held-out curve missing: {curve_path}")
        else:
            curve = read_curve(curve_path)
            values = [v for _, v in curve] + [final]
            finite = [(s, v) for s, v in curve + [(int(steps), final)] if math.isfinite(v)]
            if finite:
                row["heldout_min_step"], row["heldout_min"] = min(finite, key=lambda sv: sv[1])
            if not all(math.isfinite(v) for v in values):
                row["diverged"], row["diverged_reason"] = True, "a held-out loss is not finite"
            elif final > DIVERGED_FACTOR * row["heldout_min"]:
                row["diverged"] = True
                row["diverged_reason"] = (f"final held-out loss {final:.3g} is {final / row['heldout_min']:.1f}x its minimum "
                                          f"{row['heldout_min']:.3g} (step {row['heldout_min_step']})")
            else:
                row["diverged"] = False
    for cell in cells:
        path = root / "evals" / f"{name}__{cell}" / "result.json"
        if not path.exists():
            problems.append(f"evaluation missing: {path}")
            continue
        r = _load(path)
        identity = r.get("identity") or {}
        if int(r["rollouts"]) != int(rollouts):
            problems.append(f"{path} has {r['rollouts']} rollouts, expected {rollouts}")
        if not str(identity.get("checkpoint", "")).endswith(f"runs/{name}/model/act.pt"):
            problems.append(f"{path} evaluated {identity.get('checkpoint')}, not this run's checkpoint")
        if int(identity.get("execute", -1)) != EXECUTE:
            problems.append(f"{path} was run at execute {identity.get('execute')}, expected {EXECUTE}")
        row["cells"][cell] = dict(successes=int(r["successes"]), pickups=int(r["pickups"]), rollouts=int(r["rollouts"]),
                                  safety_frames=r.get("safety_frames"), lateral_median_mm=(r.get("closure") or {}).get("lateral_median_mm"))
    if len(row["cells"]) == len(cells):
        for key in ("successes", "pickups", "rollouts"):
            row[key] = sum(c[key] for c in row["cells"].values())
    return row


def summarize(root: Path, setting: str, steps: int, seeds, *, cells=CELLS, rollouts: int = ROLLOUTS_PER_CELL, arm: str | None = None,
              prev_commands: int = 0, capture: str | None = None) -> dict:
    """A setting at one length over its seeds: per-seed rows, pooled counts, divergence, and what is missing."""
    runs = [read_run(root, run_name(setting, steps, seed, arm), setting=setting, steps=steps, seed=seed, cells=cells, rollouts=rollouts,
                     prev_commands=prev_commands, capture=capture) for seed in seeds]
    problems = [p for r in runs for p in r["problems"]]
    whole = not problems
    out = dict(parse_setting(setting), steps=int(steps), arm=arm or "base", complete=whole, problems=problems, runs=runs,
               diverged=any(r["diverged"] for r in runs), diverged_seeds=[r["seed"] for r in runs if r["diverged"]],
               per_seed_successes={str(r["seed"]): r["successes"] for r in runs}, per_seed_pickups={str(r["seed"]): r["pickups"] for r in runs},
               per_seed_heldout={str(r["seed"]): r["heldout_final"] for r in runs})
    finals = [r["heldout_final"] for r in runs if r["heldout_final"] is not None]
    out["mean_heldout"] = sum(finals) / len(finals) if finals else None
    if whole:
        out["pooled_successes"] = sum(r["successes"] for r in runs)
        out["pooled_pickups"] = sum(r["pickups"] for r in runs)
        out["pooled_rollouts"] = sum(r["rollouts"] for r in runs)
        out["per_cell"] = {c: dict(successes=sum(r["cells"][c]["successes"] for r in runs), pickups=sum(r["cells"][c]["pickups"] for r in runs),
                                   rollouts=sum(r["cells"][c]["rollouts"] for r in runs),
                                   per_seed_successes={str(r["seed"]): r["cells"][c]["successes"] for r in runs},
                                   per_seed_pickups={str(r["seed"]): r["cells"][c]["pickups"] for r in runs}) for c in cells}
    else:
        out.update(pooled_successes=None, pooled_pickups=None, pooled_rollouts=None, per_cell=None)
    return out


def sample_variance(values) -> float | None:
    values = [float(v) for v in values]
    if len(values) < 2:
        return None
    mean = sum(values) / len(values)
    return sum((v - mean) ** 2 for v in values) / (len(values) - 1)


def compare(a_totals, b_totals, a_rollouts: int | None = None, b_rollouts: int | None = None) -> dict:
    """D = sum(a) - sum(b); SE(D) = max(seed-spread SE, binomial SE); wins = D > 2 * SE(D). See the module docstring.
    Without the rollout counts there is no binomial value and the seed-spread one is used alone."""
    a, b = [float(v) for v in a_totals], [float(v) for v in b_totals]
    difference = sum(a) - sum(b)
    va, vb = sample_variance(a), sample_variance(b)
    out = dict(difference=difference, a_per_seed=a, b_per_seed=b, a_variance=va, b_variance=vb, se=None, threshold=None, wins=False,
               se_seed_spread=None, se_binomial=None, se_source=None,
               formula="SE(D) = max(sqrt(n_a * v_a + n_b * v_b), sqrt(N_a p_a (1 - p_a) + N_b p_b (1 - p_b))); wins if D > 2 * SE(D)")
    if a_rollouts and b_rollouts:
        pa, pb = sum(a) / a_rollouts, sum(b) / b_rollouts
        out["se_binomial"] = math.sqrt(a_rollouts * pa * (1 - pa) + b_rollouts * pb * (1 - pb))
    if va is not None and vb is not None:
        out["se_seed_spread"] = math.sqrt(len(a) * va + len(b) * vb)
        floor = out["se_binomial"]
        out["se_source"] = "binomial" if floor is not None and floor > out["se_seed_spread"] else "seed_spread"
        out["se"] = floor if out["se_source"] == "binomial" else out["se_seed_spread"]
        out["threshold"] = 2.0 * out["se"]
        out["wins"] = bool(difference > out["threshold"])
    return out


def rank_key(s: dict):
    heldout = s["mean_heldout"] if s["mean_heldout"] is not None and math.isfinite(s["mean_heldout"]) else math.inf
    return (-s["pooled_successes"], -s["pooled_pickups"], heldout, s["name"])


def decide(candidates: list[dict], current_name: str, what: str) -> dict:
    """The pre-registered rule over whole candidates. Returns the ranking, the comparison and the chosen name."""
    whole = [c for c in candidates if c["complete"]]
    eligible = sorted((c for c in whole if not c["diverged"]), key=rank_key)
    current = next((c for c in candidates if c["name"] == current_name), None)
    out = dict(ranking=[c["name"] for c in eligible], diverged=[c["name"] for c in whole if c["diverged"]],
               incomplete=[c["name"] for c in candidates if not c["complete"]], winner=eligible[0]["name"] if eligible else None,
               current=current_name, comparison=None)
    if not eligible:
        raise SystemExit(f"no {what} is both whole and not diverged; nothing can be chosen")
    winner = eligible[0]
    if current is None or not current["complete"]:
        out.update(chosen=current_name, replaced=False,
                   reason=f"the current {what} ({current_name}) has not been measured in full, so it cannot be compared and stays")
        return out
    if winner["name"] == current_name:
        out.update(chosen=current_name, replaced=False, reason=f"the current {what} ({current_name}) ranks first")
        return out
    seeds = list(winner["per_seed_successes"])          # the order the seeds were given in
    cmp = compare([winner["per_seed_successes"][s] for s in seeds], [current["per_seed_successes"][s] for s in seeds],
                  winner["pooled_rollouts"], current["pooled_rollouts"])
    cmp.update(a=winner["name"], b=current_name)
    out["comparison"] = cmp
    if current["diverged"]:
        out.update(chosen=winner["name"], replaced=True,
                   reason=f"the current {what} ({current_name}) diverged on seeds {current['diverged_seeds']} and cannot stay; "
                          f"{winner['name']} is the top one that did not diverge")
    elif cmp["se"] is None:
        out.update(chosen=current_name, replaced=False, reason="fewer than two seeds, so there is no seed-spread standard error and nothing is replaced")
    elif cmp["wins"]:
        out.update(chosen=winner["name"], replaced=True,
                   reason=f"{winner['name']} beats {current_name} by {cmp['difference']:.0f} pooled successes, more than 2 SE = {cmp['threshold']:.1f}")
    else:
        out.update(chosen=current_name, replaced=False,
                   reason=f"{winner['name']} leads {current_name} by {cmp['difference']:.0f} pooled successes, not more than 2 SE = {cmp['threshold']:.1f}")
    return out


def _fmt(v, spec="{:.2e}"):
    return "-" if v is None else (v if isinstance(v, str) else spec.format(v))    # a string is a stored "nan" / "inf"


def table(rows: list[dict], seeds, title: str) -> list[str]:
    seeds = [str(s) for s in seeds]
    lines = [f"### {title}", "",
             "| Rank | Setting | Steps | Successes (pooled) | " + " | ".join(f"s{s}" for s in seeds) + " | Pickups (pooled) | Held-out start 90, mean | "
             + " | ".join(f"s{s}" for s in seeds) + " | Diverged |",
             "|---|---|---|---|" + "---|" * len(seeds) + "---|---|" + "---|" * len(seeds) + "---|"]
    for rank, r in rows:
        pooled = "-" if r["pooled_successes"] is None else f"{r['pooled_successes']} / {r['pooled_rollouts']}"
        lines.append(f"| {rank} | {r['name']} | {r['steps']} | {pooled} | " + " | ".join(_fmt(r["per_seed_successes"].get(s), "{}") for s in seeds)
                     + f" | {_fmt(r['pooled_pickups'], '{}')} | {_fmt(r['mean_heldout'])} | " + " | ".join(_fmt(r["per_seed_heldout"].get(s)) for s in seeds)
                     + f" | {'yes, seeds ' + str(r['diverged_seeds']) if r['diverged'] else ('no' if r['complete'] else 'incomplete')} |")
    return lines + [""]


def comparison_lines(d: dict) -> list[str]:
    lines = [f"Chosen: **{d['chosen']}**. {d['reason']}."]
    c = d.get("comparison")
    if c:
        lines.append(f"{c['a']} per seed {c['a_per_seed']}, {c['b']} per seed {c['b_per_seed']}; D = {c['difference']:.0f}, "
                     f"seed-spread SE = {_fmt(c['se_seed_spread'], '{:.2f}')}, binomial SE = {_fmt(c['se_binomial'], '{:.2f}')}, "
                     f"used (the larger): {c['se_source'] or '-'}, SE(D) = {_fmt(c['se'], '{:.2f}')}, 2 SE = {_fmt(c['threshold'], '{:.2f}')}.")
    if d["diverged"]:
        lines.append(f"Diverged and out: {', '.join(d['diverged'])}.")
    if d["incomplete"]:
        lines.append(f"INCOMPLETE, not ranked: {', '.join(d['incomplete'])}.")
    return lines + [""]


def json_safe(value):
    """NaN and infinity are not JSON: a diverged run's loss is written as the string "nan" or "inf"."""
    if isinstance(value, float) and not math.isfinite(value):
        return "nan" if math.isnan(value) else ("inf" if value > 0 else "-inf")
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def write_outputs(root: Path, record: dict) -> None:
    record["written_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    lines = ["# Experiment 63: selection of the ACT baseline's settings and length", "",
             f"Written by tools/act_baseline_select.py at {record['written_at']}. Rule: {RULE}. A setting is diverged if any seed has a "
             f"held-out loss that is not finite or a final held-out loss more than {DIVERGED_FACTOR:g} times its minimum.", ""]
    for stage in ("sweep", "length"):
        block = record.get(stage)
        if not block:
            continue
        order = {name: i + 1 for i, name in enumerate(block["decision"]["ranking"])}
        rows = sorted(block["candidates"], key=lambda r: (order.get(r["name_key"], 10 ** 6), r["name_key"]))
        lines += table([(order.get(r["name_key"], "-"), r) for r in rows], block["seeds"],
                       "Sweep: 40,000-step runs" if stage == "sweep" else "Length: the chosen setting at two lengths")
        lines += comparison_lines(block["decision"])
        if not block["complete"]:
            lines += ["**This stage is incomplete (--allow-missing): " + f"{len(block['missing'])} items are missing.**", ""]
    final = record.get("chosen")
    if final:
        lines += [f"Final choice: {final['name']} at {final['steps']} steps "
                  f"({'changed from' if final['changed'] else 'the same as'} the previous lr 1e-4, backbone 1e-5, KL 10, 40,000 steps).", ""]
    for path, text in ((root / "selection.json", json.dumps(json_safe(record), indent=2, allow_nan=False) + "\n"),
                       (root / "selection.md", "\n".join(lines))):
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(text)
        os.replace(tmp, path)
    print("\n".join(lines))


def fail_missing(problems: list[str], stage: str) -> None:
    print(f"act_baseline_select --stage {stage}: {len(problems)} missing or wrong items; nothing was written. "
          f"Finish them, or pass --allow-missing to rank only what is whole.", file=sys.stderr)
    for p in problems:
        print(f"  MISSING {p}", file=sys.stderr)
    raise SystemExit(2)


def stage_sweep(args) -> dict:
    candidates = [summarize(args.root, s, args.steps, args.seeds, cells=args.cells, rollouts=args.rollouts, capture=args.capture) for s in args.settings]
    for c in candidates:
        c["name_key"] = c["name"]
    problems = [p for c in candidates for p in c["problems"]]
    if problems and not args.allow_missing:
        fail_missing(problems, "sweep")
    decision = decide(candidates, args.current, "settings")
    chosen = parse_setting(decision["chosen"])
    block = dict(stage="sweep", rule=RULE, steps=args.steps, seeds=list(args.seeds), cells=list(args.cells), rollouts_per_cell=args.rollouts,
                 complete=not problems, missing=problems, candidates=candidates, decision=decision, chosen=chosen)
    return dict(experiment="61", sweep=block)      # a new sweep choice drops any earlier length block: it was made for the old choice


def stage_length(args) -> dict:
    path = args.root / "selection.json"
    if not path.exists():
        raise SystemExit(f"{path} does not exist: run --stage sweep first")
    record = _load(path)
    setting = record["sweep"]["chosen"]["name"]
    candidates = []
    for steps in (args.steps, args.long_steps):
        c = summarize(args.root, setting, steps, args.seeds, cells=args.cells, rollouts=args.rollouts, capture=args.capture)
        c["name_key"] = c["name"] = f"{setting} at {steps} steps"
        c["setting"] = setting
        candidates.append(c)
    problems = [p for c in candidates for p in c["problems"]]
    if problems and not args.allow_missing:
        fail_missing(problems, "length")
    short, long_ = candidates
    if not short["complete"] or short["diverged"]:
        raise SystemExit(f"the chosen setting {setting} at {args.steps} steps is not whole or diverged; the sweep stage cannot have chosen it")
    decision = decide([long_, short], short["name"], "length")
    steps = args.long_steps if decision["chosen"] == long_["name"] else args.steps
    record["length"] = dict(stage="length", rule=RULE, setting=setting, steps=[args.steps, args.long_steps], seeds=list(args.seeds),
                            cells=list(args.cells), rollouts_per_cell=args.rollouts, complete=not problems, missing=problems,
                            candidates=candidates, decision=decision, chosen_steps=steps)
    previous = parse_setting(CURRENT)
    final = dict(parse_setting(setting), steps=int(steps), runs={str(seed): run_name(setting, steps, seed) for seed in args.seeds})
    final["changed"] = bool(any(final[k] != previous[k] for k in ("lr", "backbone_lr", "kl_weight")) or final["steps"] != STEPS)
    record["chosen"] = final
    return record


def print_choice(root: Path, which: str) -> int:
    path = root / "selection.json"
    try:
        record = _load(path)
        if which == "sweep":
            print(record["sweep"]["chosen"]["name"])
        else:
            print(record["chosen"]["name"], int(record["chosen"]["steps"]))
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f"act_baseline_select --print {which}: {path} does not hold that choice yet ({type(exc).__name__}: {exc})", file=sys.stderr)
        return 1
    return 0


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--stage", choices=("sweep", "length"))
    group.add_argument("--print", dest="show", choices=("sweep", "final"), help="print a choice already made, for the queue script")
    p.add_argument("--allow-missing", action="store_true")
    p.add_argument("--settings", nargs="+", default=list(SETTINGS), help="default: all 18 combinations")
    p.add_argument("--current", default=CURRENT)
    p.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--long-steps", type=int, default=LONG_STEPS)
    p.add_argument("--cells", nargs="+", default=list(CELLS))
    p.add_argument("--rollouts", type=int, default=ROLLOUTS_PER_CELL, help="rollouts every evaluation cell must have")
    p.add_argument("--capture", default="capture_v2", help="folder name every base run's training manifest must lie under")
    args = p.parse_args(argv)
    args.root = args.root.resolve()
    if args.show:
        return print_choice(args.root, args.show)
    for s in args.settings + [args.current]:
        parse_setting(s)
    record = stage_sweep(args) if args.stage == "sweep" else stage_length(args)
    write_outputs(args.root, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
