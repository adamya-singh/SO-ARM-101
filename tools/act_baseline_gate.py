"""Write experiment 66's gate: the ACT settings and length every later experiment uses (2026-11-28).

Runs after the report, on the CPU. Reads ``selection.json`` (tools/act_baseline_select.py, both stages) and
``matrix.json`` (tools/act_baseline_report.py) under ``--root`` and writes ``<root>/gate.json``:

  {"settings": {"lr": .., "backbone_lr": .., "kl_weight": ..}, "steps": .., "changed": true | false,
   "previous": {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10, "steps": 40000},
   "evidence": {...}, "redo_recommended": [{"experiment": "53", "why": ".."}], "replaced": [...], "notes": [...],
   "decided_at": "<ISO time>"}

``changed`` is true when the settings or the steps differ from ``previous``. The gate decides nothing itself: the
choice was made by the selection's pre-registered rule, and ``evidence`` copies the numbers it rests on. It queues
nothing either. ``redo_recommended`` is a recommendation for the user: when the choice changed it names experiment 53
(it trained ACT on the previous settings); when it did not, the list is empty. Experiments 67 and 68 read this file
when their jobs start (tools/act_baseline_settings.py), so they never need redoing for this. Experiment 56's ACT rows
are experiment 51's runs; ``replaced`` says which of this experiment's base runs take their place, changed or not.

It refuses (exit 2, nothing written) if the selection has no final choice, if a stage of it or the report is
incomplete, or if ``matrix.json`` is missing or was made for another choice. ``--allow-missing`` accepts an
incomplete selection or report and records that in ``evidence``.

  tools/act_baseline_gate.py --root <results folder>
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import act_baseline_select as S  # noqa: E402

PREVIOUS = {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10, "steps": 40000}


def _row(c: dict) -> dict:
    return dict(name=c["name"], steps=c["steps"], pooled_successes=c["pooled_successes"], pooled_rollouts=c["pooled_rollouts"],
                pooled_pickups=c["pooled_pickups"], per_seed_successes=c["per_seed_successes"], per_seed_heldout_start_90=c["per_seed_heldout"],
                mean_heldout_start_90=c["mean_heldout"], diverged=c["diverged"], diverged_seeds=c["diverged_seeds"], complete=c["complete"])


def _stage(block: dict) -> dict:
    d = block["decision"]
    order = {name: i for i, name in enumerate(d["ranking"])}
    rows = sorted(block["candidates"], key=lambda c: (order.get(c["name"], 10 ** 6), c["name"]))
    return dict(chosen=d["chosen"], replaced=d["replaced"], reason=d["reason"], winner=d["winner"], current=d["current"],
                comparison=d["comparison"], diverged=d["diverged"], incomplete=d["incomplete"], complete=block["complete"],
                seeds=block["seeds"], cells=block["cells"], rollouts_per_cell=block["rollouts_per_cell"], rule=block["rule"],
                candidates=[_row(c) for c in rows])


def build(root: Path, allow_missing: bool) -> dict:
    def refuse(message: str):
        print(f"act_baseline_gate: {message}; gate.json was not written", file=sys.stderr)
        raise SystemExit(2)

    selection_path, matrix_path = root / "selection.json", root / "matrix.json"
    for path in (selection_path, matrix_path):
        if not path.exists():
            refuse(f"{path} does not exist")
    selection, matrix = json.loads(selection_path.read_text()), json.loads(matrix_path.read_text())
    for key in ("sweep", "length", "chosen"):
        if key not in selection:
            refuse(f"{selection_path} has no '{key}' block (run act_baseline_select.py --stage sweep, then --stage length)")
    chosen = selection["chosen"]
    if matrix.get("setting") != chosen["name"] or int(matrix.get("steps", -1)) != int(chosen["steps"]):
        refuse(f"{matrix_path} was made for {matrix.get('setting')} at {matrix.get('steps')} steps, the selection chose "
               f"{chosen['name']} at {chosen['steps']}")
    incomplete = [name for name, block in (("sweep", selection["sweep"]), ("length", selection["length"]), ("report", matrix)) if not block["complete"]]
    if incomplete and not allow_missing:
        refuse(f"incomplete stages: {', '.join(incomplete)} (their 'missing' lists name the runs); pass --allow-missing to write the gate anyway")
    settings = {"lr": float(chosen["lr"]), "backbone_lr": float(chosen["backbone_lr"]), "kl_weight": float(chosen["kl_weight"])}
    steps = int(chosen["steps"])
    changed = bool(any(settings[k] != float(PREVIOUS[k]) for k in settings) or steps != PREVIOUS["steps"])
    base = matrix["arms"]["base"]
    base_runs = [f"runs/{r['run']}" for r in base["runs"]]
    evidence = dict(sweep=_stage(selection["sweep"]), length=_stage(selection["length"]), chosen_name=chosen["name"],
                    base=dict(runs=base_runs, pooled_successes=base["pooled_successes"], pooled_rollouts=base["pooled_rollouts"],
                              pooled_pickups=base["pooled_pickups"], per_seed_successes=base["per_seed_successes"], per_cell=base["per_cell"]),
                    incomplete_stages=incomplete, files=dict(selection=str(selection_path), matrix=str(matrix_path)))
    described = f"lr {settings['lr']:g}, backbone {settings['backbone_lr']:g}, KL weight {settings['kl_weight']:g}, {steps} steps"
    redo, notes = [], []
    if changed:
        redo.append(dict(experiment="53", why=f"it trained ACT on the previous settings (lr 1e-4, backbone 1e-5, KL weight 10, 40000 steps); "
                                              f"experiment 66 chose {described}. Whether to redo it is the user's decision."))
        notes.append("The settings or the length changed. Experiments 67 and 68 read this file when their jobs start, so they need no redo.")
    else:
        notes.append("Nothing changed, so no finished experiment is recommended for a redo: redo_recommended is empty.")
    replaced = [dict(experiment="56", what="its ACT rows", why="they are experiment 51's runs (two seeds, 30 rollouts per cell); experiment 66's "
                     "base runs are the same recipe on three seeds and 100 placements per cell and take their place. No new training is needed.",
                     runs=base_runs)]
    notes.append("The gate recommends and records; it queued nothing.")
    return {"settings": settings, "steps": steps, "changed": changed, "previous": dict(PREVIOUS), "evidence": evidence,
            "redo_recommended": redo, "replaced": replaced, "notes": notes,
            "decided_at": datetime.datetime.now().astimezone().isoformat(timespec="seconds")}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", type=Path, default=S.DEFAULT_ROOT)
    p.add_argument("--allow-missing", action="store_true")
    args = p.parse_args(argv)
    root = args.root.resolve()
    gate = build(root, args.allow_missing)
    path = root / "gate.json"
    tmp = path.with_name("gate.json.tmp")
    tmp.write_text(json.dumps(S.json_safe(gate), indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)
    s = gate["settings"]
    print(f"GATE {path}: lr {s['lr']:g}, backbone {s['backbone_lr']:g}, KL weight {s['kl_weight']:g}, {gate['steps']} steps; "
          f"changed: {gate['changed']}; redo recommended: {[r['experiment'] for r in gate['redo_recommended']] or 'none'}")
    for note in gate["notes"]:
        print(f"  {note}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
