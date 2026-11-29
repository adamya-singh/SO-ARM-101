"""Print the ACT settings experiment 61's gate chose, for queue scripts to read when a job starts (2026-11-28).

  python tools/act_baseline_settings.py --flags    ->  --lr 0.0001 --backbone-lr 1e-05 --kl-weight 10 --steps 40000
  python tools/act_baseline_settings.py --json     ->  {"lr": 0.0001, "backbone_lr": 1e-05, "kl_weight": 10.0, "steps": 40000}

The values come from ``gate.json`` (tools/act_baseline_gate.py) and are printed on stdout, alone, so
``$(python tools/act_baseline_settings.py --flags)`` can go straight into a tools/vla_finetune.py command line. If
``gate.json`` does not exist or is malformed, nothing is printed on stdout, the reason goes to stderr and the exit
code is 2: a job that cannot read the gate must stop, not train on a guess.

``--gate <file>`` reads another gate file (the rehearsal's); the default is experiment 61's.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GATE = ROOT / "artifacts/so_arm101_v2/bench_pick_replace_v1/experiments/act_baseline_redo_20261128/gate.json"


def read_gate(path: Path) -> dict:
    """The gate's settings as {"lr", "backbone_lr", "kl_weight", "steps"}; ValueError says what is wrong with the file."""
    if not path.exists():
        raise ValueError(f"{path} does not exist (experiment 61's gate job has not written it)")
    try:
        gate = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from None
    if not isinstance(gate, dict) or not isinstance(gate.get("settings"), dict):
        raise ValueError(f"{path} has no 'settings' object")
    out = {}
    for key in ("lr", "backbone_lr", "kl_weight"):
        value = gate["settings"].get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{path}: settings.{key} must be a positive number, found {value!r}")
        out[key] = float(value)
    steps = gate.get("steps")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0:
        raise ValueError(f"{path}: steps must be a positive integer, found {steps!r}")
    if not isinstance(gate.get("changed"), bool):
        raise ValueError(f"{path}: changed must be true or false, found {gate.get('changed')!r}")
    out["steps"] = steps
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--flags", action="store_true", help="print --lr <v> --backbone-lr <v> --kl-weight <v> --steps <n>")
    group.add_argument("--json", action="store_true", help="print the settings object")
    p.add_argument("--gate", type=Path, default=DEFAULT_GATE)
    args = p.parse_args(argv)
    try:
        s = read_gate(args.gate)
    except ValueError as exc:
        print(f"act_baseline_settings: {exc}", file=sys.stderr)
        return 2
    if args.flags:
        print(f"--lr {s['lr']:g} --backbone-lr {s['backbone_lr']:g} --kl-weight {s['kl_weight']:g} --steps {s['steps']}")
    else:
        print(json.dumps(s))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
