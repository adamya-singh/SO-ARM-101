"""Experiment 61's selection, report, gate and settings tools on small synthetic results folders (2026-11-28). CPU only."""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import act_baseline_gate as gate  # noqa: E402
import act_baseline_report as report  # noqa: E402
import act_baseline_select as select  # noqa: E402
import act_baseline_settings as settings  # noqa: E402

SEEDS = (202, 101, 303)
GRID = ["lr1e-4_bb1e-5_kl10", "lr3e-5_bb1e-5_kl10", "lr3e-4_bb1e-4_kl1"]
CURRENT, OTHER, HOT = GRID


def write_run(root: Path, setting: str, steps: int, seed: int, successes, *, arm=None, final=3e-4, curve=None, pickups_extra=2, rollouts=100):
    """One finished training and its four cells; ``successes`` is one count per cell or a single count for all four."""
    name = select.run_name(setting, steps, seed, arm)
    s = select.parse_setting(setting)
    prev = 3 if arm in ("prev", "offprev") else 0
    capture = "capture_v3" if arm in ("off", "offprev") else "capture_v2"
    run = root / "runs" / name
    (run / "model").mkdir(parents=True)
    config = dict(learning_rate=s["lr"], backbone_learning_rate=s["backbone_lr"], kl_weight=s["kl_weight"], max_steps=steps, seed=seed,
                  extra={"prev_commands": prev} if prev else {})
    (run / "result.json").write_text(json.dumps(dict(identity=dict(config=config, train_manifests=[f"/x/{capture}/capture_train/manifest.json"]),
                                                     final=dict(heldout_start_90=final), rollouts={"30": dict(successes=20, pickups=21, rollouts=30)})))
    curve = curve if curve is not None else [(0, 0.2), (steps // 2, 4e-4), (steps, final)]
    (run / "heldout_curve.jsonl").write_text("".join(json.dumps(dict(step=st, heldout_start_90=v)) + "\n" for st, v in curve))
    counts = successes if isinstance(successes, (list, tuple)) else [successes] * len(select.CELLS)
    for cell, n in zip(select.CELLS, counts):
        cell_dir = root / "evals" / f"{name}__{cell}"
        cell_dir.mkdir(parents=True)
        (cell_dir / "result.json").write_text(json.dumps(dict(successes=n, pickups=min(rollouts, n + pickups_extra), rollouts=rollouts,
                                                              identity=dict(checkpoint=str(run / "model" / "act.pt"), execute=30))))
    return name


def build_sweep(root: Path, per_seed: dict[str, tuple[int, int, int]], **special):
    for setting, counts in per_seed.items():
        for seed, n in zip(SEEDS, counts):
            write_run(root, setting, 40000, seed, n, **special.get(f"{setting}_s{seed}", {}))


def sweep(root: Path, *extra) -> int:
    return select.main(["--root", str(root), "--stage", "sweep", "--settings", *GRID, *extra])


def test_standard_error_formula():
    c = select.compare([310, 317, 323], [225, 215, 218])
    va, vb = 42.3333333333, 26.3333333333      # sample variances of the two triples
    assert c["difference"] == 292
    assert c["se"] == pytest.approx(math.sqrt(3 * va + 3 * vb)) and c["se_source"] == "seed_spread" and c["se_binomial"] is None
    assert c["threshold"] == pytest.approx(2 * c["se"]) and c["wins"]
    # with the rollout counts the binomial value is the floor: here it is the larger one
    c = select.compare([310, 317, 323], [225, 215, 218], 1200, 1200)
    binomial = math.sqrt(950 * (1 - 950 / 1200) + 658 * (1 - 658 / 1200))
    assert c["se_binomial"] == pytest.approx(binomial) and c["se_seed_spread"] == pytest.approx(math.sqrt(3 * va + 3 * vb))
    assert c["se"] == pytest.approx(binomial) and c["se_source"] == "binomial" and c["wins"]
    wide = select.compare([200, 320, 430], [225, 215, 218], 1200, 1200)       # a wide seed spread: that one is used
    assert wide["se_source"] == "seed_spread" and wide["se"] == wide["se_seed_spread"] > wide["se_binomial"]
    assert select.compare([300], [200])["se"] is None and not select.compare([300], [200])["wins"]     # one seed: no standard error


def test_winner_replaces_current_only_beyond_two_standard_errors(tmp_path):
    clear, close = tmp_path / "clear", tmp_path / "close"
    build_sweep(clear, {CURRENT: (55, 56, 54), OTHER: (80, 78, 79), HOT: (50, 50, 51)})
    assert sweep(clear) == 0
    d = json.loads((clear / "selection.json").read_text())["sweep"]
    assert d["decision"]["ranking"] == [OTHER, CURRENT, HOT] and d["decision"]["replaced"] and d["chosen"]["name"] == OTHER
    assert d["decision"]["comparison"]["difference"] == 4 * (237 - 165) and d["complete"]
    # a lead of 4 x 9 = 36 pooled successes with a seed spread that makes 2 SE larger than that: the current settings stay
    build_sweep(close, {CURRENT: (55, 56, 54), OTHER: (70, 48, 56), HOT: (50, 50, 51)})
    assert sweep(close) == 0
    d = json.loads((close / "selection.json").read_text())["sweep"]
    assert d["decision"]["winner"] == OTHER and not d["decision"]["replaced"] and d["chosen"]["name"] == CURRENT
    assert 0 < d["decision"]["comparison"]["difference"] <= d["decision"]["comparison"]["threshold"]
    assert "Chosen: **lr1e-4_bb1e-5_kl10**" in (close / "selection.md").read_text()


def test_zero_seed_spread_does_not_let_a_small_lead_replace(tmp_path):
    # identical per-seed totals on both sides: the seed-spread SE is 0, the binomial floor decides
    build_sweep(tmp_path, {CURRENT: (55, 55, 55), OTHER: (56, 56, 56), HOT: (50, 50, 50)})
    assert sweep(tmp_path) == 0
    d = json.loads((tmp_path / "selection.json").read_text())["sweep"]["decision"]
    c = d["comparison"]
    assert d["winner"] == OTHER and c["difference"] == 12 and c["se_seed_spread"] == 0 and c["se_source"] == "binomial"
    assert c["se"] == pytest.approx(math.sqrt(672 * (1 - 672 / 1200) + 660 * (1 - 660 / 1200))) and c["threshold"] > 12
    assert not d["replaced"] and d["chosen"] == CURRENT
    assert "used (the larger): binomial" in (tmp_path / "selection.md").read_text()


def test_diverged_settings_are_excluded(tmp_path):
    # OTHER has the most successes but one seed ends at more than 10x its minimum; HOT has a NaN on one seed
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (90, 91, 92), HOT: (95, 95, 95)},
                **{f"{OTHER}_s101": dict(final=0.17), f"{HOT}_s303": dict(final=float("nan"))})
    assert sweep(tmp_path) == 0
    d = json.loads((tmp_path / "selection.json").read_text())["sweep"]      # strict JSON: NaN was written as a string
    assert set(d["decision"]["diverged"]) == {OTHER, HOT} and d["decision"]["ranking"] == [CURRENT]
    assert d["chosen"]["name"] == CURRENT and not d["decision"]["replaced"]
    rows = {c["name"]: c for c in d["candidates"]}
    assert rows[OTHER]["diverged_seeds"] == [101] and rows[HOT]["diverged_seeds"] == [303] and rows[HOT]["per_seed_heldout"]["303"] == "nan"
    # exactly 10x is not diverged, just above is
    edge = tmp_path / "edge"
    build_sweep(edge, {CURRENT: (55, 56, 54), OTHER: (50, 50, 50), HOT: (50, 50, 50)},
                **{f"{OTHER}_s202": dict(final=4e-3, curve=[(0, 0.2), (20000, 4e-4), (40000, 4e-3)]),
                   f"{HOT}_s202": dict(final=4.1e-3, curve=[(0, 0.2), (20000, 4e-4), (40000, 4.1e-3)])})
    assert sweep(edge) == 0
    assert json.loads((edge / "selection.json").read_text())["sweep"]["decision"]["diverged"] == [HOT]


def test_a_diverged_current_setting_cannot_stay(tmp_path):
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (50, 50, 51), HOT: (40, 40, 40)}, **{f"{CURRENT}_s202": dict(final=0.2)})
    assert sweep(tmp_path) == 0
    d = json.loads((tmp_path / "selection.json").read_text())["sweep"]["decision"]
    assert d["chosen"] == OTHER and d["replaced"] and "diverged" in d["reason"]


def test_missing_work_fails_loudly_and_names_it(tmp_path, capsys):
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (80, 78, 79), HOT: (50, 50, 51)})
    gone_run = tmp_path / "runs" / select.run_name(HOT, 40000, 303) / "result.json"
    gone_cell = tmp_path / "evals" / f"{select.run_name(OTHER, 40000, 101)}__servo_real_like_v1" / "result.json"
    gone_run.unlink(); gone_cell.unlink()
    short = tmp_path / "evals" / f"{select.run_name(HOT, 40000, 202)}__servo" / "result.json"
    short.write_text(json.dumps(dict(json.loads(short.read_text()), rollouts=30)))
    with pytest.raises(SystemExit) as stop:
        sweep(tmp_path)
    err = capsys.readouterr().err
    assert stop.value.code == 2 and not (tmp_path / "selection.json").exists()
    assert str(gone_run) in err and str(gone_cell) in err and "has 30 rollouts, expected 100" in err
    assert sweep(tmp_path, "--allow-missing") == 0
    d = json.loads((tmp_path / "selection.json").read_text())["sweep"]
    assert not d["complete"] and len(d["missing"]) == 3 and set(d["decision"]["incomplete"]) == {OTHER, HOT}
    assert d["decision"]["ranking"] == [CURRENT] and d["chosen"]["name"] == CURRENT
    # the current settings themselves incomplete: they cannot be compared, so they stay; nothing whole at all is an error
    build_sweep(tmp_path / "b", {CURRENT: (55, 56, 54), OTHER: (80, 78, 79)})
    (tmp_path / "b" / "evals" / f"{select.run_name(CURRENT, 40000, 303)}__servo" / "result.json").unlink()
    assert select.main(["--root", str(tmp_path / "b"), "--stage", "sweep", "--settings", CURRENT, OTHER, "--allow-missing"]) == 0
    d = json.loads((tmp_path / "b" / "selection.json").read_text())["sweep"]["decision"]
    assert d["chosen"] == CURRENT and not d["replaced"] and "not been measured in full" in d["reason"]
    with pytest.raises(SystemExit):
        select.main(["--root", str(tmp_path / "b"), "--stage", "sweep", "--settings", CURRENT, "--allow-missing"])


def test_a_run_trained_with_other_settings_than_its_name_is_refused(tmp_path, capsys):
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (80, 78, 79), HOT: (50, 50, 51)})
    path = tmp_path / "runs" / select.run_name(OTHER, 40000, 202) / "result.json"
    r = json.loads(path.read_text()); r["identity"]["config"]["kl_weight"] = 1.0
    path.write_text(json.dumps(r))
    with pytest.raises(SystemExit):
        sweep(tmp_path)
    assert "its name says" in capsys.readouterr().err


def finish(root: Path, long_counts, arms=None):
    """After a sweep: the 80,000-step runs of the chosen setting, the length stage, the previous-commands arm, report and gate."""
    chosen = json.loads((root / "selection.json").read_text())["sweep"]["chosen"]["name"]
    for seed, n in zip(SEEDS, long_counts):
        write_run(root, chosen, 80000, seed, n)
    assert select.main(["--root", str(root), "--stage", "length"]) == 0
    final = json.loads((root / "selection.json").read_text())["chosen"]
    for arm, counts in (arms or dict(prev=(60, 60, 61))).items():
        for seed, n in zip(SEEDS, counts):
            write_run(root, final["name"], final["steps"], seed, n, arm=arm)
    return final


def test_unchanged_choice_gives_an_empty_redo_list_and_the_flags(tmp_path, capsys):
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (50, 51, 49), HOT: (50, 50, 51)})
    assert sweep(tmp_path) == 0
    final = finish(tmp_path, (56, 55, 55))             # 80,000 steps: one pooled success more per cell, inside 2 SE
    assert final["name"] == CURRENT and final["steps"] == 40000 and not final["changed"]
    assert report.main(["--root", str(tmp_path)]) == 0 and gate.main(["--root", str(tmp_path)]) == 0
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["settings"] == {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10.0} and g["steps"] == 40000 and g["changed"] is False
    assert g["previous"] == {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10, "steps": 40000} and g["redo_recommended"] == []
    assert any("redo_recommended is empty" in n for n in g["notes"]) and g["replaced"][0]["experiment"] == "56"
    assert g["evidence"]["sweep"]["chosen"] == CURRENT and g["evidence"]["base"]["pooled_rollouts"] == 1200 and g["decided_at"]
    capsys.readouterr()
    assert settings.main(["--gate", str(tmp_path / "gate.json"), "--flags"]) == 0
    assert capsys.readouterr().out == "--lr 0.0001 --backbone-lr 1e-05 --kl-weight 10 --steps 40000\n"
    assert settings.main(["--gate", str(tmp_path / "gate.json"), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10.0, "steps": 40000}


def test_changed_settings_and_length_recommend_experiment_53(tmp_path):
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (80, 78, 79), HOT: (50, 50, 51)})
    assert sweep(tmp_path) == 0
    final = finish(tmp_path, (90, 91, 90), arms=dict(prev=(96, 97, 96)))
    assert final["name"] == OTHER and final["steps"] == 80000 and final["changed"]
    assert final["runs"] == {str(s): f"{OTHER}_steps80000_s{s}" for s in SEEDS}
    assert report.main(["--root", str(tmp_path)]) == 0
    m = json.loads((tmp_path / "matrix.json").read_text())
    assert m["setting"] == OTHER and m["steps"] == 80000 and m["arms"]["base"]["pooled_successes"] == 4 * 271
    assert sorted(m["arms"]) == ["base", "prev"]                   # off and offprev were withdrawn on 2026-11-29
    assert m["arms"]["prev"]["per_cell"]["servo"]["per_seed_successes"] == {"202": 96, "101": 97, "303": 96}
    assert m["against_base"]["prev"]["servo"]["helps"]
    assert not select.compare([85, 99, 80], [90, 91, 90], 300, 300)["wins"]      # a lead inside a wide seed spread does not win
    assert gate.main(["--root", str(tmp_path)]) == 0
    g = json.loads((tmp_path / "gate.json").read_text())
    assert g["changed"] is True and g["steps"] == 80000 and g["settings"] == {"lr": 3e-5, "backbone_lr": 1e-5, "kl_weight": 10.0}
    assert [r["experiment"] for r in g["redo_recommended"]] == ["53"] and g["replaced"][0]["runs"] == [f"runs/{OTHER}_steps80000_s{s}" for s in SEEDS]
    assert g["evidence"]["length"]["replaced"] and g["evidence"]["length"]["comparison"]["difference"] == 4 * (271 - 237)


def test_report_and_gate_refuse_missing_work(tmp_path, capsys):
    build_sweep(tmp_path, {CURRENT: (55, 56, 54), OTHER: (50, 51, 49), HOT: (50, 50, 51)})
    assert sweep(tmp_path) == 0
    with pytest.raises(SystemExit):            # no selection of the length yet
        gate.main(["--root", str(tmp_path)])
    assert report.main(["--root", str(tmp_path)]) == 2
    finish(tmp_path, (56, 55, 55))
    (tmp_path / "evals" / f"{select.run_name(CURRENT, 40000, 101, 'prev')}__servo" / "result.json").unlink()
    capsys.readouterr()
    assert report.main(["--root", str(tmp_path)]) == 2 and "prev_s101__servo" in capsys.readouterr().err
    assert not (tmp_path / "matrix.json").exists() and not (tmp_path / "gate.json").exists()
    assert report.main(["--root", str(tmp_path), "--allow-missing"]) == 0
    with pytest.raises(SystemExit) as stop:    # the report is incomplete: no gate without --allow-missing
        gate.main(["--root", str(tmp_path)])
    assert stop.value.code == 2 and not (tmp_path / "gate.json").exists()


def test_settings_tool_fails_on_a_missing_or_malformed_gate(tmp_path, capsys):
    path = tmp_path / "gate.json"
    assert settings.main(["--gate", str(path), "--flags"]) == 2
    out = capsys.readouterr()
    assert out.out == "" and "does not exist" in out.err
    for text in ("{not json", json.dumps({"steps": 40000, "changed": False}),
                 json.dumps({"settings": {"lr": 1e-4, "backbone_lr": 1e-5}, "steps": 40000, "changed": False}),
                 json.dumps({"settings": {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10}, "steps": "40000", "changed": False}),
                 json.dumps({"settings": {"lr": 1e-4, "backbone_lr": 1e-5, "kl_weight": 10}, "steps": 40000})):
        path.write_text(text)
        assert settings.main(["--gate", str(path), "--flags"]) == 2
        out = capsys.readouterr()
        assert out.out == "" and out.err.startswith("act_baseline_settings:")
