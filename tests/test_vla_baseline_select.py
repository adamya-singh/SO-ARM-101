"""The SmolVLA and pi0.5 baseline selection tool on small synthetic results folders (2026-11-29). CPU only."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import vla_baseline_select as select  # noqa: E402

SEEDS = (202, 101, 303)


def write_run(root: Path, model: str, setting: str, steps: int, seed: int, successes: int, *, final=1e-3, curve=None, rollouts=100, config_patch=None):
    spec = select.MODELS[model]
    name = select.run_name(setting, steps, seed)
    s = select.parse_setting(model, setting)
    run = root / "runs" / name
    (run / "model").mkdir(parents=True)
    config = dict(learning_rate=s["lr"], max_steps=steps, seed=seed)
    if model == "smolvla":
        config["batch_size"] = s["batch"]
    else:
        config.update(train_scope=s["scope"], lora_learning_rate=s["lora_lr"] if s["lora_lr"] is not None else 1e-4)
    config.update(config_patch or {})
    (run / spec["result"]).write_text(json.dumps(dict(identity=dict(config=config, train_manifests=["/x/capture_v2/capture_train/manifest.json"]),
                                                      final=dict(heldout_start_90=final))))
    curve = curve if curve is not None else [(0, 0.2), (steps // 2, 2e-3), (int(steps * 0.8), 1.2e-3), (steps, final)]
    (run / "heldout_curve.jsonl").write_text("".join(json.dumps(dict(step=st, heldout_start_90=v)) + "\n" for st, v in curve))
    for cell in select.CELLS:
        cell_dir = root / "evals" / f"{name}__{cell}"
        cell_dir.mkdir(parents=True)
        (cell_dir / "result.json").write_text(json.dumps(dict(successes=successes, pickups=min(rollouts, successes + 2), rollouts=rollouts,
                                                              identity=dict(checkpoint=str(run / "model" / spec["checkpoint"]), execute=30))))
    return name


def build(root: Path, model: str, per_setting: dict, steps: int, **special):
    for setting, counts in per_setting.items():
        for seed, n in zip(SEEDS, counts):
            write_run(root, model, setting, steps, seed, n, **special.get(f"{setting}_s{seed}", {}))


def run(model: str, root: Path, *args) -> int:
    return select.main(["--model", model, "--root", str(root), "--experiment", "99", *args])


@pytest.mark.parametrize("model", ["smolvla", "pi05"])
def test_grid_names_parse_and_have_flags(model):
    names = select.settings(model)
    assert len(names) == 6 and select.MODELS[model]["current"] in names
    for name in names:
        assert select.parse_setting(model, name)["name"] == name
        assert select.trainer_flags(model, name).startswith("--lr ")
    with pytest.raises(ValueError):
        select.parse_setting(model, "lr1e-4_bb1e-5_kl10")


def test_flags_are_what_the_trainers_take():
    assert select.trainer_flags("smolvla", "lr1e-4_b64") == "--lr 1e-4 --batch 64 --micro 32"
    assert select.trainer_flags("pi05", "lr2.5e-5_lora") == "--lr 2.5e-5 --scope expert_lora --lora-lr 0.0001 --lora-rank 16"
    assert select.trainer_flags("pi05", "lr6e-5_expert") == "--lr 6e-5 --scope expert"


def test_sweep_keeps_current_on_a_small_lead_and_replaces_on_a_big_one(tmp_path):
    grid = ["lr1e-4_b32", "lr3e-5_b64"]
    small = tmp_path / "small"
    build(small, "smolvla", {"lr1e-4_b32": (50, 52, 51), "lr3e-5_b64": (52, 53, 52)}, 60000)
    assert run("smolvla", small, "--stage", "sweep", "--settings", *grid) == 0
    record = json.loads((small / "selection.json").read_text())
    assert record["sweep"]["decision"]["chosen"] == "lr1e-4_b32" and not record["sweep"]["decision"]["replaced"]
    big = tmp_path / "big"
    build(big, "smolvla", {"lr1e-4_b32": (50, 52, 51), "lr3e-5_b64": (80, 82, 81)}, 60000)
    assert run("smolvla", big, "--stage", "sweep", "--settings", *grid) == 0
    record = json.loads((big / "selection.json").read_text())
    assert record["sweep"]["decision"]["chosen"] == "lr3e-5_b64" and record["sweep"]["decision"]["replaced"]
    assert record["experiment"] == "99" and record["model"] == "smolvla"


def test_a_diverged_setting_is_out_and_a_wrong_config_is_refused(tmp_path):
    grid = ["lr2.5e-5_lora", "lr6e-5_expert"]
    root = tmp_path / "d"
    build(root, "pi05", {"lr2.5e-5_lora": (40, 41, 42), "lr6e-5_expert": (90, 91, 92)}, 20000,
          **{"lr6e-5_expert_s101": dict(final=5e-2, curve=[(0, 0.2), (10000, 1e-3), (20000, 5e-2)])})
    assert run("pi05", root, "--stage", "sweep", "--settings", *grid) == 0
    decision = json.loads((root / "selection.json").read_text())["sweep"]["decision"]
    assert decision["diverged"] == ["lr6e-5_expert"] and decision["chosen"] == "lr2.5e-5_lora"
    wrong = tmp_path / "w"
    build(wrong, "pi05", {"lr2.5e-5_lora": (40, 41, 42), "lr6e-5_expert": (50, 51, 52)}, 20000,
          **{"lr2.5e-5_lora_s202": dict(config_patch=dict(lora_learning_rate=3e-4))})
    with pytest.raises(SystemExit) as stop:
        run("pi05", wrong, "--stage", "sweep", "--settings", *grid)
    assert stop.value.code == 2 and not (wrong / "selection.json").exists()


def test_length_and_report_with_and_without_the_act_baseline(tmp_path, capsys):
    root = tmp_path / "r"
    build(root, "pi05", {"lr2.5e-5_lora": (40, 41, 42), "lr6e-5_expert": (30, 31, 32)}, 20000)
    build(root, "pi05", {"lr2.5e-5_lora": (70, 72, 71)}, 40000)
    assert run("pi05", root, "--stage", "sweep", "--settings", "lr2.5e-5_lora", "lr6e-5_expert") == 0
    assert run("pi05", root, "--print", "sweep") == 0 and capsys.readouterr().out.strip().endswith("lr2.5e-5_lora")
    assert run("pi05", root, "--stage", "length") == 0
    record = json.loads((root / "selection.json").read_text())
    assert record["chosen"]["steps"] == 40000 and record["chosen"]["changed"] and record["length"]["still_falling"]["all_falling"]
    capsys.readouterr()
    assert run("pi05", root, "--print", "final") == 0 and capsys.readouterr().out.split() == ["lr2.5e-5_lora", "40000"]
    assert run("pi05", root, "--stage", "report", "--act-root", str(tmp_path / "none")) == 0
    report = json.loads((root / "report.json").read_text())
    assert report["act"] is None and report["ours"]["pooled_successes"] == 4 * (70 + 72 + 71)
    act = tmp_path / "act"
    act.mkdir()
    cells = {c: dict(successes=270, pickups=280, rollouts=300) for c in select.CELLS}
    row = dict(steps=40000, complete=True, per_seed_successes={"202": 360, "101": 362, "303": 358}, pooled_successes=1080, pooled_pickups=1120,
               pooled_rollouts=1200, per_cell=cells, mean_heldout=3e-4)
    (act / "selection.json").write_text(json.dumps(dict(chosen=dict(name="lr1e-4_bb1e-5_kl10", steps=40000), length=dict(candidates=[row]))))
    assert run("pi05", root, "--stage", "report", "--act-root", str(act)) == 0
    report = json.loads((root / "report.json").read_text())
    assert report["act"]["pooled_successes"] == 1080 and report["comparison"]["act_wins"] and not report["comparison"]["wins"]
    assert "ACT is ahead" in (root / "report.md").read_text()
