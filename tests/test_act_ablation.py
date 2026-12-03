"""Unit tests for ACT VAE & transformer-size CLI flags, identity invariance, and act_ablation_report.py (CPU only)."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))

import act_ablation_report as ab_report  # noqa: E402
from so_arm101_v2.learning.pi05 import QuantileStats  # noqa: E402
from so_arm101_v2.learning.vla_models import ACTModel, DEFAULTS, VLAConfig, load_model  # noqa: E402


def _dummy_stats() -> QuantileStats:
    return QuantileStats(
        np.full(7, -1.0, np.float32),
        np.full(7, 1.0, np.float32),
        np.full(6, -1.0, np.float32),
        np.full(6, 1.0, np.float32),
    )


def test_default_act_identity_unchanged_by_new_config_options() -> None:
    cfg = VLAConfig(kind="act", **DEFAULTS["act"])
    d = dataclasses.asdict(cfg)
    assert d["use_vae"] is True
    assert d["dim_model"] == 512
    assert d["n_encoder_layers"] == 4
    assert d["extra"] == {}


@pytest.mark.parametrize(
    "label,kwargs,max_params",
    [
        ("no_vae", dict(use_vae=False, kl_weight=0.0), 35_000_000),
        ("d256_ff1024_e4", dict(dim_model=256, n_encoder_layers=4, extra={"dim_feedforward": 1024}), 21_000_000),
        ("d256_ff1024_e2", dict(dim_model=256, n_encoder_layers=2, extra={"dim_feedforward": 1024}), 17_500_000),
        ("d128_ff512_e2", dict(dim_model=128, n_encoder_layers=2, extra={"dim_feedforward": 512, "n_heads": 4}), 13_500_000),
        ("d256_ff1024_e2_novae", dict(dim_model=256, n_encoder_layers=2, use_vae=False, kl_weight=0.0, extra={"dim_feedforward": 1024}), 15_000_000),
    ],
)
def test_act_ablation_variants_build_loss_sample_and_checkpoint_roundtrip(tmp_path: Path, label: str, kwargs: dict, max_params: int) -> None:
    torch = pytest.importorskip("torch")
    defaults = dict(DEFAULTS["act"])
    defaults.update(kwargs)
    cfg = VLAConfig(kind="act", **defaults)
    stats = _dummy_stats()
    model, info = ACTModel.build(cfg, stats, device="cpu", load_pretrained=False)
    assert info["parameters_total"] <= max_params, f"{label}: {info['parameters_total']}"

    rng = np.random.default_rng(0)
    frames = rng.integers(0, 256, size=(2, 256, 256, 3), dtype=np.uint8)
    state = rng.normal(size=(2, 7)).astype(np.float32)
    targets = rng.normal(size=(2, 90, 6)).astype(np.float32)
    model.train()
    loss, per_joint = model.loss(frames, state, targets)
    assert torch.isfinite(loss) and per_joint.shape == (6,)
    loss.backward()

    ckpt = tmp_path / f"{label}.pt"
    model.save(ckpt, dict(info=info))
    loaded = load_model(ckpt, device="cpu")
    pred_a = model.sample(frames, state)
    pred_b = loaded.sample(frames, state)
    assert pred_a.shape == (2, 90, 6)
    np.testing.assert_allclose(pred_a, pred_b, atol=1e-5)


def test_act_ablation_report_verdicts_and_speedup(tmp_path: Path) -> None:
    base_root = tmp_path / "base"
    exp_root = tmp_path / "exp"
    cells = ["servo", "servo_real_like_v1", "servo_real_like_offset_v1", "servo_bench_physics_v2"]

    def make_arm(root: Path, prefix: str, counts, *, params: int, sps: float, final_ho: float = 3e-4, curve_min: float = 3e-4):
        for seed, c in zip((202, 101, 303), counts):
            rname = f"{prefix}_s{seed}"
            rdir = root / "runs" / rname
            rdir.mkdir(parents=True)
            (rdir / "result.json").write_text(json.dumps(dict(info=dict(parameters_total=params), final=dict(heldout_start_90=final_ho))))
            (rdir / "heldout_curve.jsonl").write_text(json.dumps(dict(step=20000, heldout_start_90=curve_min)) + "\n" + json.dumps(dict(step=40000, heldout_start_90=final_ho)) + "\n")
            (rdir / "train.log").write_text(f"VLA step 200/40000 loss 0.1 grad 1.0 {sps:.1f} samples/s wait 0% eta 1.0 h\n")
            for cell in cells:
                edir = root / "evals" / f"{rname}__{cell}"
                edir.mkdir(parents=True)
                (edir / "result.json").write_text(json.dumps(dict(successes=c, pickups=c + 2, rollouts=100, closure=dict(lateral_median_mm=4.5))))

    make_arm(base_root, "lr1e-4_bb1e-5_kl10_steps40000", (55, 56, 54), params=51_600_000, sps=950.0)
    make_arm(exp_root, "good_fast", (56, 55, 54), params=16_000_000, sps=2200.0)
    make_arm(exp_root, "drops_acc", (30, 31, 29), params=12_400_000, sps=2600.0)
    make_arm(exp_root, "diverged_arm", (55, 55, 55), params=34_200_000, sps=1400.0, final_ho=0.05, curve_min=3e-4)

    rc = ab_report.main([
        "--root", str(exp_root),
        "--baseline-root", str(base_root),
        "--arms", "good_fast", "drops_acc", "diverged_arm",
    ])
    assert rc == 0
    rep = json.loads((exp_root / "report.json").read_text())
    assert rep["complete"] is True
    assert rep["comparisons"]["good_fast"]["holds_accuracy"] is True
    assert rep["comparisons"]["good_fast"]["speedup_vs_base"] == pytest.approx(2200.0 / 950.0, abs=0.02)
    assert rep["comparisons"]["drops_acc"]["holds_accuracy"] is False
    assert rep["arms"]["diverged_arm"]["diverged"] is True
    assert rep["comparisons"]["diverged_arm"]["holds_accuracy"] is False
