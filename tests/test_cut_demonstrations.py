"""Cut-off demonstrations (CaptureSource.cut_action, 2026-11-27): no sample at or after the cut, later chunk steps are NaN."""
from pathlib import Path

import numpy as np

from so_arm101_v2.learning.pi05 import CaptureSource, QuantileStats


def source(cut):
    episodes, length = 3, 40
    n = episodes * length
    action_index = np.tile(np.arange(length), episodes).astype(np.int64)
    episode_of_row = np.repeat(np.arange(episodes, dtype=np.int32), length)
    rng = np.random.default_rng(0)
    rows = np.flatnonzero(action_index % 10 == 0) if cut is None else np.flatnonzero((action_index % 10 == 0) & (action_index < cut))
    return CaptureSource(
        name="t", manifest_path=Path("x"), frames=None, current_norm=rng.normal(size=(n, 6)).astype(np.float32),
        executed_norm=rng.normal(size=(n, 6)).astype(np.float32), progress=(action_index / length).astype(np.float32),
        action_index=action_index, last_index=(episode_of_row * length + length - 1).astype(np.int64), episode_of_row=episode_of_row,
        scenario_ids=["a", "b", "c"], rows=rows, first_index=(episode_of_row * length).astype(np.int64), cut_action=cut)


def test_cut_marks_missing_steps_and_keeps_the_rest_identical():
    full, cut = source(None), source(25)
    assert cut.action_index[cut.rows].max() == 20
    rows = cut.rows
    a, b = full.targets(rows, 12), cut.targets(rows, 12)
    assert not np.isnan(a).any()
    steps = cut.action_index[rows][:, None] + np.arange(12)[None, :]
    assert np.array_equal(np.isnan(b).all(axis=-1), steps >= 25) and np.array_equal(np.isnan(b).any(axis=-1), steps >= 25)
    assert np.array_equal(a[steps < 25], b[steps < 25])


def test_statistics_skip_missing_steps():
    stats = QuantileStats.from_sources([source(25)], 12, samples=1000)
    assert np.isfinite(stats.action_q01).all() and np.isfinite(stats.action_q99).all()


def test_mixed_frame_spacings_are_refused_by_name(tmp_path):
    import json

    import pytest

    from so_arm101_v2.learning.pi05 import check_frame_row_strides, stored_frame_row_stride

    paths = []
    for name, frames in (("a", dict(row_stride=18)), ("b", dict(row_stride=30)), ("c", dict())):
        paths.append(tmp_path / f"{name}.json")
        paths[-1].write_text(json.dumps(dict(frames=frames)))
    strides = [stored_frame_row_stride(p) for p in paths]
    assert strides == [18, 30, 1]           # a capture that stored every frame has no row_stride
    assert check_frame_row_strides(["b", "b2"], [30, 30]) == [30, 30]
    with pytest.raises(ValueError) as refused:
        check_frame_row_strides(["cap_a", "cap_b"], strides[:2])
    assert "cap_a: a frame every 18 actions" in str(refused.value) and "cap_b: a frame every 30 actions" in str(refused.value)
    assert "--allow-mixed-stride" in str(refused.value)
    assert check_frame_row_strides(["cap_a", "cap_b"], strides[:2], allow_mixed=True) == [18, 30]
