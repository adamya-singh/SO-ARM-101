"""Tests for the 2026-12-01 WSL2/CUDA memory-pressure fix: PreadNpyFrames, slim manifest loading, pinned staging."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from so_arm101_v2.data._serialization import content_sha256
from so_arm101_v2.learning.pi05 import CaptureSource, stored_frame_row_stride
from so_arm101_v2.learning.vision import PreadNpyFrames, StridedFrames, load_manifest_summary, load_vision_frames


def _write_synthetic_capture(directory: Path, *, episodes: int = 3, length: int = 6, row_stride: int = 2) -> Path:
    total = episodes * length
    per_ep = -(-length // row_stride)
    stored_rows = episodes * per_ep
    rng = np.random.default_rng(12345)
    images = rng.integers(0, 256, size=(stored_rows, 256, 256, 3), dtype=np.uint8)
    frames_path = directory / "images.npy"
    np.save(frames_path, images)

    arrays_path = directory / "demonstrations.npz"
    action_index = np.tile(np.arange(length, dtype=np.int64), episodes)
    np.savez(
        arrays_path,
        action_index=action_index,
        current_act=rng.normal(size=(total, 6)).astype(np.float32),
        executed_act=rng.normal(size=(total, 6)).astype(np.float32),
        progress=(action_index / float(length)).astype(np.float32),
        unused_large_field=np.zeros((total, 10), dtype=np.float64),
    )

    body = {
        "schema_version": 1,
        "episodes": [{"rows": length, "scenario_id": f"pose_{i}"} for i in range(episodes)],
        "arrays": {"path": "demonstrations.npz"},
        "frames": {
            "path": "images.npy",
            "sha256": hashlib.sha256(frames_path.read_bytes()).hexdigest(),
            "rows": stored_rows,
            "row_stride": row_stride,
            "dtype": "uint8",
            "frame_shape": [256, 256, 3],
        },
        "extra_payload": "x" * 2048,
    }
    body["content_sha256"] = content_sha256(body)
    manifest_path = directory / "manifest.json"
    manifest_path.write_text(json.dumps(body), encoding="utf-8")
    return manifest_path


def test_pread_npy_frames_matches_memmap_exactly(tmp_path: Path) -> None:
    manifest_path = _write_synthetic_capture(tmp_path, episodes=3, length=6, row_stride=2)
    frames_path = tmp_path / "images.npy"
    mm = np.load(frames_path, mmap_mode="r")
    reader = PreadNpyFrames(frames_path, evict_every_bytes=256 * 256 * 3 * 2)
    try:
        assert reader.shape == mm.shape
        assert reader.dtype == mm.dtype
        assert reader.nbytes == mm.nbytes
        assert len(reader) == len(mm)
        # int, negative int, slice, fancy array, empty array
        np.testing.assert_array_equal(reader[0], mm[0])
        np.testing.assert_array_equal(reader[-1], mm[-1])
        np.testing.assert_array_equal(reader[1:5:2], mm[1:5:2])
        picks = np.array([7, 2, 0, -2, 4, 2], dtype=np.int64)
        np.testing.assert_array_equal(reader[picks], mm[picks])
        empty = reader[np.array([], dtype=np.int64)]
        assert empty.shape == (0, 256, 256, 3) and empty.dtype == np.uint8
        with pytest.raises(IndexError):
            _ = reader[len(mm)]
    finally:
        reader.close()

    # StridedFrames wrapping PreadNpyFrames matches StridedFrames wrapping memmap
    _, frames_direct, _ = load_vision_frames(manifest_path, direct_frames=True, slim_manifest=True)
    _, frames_mmap, _ = load_vision_frames(manifest_path, direct_frames=False, slim_manifest=False)
    try:
        assert isinstance(frames_direct, StridedFrames)
        assert isinstance(frames_direct.stored, PreadNpyFrames)
        stored_rows = np.flatnonzero(frames_direct.stored_mask)
        np.testing.assert_array_equal(frames_direct[stored_rows], frames_mmap[stored_rows])
        np.testing.assert_array_equal(frames_direct[int(stored_rows[3])], frames_mmap[int(stored_rows[3])])
    finally:
        frames_direct.close()


def test_load_manifest_summary_subprocess_matches_in_process_and_catches_tampering(tmp_path: Path) -> None:
    from so_arm101_v2.learning import vision

    manifest_path = _write_synthetic_capture(tmp_path, episodes=2, length=4, row_stride=2)
    vision._MANIFEST_SUMMARY_CACHE.clear()
    in_proc = load_manifest_summary(manifest_path, verify_hash=True, subprocess_threshold=10_000_000)
    # Clear cache and force subprocess path with threshold=1
    vision._MANIFEST_SUMMARY_CACHE.clear()
    sub_proc = load_manifest_summary(manifest_path, verify_hash=True, subprocess_threshold=1)
    assert sub_proc == in_proc
    assert sub_proc["episodes"] == [{"rows": 4, "scenario_id": "pose_0"}, {"rows": 4, "scenario_id": "pose_1"}]
    assert "extra_payload" not in sub_proc
    assert stored_frame_row_stride(manifest_path) == 2

    # Tamper with the manifest and confirm subprocess raises ValueError
    tampered_path = tmp_path / "tampered.json"
    body = json.loads(manifest_path.read_text(encoding="utf-8"))
    body["extra_payload"] = "tampered"
    tampered_path.write_text(json.dumps(body), encoding="utf-8")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_manifest_summary(tampered_path, verify_hash=True, subprocess_threshold=1)


def test_capture_source_uses_direct_frames_and_matches_mmap(tmp_path: Path) -> None:
    manifest_path = _write_synthetic_capture(tmp_path, episodes=3, length=6, row_stride=2)
    source = CaptureSource.load(manifest_path, name="test")
    try:
        assert isinstance(source.frames, StridedFrames)
        assert isinstance(source.frames.stored, PreadNpyFrames)
        _, frames_mmap, _ = load_vision_frames(manifest_path, direct_frames=False, slim_manifest=False)
        picks = np.array([source.rows[4], source.rows[1], source.rows[0], source.rows[-1]], dtype=np.int64)
        np.testing.assert_array_equal(source.images(picks), frames_mmap[picks])
    finally:
        source.close()


def test_frames_to_tensor_cpu_matches_reference() -> None:
    torch = pytest.importorskip("torch")
    from so_arm101_v2.learning.vla_models import frames_to_tensor

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(4, 256, 256, 3), dtype=np.uint8)
    expected = torch.from_numpy(arr).permute(0, 3, 1, 2).float().div_(255.0)
    got = frames_to_tensor(arr, "cpu", shift=0)
    assert torch.equal(got, expected)
    # Also verify inference_mode -> normal mode reuse with the same batch size never creates an inference staging tensor
    with torch.inference_mode():
        got_inf = frames_to_tensor(arr, "cpu", shift=0)
    got_train = frames_to_tensor(arr, "cpu", shift=0)
    assert torch.equal(got_inf, expected) and torch.equal(got_train, expected)
