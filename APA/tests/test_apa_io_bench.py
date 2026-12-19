"""Tests for APA local disk I/O benchmark."""

from pathlib import Path

import pytest

from apa.apa_io_bench import run_local_io_benchmark
from apa.apa_models import ApaStoragePreset


def test_local_io_bench_uncompressed_and_compressed(tmp_path: Path) -> None:
    res = run_local_io_benchmark(payload_mb=4.0, target_dir=tmp_path, use_fsync=True, compress=False, repeats=1)
    assert res.raw_write_mb_s > 0
    assert res.effective_write_mb_s > 0
    assert res.read_mb_s > 0
    assert res.checkpoint_duration_min(2.0) > 0

    res_c = run_local_io_benchmark(payload_mb=4.0, target_dir=tmp_path, use_fsync=False, compress=True, repeats=1)
    assert res_c.compressed is True
    assert 0.05 < res_c.compression_ratio < 1.05


def test_preset_scaling_duration() -> None:
    res = run_local_io_benchmark(payload_mb=2.0, use_fsync=False, repeats=1)
    slow = ApaStoragePreset(name="slow", write_mb_s=50.0, read_mb_s=50.0, commit_overhead_s=2.0)
    fast = ApaStoragePreset(name="fast", write_mb_s=500.0, read_mb_s=500.0, commit_overhead_s=0.1)
    assert res.checkpoint_duration_min(4.0, slow) > res.checkpoint_duration_min(4.0, fast)


def test_invalid_payload_rejected() -> None:
    with pytest.raises(ValueError):
        run_local_io_benchmark(payload_mb=0.0)
