"""Offline local disk I/O benchmark with optional fsync, atomic rename, and compression."""

from __future__ import annotations

import os
import tempfile
import time
import zlib
from pathlib import Path

from apa.apa_models import ApaIoBenchmarkResult


def run_local_io_benchmark(
    payload_mb: float = 32.0,
    target_dir: str | Path | None = None,
    use_fsync: bool = True,
    compress: bool = False,
    repeats: int = 2,
    chunk_mb: int = 4,
    seed: int = 42,
) -> ApaIoBenchmarkResult:
    """Benchmark sequential write + fsync + atomic rename + read on local disk.

    Uses a pseudo-random-plus-structured byte pattern so compression reflects
    realistic partially compressible model/simulation checkpoints rather than
    all-zero sparse files.
    """
    if payload_mb <= 0:
        raise ValueError("payload_mb must be > 0")
    if repeats < 1:
        raise ValueError("repeats must be >= 1")

    chunk_bytes = max(int(chunk_mb * 1024 * 1024), 64 * 1024)
    total_bytes = max(int(payload_mb * 1024 * 1024), 64 * 1024)

    # Mix random bytes (incompressible weights) with repeating headers (compressible metadata)
    rng_bytes = os.urandom(min(chunk_bytes // 2, 1024 * 1024))
    pad_len = max(chunk_bytes - len(rng_bytes), 0)
    pattern = (rng_bytes + (b"APA_CKPT_BLOCK_0" * ((pad_len // 16) + 1))[:pad_len])
    _ = seed  # Reserved for API parity

    write_times: list[float] = []
    fsync_times: list[float] = []
    commit_times: list[float] = []
    read_times: list[float] = []
    ratios: list[float] = []

    base_dir = Path(target_dir) if target_dir else Path(tempfile.gettempdir())
    base_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="apa_io_", dir=base_dir) as tmpdir:
        tmp_path = Path(tmpdir)
        for idx in range(repeats):
            staging = tmp_path / f"apa_bench_{idx}.tmp"
            final = tmp_path / f"apa_bench_{idx}.ckpt"

            written = 0
            raw_total = 0
            t_start = time.perf_counter()
            with open(staging, "wb", buffering=0) as f:
                while raw_total < total_bytes:
                    n = min(len(pattern), total_bytes - raw_total)
                    block = pattern[:n]
                    raw_total += n
                    if compress:
                        block = zlib.compress(block, level=1)
                    f.write(block)
                    written += len(block)
                t_after_write = time.perf_counter()
                if use_fsync:
                    f.flush()
                    os.fsync(f.fileno())
                t_after_fsync = time.perf_counter()

            # Atomic rename simulates crash-safe checkpoint commit
            t_commit_start = time.perf_counter()
            os.replace(staging, final)
            t_commit_end = time.perf_counter()

            # Read back sequentially
            t_read_start = time.perf_counter()
            with open(final, "rb") as f:
                while f.read(chunk_bytes):
                    pass
            t_read_end = time.perf_counter()

            write_times.append(max(t_after_write - t_start, 1e-6))
            fsync_times.append(max(t_after_fsync - t_after_write, 0.0))
            commit_times.append(max(t_commit_end - t_commit_start, 0.0))
            read_times.append(max(t_read_end - t_read_start, 1e-6))
            ratios.append(written / max(raw_total, 1))

            final.unlink(missing_ok=True)

    mean_write_s = sum(write_times) / repeats
    mean_fsync_s = sum(fsync_times) / repeats
    mean_commit_s = sum(commit_times) / repeats
    mean_read_s = sum(read_times) / repeats
    mean_ratio = sum(ratios) / repeats
    actual_mb = total_bytes / (1024.0 * 1024.0)

    raw_write_mb_s = actual_mb / mean_write_s
    effective_total_s = mean_write_s + mean_fsync_s + mean_commit_s
    effective_write_mb_s = (actual_mb * (mean_ratio if compress else 1.0)) / max(
        effective_total_s, 1e-6
    )
    read_mb_s = (actual_mb * (mean_ratio if compress else 1.0)) / mean_read_s

    notes = "Measured locally with atomic os.replace"
    if use_fsync:
        notes += " + os.fsync"
    if compress:
        notes += " + zlib(level=1)"

    return ApaIoBenchmarkResult(
        source="local_disk",
        payload_mb=round(actual_mb, 2),
        raw_write_mb_s=round(raw_write_mb_s, 2),
        effective_write_mb_s=round(effective_write_mb_s, 2),
        read_mb_s=round(read_mb_s, 2),
        write_time_s=round(mean_write_s, 4),
        fsync_time_s=round(mean_fsync_s, 4),
        commit_overhead_s=round(mean_commit_s, 4),
        compressed=compress,
        compression_ratio=round(mean_ratio, 3),
        notes=notes,
    )
