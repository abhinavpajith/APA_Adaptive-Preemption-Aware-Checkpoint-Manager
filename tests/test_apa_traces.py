"""Tests for APA synthetic trace generation and CSV validation."""

from pathlib import Path

import pytest

from apa.apa_traces import (
    generate_eval_eviction_schedule,
    generate_synthetic_traces,
    load_traces_csv,
    save_traces_csv,
)


def test_synthetic_traces_reproducible_and_censored() -> None:
    df1 = generate_synthetic_traces(n_runs=200, seed=7, regime="diurnal")
    df2 = generate_synthetic_traces(n_runs=200, seed=7, regime="diurnal")
    assert df1.equals(df2)
    assert (df1["duration_min"] > 0).all()
    assert set(df1["evicted"].unique()).issubset({0, 1})
    assert 0 < df1["evicted"].sum() < len(df1)


def test_csv_roundtrip_and_missing_column_validation(tmp_path: Path) -> None:
    df = generate_synthetic_traces(n_runs=50, seed=11)
    csv_path = save_traces_csv(df, tmp_path / "apa_test.csv")
    loaded = load_traces_csv(csv_path)
    assert len(loaded) == 50

    bad_path = tmp_path / "bad.csv"
    df.drop(columns=["evicted"]).to_csv(bad_path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_traces_csv(bad_path)


def test_eval_schedule_deterministic() -> None:
    s1 = generate_eval_eviction_schedule(seed=42, horizon_min=1000.0)
    s2 = generate_eval_eviction_schedule(seed=42, horizon_min=1000.0)
    assert s1 == s2
    assert sum(s1) >= 1000.0
