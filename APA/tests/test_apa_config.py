"""Tests for APA YAML config parsing, variable substitution, templates, and sweeps."""

from pathlib import Path

import pytest

from apa.apa_config import (
    deep_merge,
    expand_sweep_matrix,
    get_storage_preset,
    resolve_job_spec,
    substitute_vars,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_substitute_vars_with_defaults() -> None:
    raw = {"name": "${JOB_NAME:-apa-default}", "nested": ["${GPU}", "${UNSET}"]}
    out = substitute_vars(raw, {"GPU": "RTX_4090"})
    assert out["name"] == "apa-default"
    assert out["nested"] == ["RTX_4090", "${UNSET}"]


def test_deep_merge_preserves_base_keys() -> None:
    base = {"resources": {"gpu_type": "RTX_3060", "region": "eu-west"}, "name": "base"}
    over = {"resources": {"region": "us-east"}}
    merged = deep_merge(base, over)
    assert merged["resources"]["gpu_type"] == "RTX_3060"
    assert merged["resources"]["region"] == "us-east"
    assert base["resources"]["region"] == "eu-west"


def test_resolve_sample_job_spec() -> None:
    spec = resolve_job_spec(
        REPO_ROOT / "configs" / "apa_job.yaml",
        variables={"JOB_NAME": "apa-test-run", "GPU_TYPE": "RTX_4090"},
        templates_path=REPO_ROOT / "configs" / "apa_templates.yaml",
    )
    assert spec.name == "apa-test-run"
    assert spec.gpu_type == "RTX_4090"
    assert len(spec.stages) == 3
    assert spec.stages[0].preempt_at_step == 7


def test_expand_sweep_cartesian_product() -> None:
    jobs = expand_sweep_matrix(REPO_ROOT / "configs" / "apa_sweep.yaml")
    assert len(jobs) == 2 * 2 * 3
    assert jobs[0]["job_name"].startswith("apa-sweep-01-")


def test_get_storage_preset_errors_on_unknown() -> None:
    preset = get_storage_preset("object_store")
    assert preset.write_mb_s > 0
    with pytest.raises(KeyError):
        get_storage_preset("nonexistent_bucket")
