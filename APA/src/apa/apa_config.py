"""YAML configuration loading, ${VAR} substitution, template merge, and sweeps."""

from __future__ import annotations

import copy
import itertools
import re
from pathlib import Path
from typing import Any

import yaml

from apa.apa_models import ApaJobSpec, ApaStageSpec, ApaStoragePreset

_VAR_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")

DEFAULT_STORAGE_PRESETS: dict[str, ApaStoragePreset] = {
    "local_nvme": ApaStoragePreset(
        name="local_nvme",
        write_mb_s=1500.0,
        read_mb_s=2200.0,
        commit_overhead_s=0.1,
        per_checkpoint_usd=0.0,
        description="Local NVMe SSD with atomic rename",
    ),
    "local_ssd": ApaStoragePreset(
        name="local_ssd",
        write_mb_s=450.0,
        read_mb_s=520.0,
        commit_overhead_s=0.25,
        per_checkpoint_usd=0.0,
        description="Consumer SATA SSD (fsync enabled)",
    ),
    "network_nfs": ApaStoragePreset(
        name="network_nfs",
        write_mb_s=120.0,
        read_mb_s=180.0,
        commit_overhead_s=1.0,
        per_checkpoint_usd=0.0,
        description="Shared campus/cluster network filesystem",
    ),
    "object_store": ApaStoragePreset(
        name="object_store",
        write_mb_s=65.0,
        read_mb_s=110.0,
        commit_overhead_s=2.5,
        per_checkpoint_usd=0.002,
        description="Remote object bucket upload over WAN",
    ),
    "slow_rsync": ApaStoragePreset(
        name="slow_rsync",
        write_mb_s=25.0,
        read_mb_s=40.0,
        commit_overhead_s=4.0,
        per_checkpoint_usd=0.001,
        description="Throttled SSH/rsync mirror to home workstation",
    ),
}


def load_yaml_file(path: str | Path) -> dict[str, Any]:
    """Load a YAML file safely and return a dictionary."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"YAML file not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level YAML mapping in {p}")
    return raw


def substitute_vars(obj: Any, variables: dict[str, Any]) -> Any:
    """Recursively replace ${KEY} and ${KEY:-default} placeholders."""
    if isinstance(obj, str):
        def _repl(match: re.Match[str]) -> str:
            key = match.group(1)
            default = match.group(2)
            if key in variables:
                return str(variables[key])
            if default is not None:
                return default
            return match.group(0)

        return _VAR_PATTERN.sub(_repl, obj)
    if isinstance(obj, list):
        return [substitute_vars(item, variables) for item in obj]
    if isinstance(obj, dict):
        return {k: substitute_vars(v, variables) for k, v in obj.items()}
    return obj


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Deep-merge two mappings without mutating inputs."""
    merged = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(merged.get(k), dict):
            merged[k] = deep_merge(merged[k], v)
        else:
            merged[k] = copy.deepcopy(v)
    return merged


def load_templates(templates_path: str | Path) -> dict[str, dict[str, Any]]:
    """Load APA built-in or user-supplied job templates."""
    data = load_yaml_file(templates_path)
    templates = data.get("templates", data)
    if not isinstance(templates, dict):
        raise ValueError("Templates YAML must define a 'templates' mapping.")
    return templates


def resolve_job_spec(
    job_path: str | Path,
    variables: dict[str, Any] | None = None,
    templates_path: str | Path | None = None,
    template_override: str | None = None,
) -> ApaJobSpec:
    """Load a job YAML, optionally merge a template, substitute vars, return ApaJobSpec."""
    raw = load_yaml_file(job_path)
    tpl_name = template_override or raw.get("template")
    merged = raw

    if tpl_name and templates_path:
        templates = load_templates(templates_path)
        if tpl_name not in templates:
            raise KeyError(f"Template '{tpl_name}' not found in {templates_path}")
        merged = deep_merge(templates[tpl_name], raw)

    if variables:
        merged = substitute_vars(merged, variables)

    stages_raw = merged.get("stages") or []
    stages: list[ApaStageSpec] = []
    if stages_raw:
        for s in stages_raw:
            stages.append(
                ApaStageSpec(
                    name=str(s["name"]),
                    total_steps=int(s.get("total_steps", 20)),
                    step_sleep_s=float(s.get("step_sleep_s", 0.1)),
                    checkpoint_every_steps=int(s.get("checkpoint_every_steps", 5)),
                    preempt_at_step=int(s["preempt_at_step"])
                    if s.get("preempt_at_step") is not None
                    else None,
                )
            )
    else:
        stages.append(
            ApaStageSpec(
                name="main",
                total_steps=int(merged.get("total_steps", 20)),
                step_sleep_s=float(merged.get("step_sleep_s", 0.1)),
                checkpoint_every_steps=int(merged.get("checkpoint_every_steps", 5)),
                preempt_at_step=int(merged["preempt_at_step"])
                if merged.get("preempt_at_step") is not None
                else None,
            )
        )

    resources = merged.get("resources", {})
    budget = merged.get("budget", {})
    checkpoint_cfg = merged.get("checkpoint", {})

    return ApaJobSpec(
        name=str(merged.get("name", "apa-job")),
        project=str(merged.get("project", "apa-demo")),
        template=tpl_name,
        gpu_type=str(resources.get("gpu_type", merged.get("gpu_type", "RTX_3060"))),
        region=str(resources.get("region", merged.get("region", "us-east"))),
        checkpoint_size_gb=float(checkpoint_cfg.get("size_gb", 2.0)),
        max_cost_usd=float(budget.get("max_cost_usd", 2.0)),
        max_hourly_rate=float(budget.get("max_hourly_rate", 0.25)),
        checkpoint_pattern=str(checkpoint_cfg.get("pattern", "*.ckpt.json")),
        atomic_checkpoints=bool(checkpoint_cfg.get("atomic", True)),
        stages=stages,
        env={str(k): str(v) for k, v in (merged.get("env") or {}).items()},
    )


def expand_sweep_matrix(sweep_path: str | Path) -> list[dict[str, Any]]:
    """Expand a Cartesian-product matrix YAML into concrete job override dicts."""
    raw = load_yaml_file(sweep_path)
    matrix = raw.get("matrix") or {}
    if not isinstance(matrix, dict) or not matrix:
        raise ValueError("Sweep YAML must include a non-empty 'matrix' mapping.")

    keys = list(matrix.keys())
    value_lists = [v if isinstance(v, list) else [v] for v in matrix.values()]
    base_name = str(raw.get("name_prefix", "apa-sweep"))
    template_file = raw.get("template_job")

    expanded: list[dict[str, Any]] = []
    for idx, combo in enumerate(itertools.product(*value_lists), start=1):
        params = dict(zip(keys, combo))
        slug = "-".join(f"{k.lower()}{v}" for k, v in params.items())
        expanded.append(
            {
                "index": idx,
                "job_name": f"{base_name}-{idx:02d}-{slug}",
                "template_job": template_file,
                "params": params,
            }
        )
    return expanded


def get_storage_preset(name: str, config: dict[str, Any] | None = None) -> ApaStoragePreset:
    """Lookup a storage preset from config overrides or built-in defaults."""
    if config and "storage_presets" in config and name in config["storage_presets"]:
        entry = config["storage_presets"][name]
        return ApaStoragePreset(
            name=name,
            write_mb_s=float(entry["write_mb_s"]),
            read_mb_s=float(entry.get("read_mb_s", entry["write_mb_s"])),
            commit_overhead_s=float(entry.get("commit_overhead_s", 0.25)),
            per_checkpoint_usd=float(entry.get("per_checkpoint_usd", 0.0)),
            description=str(entry.get("description", "")),
        )
    if name in DEFAULT_STORAGE_PRESETS:
        return DEFAULT_STORAGE_PRESETS[name]
    valid = ", ".join(sorted(DEFAULT_STORAGE_PRESETS))
    raise KeyError(f"Unknown storage preset '{name}'. Available: {valid}")
