"""Core data models for APA."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class ApaStoragePreset:
    """Throughput and cost profile for a checkpoint destination."""

    name: str
    write_mb_s: float
    read_mb_s: float
    commit_overhead_s: float = 0.25
    per_checkpoint_usd: float = 0.0
    description: str = ""


@dataclass(frozen=True)
class ApaIoBenchmarkResult:
    """Result from a local disk I/O benchmark or scaled preset estimate."""

    source: str
    payload_mb: float
    raw_write_mb_s: float
    effective_write_mb_s: float
    read_mb_s: float
    write_time_s: float
    fsync_time_s: float
    commit_overhead_s: float
    compressed: bool = False
    compression_ratio: float = 1.0
    notes: str = ""

    def checkpoint_duration_min(
        self,
        checkpoint_size_gb: float,
        preset: ApaStoragePreset | None = None,
    ) -> float:
        """Estimate total checkpoint write time in minutes for a target size."""
        size_mb = max(checkpoint_size_gb, 0.0) * 1024.0
        if preset is not None:
            bw = max(preset.write_mb_s, 1e-6)
            commit_s = max(preset.commit_overhead_s, 0.0)
        else:
            bw = max(self.effective_write_mb_s, 1e-6)
            commit_s = max(self.commit_overhead_s, 0.0)
        eff_size_mb = size_mb * (self.compression_ratio if self.compressed else 1.0)
        return (eff_size_mb / bw + commit_s) / 60.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ApaTraceRecord:
    """One historical or synthetic spot-instance run observation."""

    run_id: str
    gpu_type: str
    region: str
    start_hour_utc: float
    duration_min: float
    evicted: int  # 1 = evicted (event), 0 = right-censored normal completion
    spot_price_usd_hr: float
    regime: str = "mixed"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ApaHazardModel:
    """Fitted survival and time-varying hazard model."""

    mode: str  # "constant", "weibull", "diurnal", "weibull_diurnal"
    n_runs: int
    n_evictions: int
    total_exposure_min: float
    const_lambda_per_min: float
    weibull_shape: float
    weibull_scale_min: float
    hourly_hazard_per_min: list[float]
    hourly_multiplier: list[float]
    km_times_min: list[float] = field(default_factory=list)
    km_survival: list[float] = field(default_factory=list)
    gpu_type: str = "ALL"
    region: str = "ALL"

    @property
    def mtbf_min(self) -> float:
        return 1.0 / max(self.const_lambda_per_min, 1e-12)

    def hazard_rate(self, age_min: float, hour_utc: float) -> float:
        """Instantaneous hazard rate in evictions per minute."""
        t = max(float(age_min), 1e-4)
        hr_idx = int(hour_utc % 24)

        if self.mode == "constant":
            base = self.const_lambda_per_min
        elif self.mode == "weibull":
            k = self.weibull_shape
            eta = max(self.weibull_scale_min, 1e-4)
            base = (k / eta) * ((t / eta) ** (k - 1.0))
        elif self.mode == "diurnal":
            base = self.hourly_hazard_per_min[hr_idx]
        elif self.mode == "weibull_diurnal":
            k = self.weibull_shape
            eta = max(self.weibull_scale_min, 1e-4)
            base_age = (k / eta) * ((t / eta) ** (k - 1.0))
            base = base_age * self.hourly_multiplier[hr_idx]
        else:
            raise ValueError(f"Unsupported hazard mode: {self.mode}")

        # Numerical safety bounds: [1e-6, 0.5] evictions/min
        return float(min(max(base, 1e-6), 0.5))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ApaCostParams:
    """Economic and systems parameters for checkpoint interval optimization."""

    delta_min: float  # Checkpoint write duration (minutes)
    restore_min: float = 1.5  # Instance restart + checkpoint load time (minutes)
    instance_rate_usd_hr: float = 0.25  # Spot hourly rate ($/hr)
    checkpoint_storage_usd: float = 0.0  # Direct write/upload fee per checkpoint
    atomic: bool = True  # Atomic write-then-rename protects prior checkpoint
    min_interval_min: float = 2.0
    max_interval_min: float = 240.0

    @property
    def rate_per_min(self) -> float:
        return self.instance_rate_usd_hr / 60.0


@dataclass(frozen=True)
class ApaIntervalResult:
    """Recommended checkpoint interval and expected overhead breakdown."""

    strategy: str
    interval_min: float
    expected_cost_per_useful_hr: float
    expected_overhead_ratio: float
    effective_hazard_per_hr: float
    effective_mtbf_min: float
    cycle_survival_prob: float
    young_baseline_min: float
    daly_baseline_min: float
    feasible: bool = True
    warning: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class ApaTimelinePoint:
    """Per-decision log point emitted by the discrete-event simulator."""

    step: int
    wall_min: float
    hour_utc: float
    useful_min: float
    hazard_per_hr: float
    chosen_interval_min: float
    event: str  # "checkpoint", "eviction", "complete", "restore"


@dataclass
class ApaSimulationResult:
    """Aggregated outcome of one strategy replayed over an eviction timeline."""

    strategy: str
    completed: bool
    target_useful_min: float
    completed_useful_min: float
    ckpt_io_min: float
    wasted_rollback_min: float
    restore_min: float
    total_billed_min: float
    num_checkpoints: int
    num_evictions: int
    num_corrupted_writes: int
    total_compute_cost_usd: float
    total_storage_cost_usd: float
    total_cost_usd: float
    cost_saved_vs_none_usd: float = 0.0
    cost_saved_vs_fixed_usd: float = 0.0
    cost_saved_vs_fixed_pct: float = 0.0
    cost_saved_vs_daly_usd: float = 0.0
    cost_saved_vs_daly_pct: float = 0.0
    wasted_time_cut_vs_fixed_pct: float = 0.0
    mean_interval_min: float = 0.0
    min_interval_used_min: float = 0.0
    max_interval_used_min: float = 0.0
    timeline: list[ApaTimelinePoint] = field(default_factory=list)

    @property
    def efficiency_pct(self) -> float:
        if self.total_billed_min <= 0:
            return 0.0
        return 100.0 * self.completed_useful_min / self.total_billed_min

    def summary_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("timeline", None)
        d["efficiency_pct"] = round(self.efficiency_pct, 2)
        return d


@dataclass
class ApaStageSpec:
    """Single stage inside an offline multi-stage APA job."""

    name: str
    total_steps: int = 20
    step_sleep_s: float = 0.15
    checkpoint_every_steps: int = 5
    preempt_at_step: int | None = None


@dataclass
class ApaJobSpec:
    """Declarative job specification (modeled for offline APA testing)."""

    name: str
    project: str = "apa-demo"
    template: str | None = None
    gpu_type: str = "RTX_3060"
    region: str = "us-east"
    checkpoint_size_gb: float = 2.0
    max_cost_usd: float = 2.0
    max_hourly_rate: float = 0.25
    checkpoint_pattern: str = "*.ckpt.json"
    atomic_checkpoints: bool = True
    stages: list[ApaStageSpec] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
