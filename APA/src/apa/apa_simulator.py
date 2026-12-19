"""Deterministic trace-driven discrete-event simulator comparing 4 checkpoint strategies."""

from __future__ import annotations

import math

import numpy as np

from apa.apa_calculator import optimize_adaptive_interval, optimize_static_interval
from apa.apa_models import (
    ApaCostParams,
    ApaHazardModel,
    ApaSimulationResult,
    ApaTimelinePoint,
)


def simulate_strategy(
    strategy: str,
    eviction_schedule_min: list[float],
    model: ApaHazardModel,
    params: ApaCostParams,
    target_useful_min: float = 960.0,
    start_hour_utc: float = 12.0,
    fixed_interval_min: float = 30.0,
    max_billed_factor: float = 30.0,
) -> ApaSimulationResult:
    """Replay an identical spot-eviction lifetime schedule under one checkpoint policy.

    Exact conservation invariant (when completed):
      completed_useful_min + ckpt_io_min + wasted_rollback_min + restore_min == total_billed_min
    """
    if strategy not in {"none", "fixed", "static_daly", "adaptive"}:
        raise ValueError(f"Unsupported strategy: {strategy}")
    if not eviction_schedule_min:
        raise ValueError("eviction_schedule_min must not be empty")

    static_daly_tau = optimize_static_interval(model, params, method="daly").interval_min

    useful_committed = 0.0
    uncommitted = 0.0
    prev_block_useful = 0.0
    prev_block_ckpt_io = 0.0

    ckpt_io_min = 0.0
    wasted_rollback_min = 0.0
    restore_total_min = 0.0
    num_checkpoints = 0
    num_evictions = 0
    num_corrupted = 0
    storage_cost_usd = 0.0

    sched_idx = 0
    life_remaining = float(eviction_schedule_min[0])
    instance_age = 0.0
    max_billed_min = max(target_useful_min * max_billed_factor, target_useful_min + 600.0)
    step = 0
    completed = False

    intervals_used: list[float] = []
    timeline: list[ApaTimelinePoint] = []

    def total_billed() -> float:
        return useful_committed + uncommitted + ckpt_io_min + wasted_rollback_min + restore_total_min

    def next_instance() -> None:
        nonlocal sched_idx, life_remaining, instance_age, restore_total_min
        sched_idx += 1
        if sched_idx < len(eviction_schedule_min):
            life_remaining = float(eviction_schedule_min[sched_idx])
        else:
            # Wrap deterministically only if schedule exhausted before job finished
            life_remaining = float(eviction_schedule_min[sched_idx % len(eviction_schedule_min)])
        instance_age = 0.0
        restore_total_min += params.restore_min

    while True:
        billed = total_billed()
        if billed >= max_billed_min:
            break

        remaining_useful = target_useful_min - (useful_committed + uncommitted)
        if remaining_useful <= 1e-9:
            completed = True
            break

        cur_hour = (start_hour_utc + billed / 60.0) % 24.0
        local_hazard_hr = model.hazard_rate(instance_age, cur_hour) * 60.0

        if strategy == "none":
            tau = float("inf")
        elif strategy == "fixed":
            tau = max(float(fixed_interval_min), 0.25)
        elif strategy == "static_daly":
            tau = static_daly_tau
        else:
            tau = optimize_adaptive_interval(model, instance_age, cur_hour, params).interval_min

        if math.isfinite(tau):
            intervals_used.append(tau)

        run_compute = min(tau, remaining_useful)

        # Case 1: Evicted during compute window
        if life_remaining <= run_compute:
            partial_compute = max(life_remaining, 0.0)
            wasted_rollback_min += uncommitted + partial_compute
            uncommitted = 0.0
            num_evictions += 1
            step += 1
            timeline.append(
                ApaTimelinePoint(
                    step=step,
                    wall_min=round(total_billed(), 2),
                    hour_utc=round((start_hour_utc + total_billed() / 60.0) % 24.0, 2),
                    useful_min=round(useful_committed, 2),
                    hazard_per_hr=round(local_hazard_hr, 4),
                    chosen_interval_min=round(tau, 2) if math.isfinite(tau) else 0.0,
                    event="eviction",
                )
            )
            next_instance()
            continue

        # Survived compute window
        life_remaining -= run_compute
        instance_age += run_compute
        uncommitted += run_compute

        # Check job completion before taking another unnecessary checkpoint
        if target_useful_min - (useful_committed + uncommitted) <= 1e-9:
            completed = True
            step += 1
            timeline.append(
                ApaTimelinePoint(
                    step=step,
                    wall_min=round(total_billed(), 2),
                    hour_utc=round((start_hour_utc + total_billed() / 60.0) % 24.0, 2),
                    useful_min=round(useful_committed + uncommitted, 2),
                    hazard_per_hr=round(local_hazard_hr, 4),
                    chosen_interval_min=round(tau, 2) if math.isfinite(tau) else 0.0,
                    event="complete",
                )
            )
            break

        # Attempt checkpoint write
        delta = max(params.delta_min, 0.0)
        storage_cost_usd += params.checkpoint_storage_usd

        if life_remaining > delta:
            life_remaining -= delta
            instance_age += delta
            ckpt_io_min += delta
            useful_committed += uncommitted
            prev_block_useful = uncommitted
            prev_block_ckpt_io = delta
            uncommitted = 0.0
            num_checkpoints += 1
            step += 1
            timeline.append(
                ApaTimelinePoint(
                    step=step,
                    wall_min=round(total_billed(), 2),
                    hour_utc=round((start_hour_utc + total_billed() / 60.0) % 24.0, 2),
                    useful_min=round(useful_committed, 2),
                    hazard_per_hr=round(local_hazard_hr, 4),
                    chosen_interval_min=round(tau, 2),
                    event="checkpoint",
                )
            )
        else:
            # Evicted mid-checkpoint write!
            partial_write = max(life_remaining, 0.0)
            num_evictions += 1
            if params.atomic:
                wasted_rollback_min += uncommitted + partial_write
                uncommitted = 0.0
            else:
                # Non-atomic write corrupts the prior committed checkpoint too
                wasted_rollback_min += uncommitted + partial_write
                if prev_block_useful > 0.0 or prev_block_ckpt_io > 0.0:
                    num_corrupted += 1
                    wasted_rollback_min += prev_block_useful + prev_block_ckpt_io
                    useful_committed = max(useful_committed - prev_block_useful, 0.0)
                    ckpt_io_min = max(ckpt_io_min - prev_block_ckpt_io, 0.0)
                    prev_block_useful = 0.0
                    prev_block_ckpt_io = 0.0
                uncommitted = 0.0

            step += 1
            timeline.append(
                ApaTimelinePoint(
                    step=step,
                    wall_min=round(total_billed(), 2),
                    hour_utc=round((start_hour_utc + total_billed() / 60.0) % 24.0, 2),
                    useful_min=round(useful_committed, 2),
                    hazard_per_hr=round(local_hazard_hr, 4),
                    chosen_interval_min=round(tau, 2),
                    event="eviction",
                )
            )
            next_instance()

    final_useful = useful_committed + uncommitted
    final_billed = final_useful + ckpt_io_min + wasted_rollback_min + restore_total_min
    compute_cost = final_billed * params.rate_per_min
    total_cost = compute_cost + storage_cost_usd

    mean_int = float(np.mean(intervals_used)) if intervals_used else 0.0
    min_int = float(np.min(intervals_used)) if intervals_used else 0.0
    max_int = float(np.max(intervals_used)) if intervals_used else 0.0

    return ApaSimulationResult(
        strategy=strategy,
        completed=completed,
        target_useful_min=round(target_useful_min, 2),
        completed_useful_min=round(final_useful, 4),
        ckpt_io_min=round(ckpt_io_min, 4),
        wasted_rollback_min=round(wasted_rollback_min, 4),
        restore_min=round(restore_total_min, 4),
        total_billed_min=round(final_billed, 4),
        num_checkpoints=num_checkpoints,
        num_evictions=num_evictions,
        num_corrupted_writes=num_corrupted,
        total_compute_cost_usd=round(compute_cost, 4),
        total_storage_cost_usd=round(storage_cost_usd, 4),
        total_cost_usd=round(total_cost, 4),
        mean_interval_min=round(mean_int, 2),
        min_interval_used_min=round(min_int, 2),
        max_interval_used_min=round(max_int, 2),
        timeline=timeline,
    )


def compare_all_strategies(
    eviction_schedule_min: list[float],
    model: ApaHazardModel,
    params: ApaCostParams,
    target_useful_min: float = 960.0,
    start_hour_utc: float = 12.0,
    fixed_interval_min: float = 30.0,
) -> dict[str, ApaSimulationResult]:
    """Run all 4 strategies over identical eviction timelines and populate savings."""
    results = {
        s: simulate_strategy(
            strategy=s,
            eviction_schedule_min=eviction_schedule_min,
            model=model,
            params=params,
            target_useful_min=target_useful_min,
            start_hour_utc=start_hour_utc,
            fixed_interval_min=fixed_interval_min,
        )
        for s in ("none", "fixed", "static_daly", "adaptive")
    }

    c_none = results["none"].total_cost_usd
    c_fixed = results["fixed"].total_cost_usd
    c_daly = results["static_daly"].total_cost_usd
    w_fixed = results["fixed"].wasted_rollback_min

    for res in results.values():
        res.cost_saved_vs_none_usd = round(c_none - res.total_cost_usd, 4)
        res.cost_saved_vs_fixed_usd = round(c_fixed - res.total_cost_usd, 4)
        res.cost_saved_vs_fixed_pct = round(
            100.0 * (c_fixed - res.total_cost_usd) / max(c_fixed, 1e-9), 2
        )
        res.cost_saved_vs_daly_usd = round(c_daly - res.total_cost_usd, 4)
        res.cost_saved_vs_daly_pct = round(
            100.0 * (c_daly - res.total_cost_usd) / max(c_daly, 1e-9), 2
        )
        res.wasted_time_cut_vs_fixed_pct = round(
            100.0 * (w_fixed - res.wasted_rollback_min) / max(w_fixed, 1e-9), 2
        )

    return results
