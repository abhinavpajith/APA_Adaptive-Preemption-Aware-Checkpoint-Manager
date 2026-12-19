"""Tests for the offline multi-stage subprocess lifecycle harness."""

import json
from pathlib import Path

from apa.apa_models import ApaJobSpec, ApaStageSpec
from apa.apa_offline_runner import ApaOfflineRunner


def test_multistage_job_survives_simulated_preemption(tmp_path: Path) -> None:
    runner = ApaOfflineRunner(run_root=tmp_path / "apa_runs")
    spec = ApaJobSpec(
        name="apa-preempt-test",
        project="pytest",
        max_cost_usd=5.0,
        max_hourly_rate=0.25,
        stages=[
            ApaStageSpec(name="equil", total_steps=8, step_sleep_s=0.01, checkpoint_every_steps=3, preempt_at_step=5),
            ApaStageSpec(name="prod", total_steps=6, step_sleep_s=0.01, checkpoint_every_steps=3),
        ],
    )
    out = runner.run_job(spec)
    assert out["status"] == "completed"
    assert out["preemptions"] == 1
    assert out["stages_completed"] == ["equil", "prod"]

    events = [e["event"] for e in runner.read_events()]
    assert "preempted_and_checkpointed" in events
    assert "job_completed" in events


def test_budget_guard_halts_job(tmp_path: Path) -> None:
    runner = ApaOfflineRunner(run_root=tmp_path / "apa_runs")
    spec = ApaJobSpec(
        name="apa-budget-test",
        max_cost_usd=0.001,
        max_hourly_rate=10.0,
        stages=[
            ApaStageSpec(name="stage1", total_steps=5, step_sleep_s=0.01, checkpoint_every_steps=2),
            ApaStageSpec(name="stage2", total_steps=5, step_sleep_s=0.01, checkpoint_every_steps=2),
        ],
    )
    out = runner.run_job(spec, simulated_min_per_step=5.0)
    assert out["status"] == "budget_exceeded"


def test_reconcile_marks_stale_running_job_interrupted(tmp_path: Path) -> None:
    run_root = tmp_path / "apa_runs"
    run_root.mkdir(parents=True)
    state_file = run_root / "apa_state.json"
    state_file.write_text(
        json.dumps({"jobs": {"stale-job": {"status": "running", "active_pid": 99999999}}}),
        encoding="utf-8",
    )
    runner = ApaOfflineRunner(run_root=run_root)
    stale = runner.reconcile()
    assert stale == ["stale-job"]
    updated = json.loads(state_file.read_text(encoding="utf-8"))
    assert updated["jobs"]["stale-job"]["status"] == "interrupted"
