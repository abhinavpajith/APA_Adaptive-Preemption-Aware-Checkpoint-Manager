"""Offline spot-instance lifecycle harness inspired by documented upstream workflows.

Provides zero-cloud testing of:
- Multi-stage pipeline progression
- Atomic checkpoint save/restore across simulated preemption
- Budget enforcement guards
- Stale-state reconciliation after simulated runner interruption
- Structured JSONL event logging for dashboard inspection
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from apa.apa_models import ApaJobSpec

PREEMPT_EXIT_CODE = 75


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pid_is_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


class ApaOfflineRunner:
    """Runs ApaJobSpec locally in subprocesses with simulated preemption and cost guards."""

    def __init__(self, run_root: str | Path = "apa_runs") -> None:
        self.run_root = Path(run_root)
        self.run_root.mkdir(parents=True, exist_ok=True)
        self.events_path = self.run_root / "apa_events.jsonl"
        self.state_path = self.run_root / "apa_state.json"

    def _emit(self, job_name: str, event: str, details: dict[str, Any] | None = None) -> None:
        record = {
            "timestamp": _now_iso(),
            "job": job_name,
            "event": event,
            "details": details or {},
        }
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    def _load_state(self) -> dict[str, Any]:
        if not self.state_path.exists():
            return {"jobs": {}}
        return json.loads(self.state_path.read_text(encoding="utf-8"))

    def _save_state(self, state: dict[str, Any]) -> None:
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

    def read_events(self, limit: int = 200) -> list[dict[str, Any]]:
        if not self.events_path.exists():
            return []
        lines = [ln for ln in self.events_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        return [json.loads(ln) for ln in lines[-limit:]]

    def reconcile(self) -> list[str]:
        """Mark stale 'running' jobs whose PID has exited as 'interrupted'."""
        state = self._load_state()
        reconciled: list[str] = []
        for job_name, entry in state.get("jobs", {}).items():
            if entry.get("status") == "running" and not _pid_is_alive(entry.get("active_pid")):
                entry["status"] = "interrupted"
                entry["updated_at"] = _now_iso()
                reconciled.append(job_name)
                self._emit(job_name, "reconciled_stale_job", {"previous_pid": entry.get("active_pid")})
        if reconciled:
            self._save_state(state)
        return reconciled

    def run_job(
        self,
        spec: ApaJobSpec,
        max_attempts_per_stage: int = 3,
        simulated_min_per_step: float = 2.5,
    ) -> dict[str, Any]:
        """Execute all stages of an ApaJobSpec offline with preemption & budget checks."""
        job_dir = self.run_root / spec.name
        ckpt_dir = job_dir / "checkpoints"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        preempt_flag = job_dir / "apa_preempt.flag"
        preempt_flag.unlink(missing_ok=True)

        state = self._load_state()
        entry: dict[str, Any] = {
            "name": spec.name,
            "project": spec.project,
            "gpu_type": spec.gpu_type,
            "region": spec.region,
            "status": "running",
            "active_pid": None,
            "stages_completed": [],
            "preemptions": 0,
            "simulated_billed_min": 0.0,
            "simulated_cost_usd": 0.0,
            "max_cost_usd": spec.max_cost_usd,
            "updated_at": _now_iso(),
        }
        state.setdefault("jobs", {})[spec.name] = entry
        self._save_state(state)
        self._emit(spec.name, "job_submitted", {"stages": [s.name for s in spec.stages], "gpu": spec.gpu_type})

        worker_module = Path(__file__).with_name("apa_worker.py")
        rate_per_min = spec.max_hourly_rate / 60.0

        for stage in spec.stages:
            ckpt_path = ckpt_dir / f"{stage.name}.ckpt.json"
            stage_done = False

            for attempt in range(1, max_attempts_per_stage + 1):
                if entry["simulated_cost_usd"] >= spec.max_cost_usd:
                    entry["status"] = "budget_exceeded"
                    entry["active_pid"] = None
                    entry["updated_at"] = _now_iso()
                    self._save_state(state)
                    self._emit(
                        spec.name,
                        "budget_exceeded",
                        {"cost_usd": entry["simulated_cost_usd"], "max_cost_usd": spec.max_cost_usd},
                    )
                    return entry

                cmd = [
                    sys.executable,
                    str(worker_module),
                    "--stage",
                    stage.name,
                    "--total-steps",
                    str(stage.total_steps),
                    "--step-sleep",
                    str(stage.step_sleep_s),
                    "--ckpt-every",
                    str(stage.checkpoint_every_steps),
                    "--ckpt-path",
                    str(ckpt_path),
                    "--preempt-flag",
                    str(preempt_flag),
                    "--attempt",
                    str(attempt),
                    "--inject-preempt-step",
                    str(stage.preempt_at_step if stage.preempt_at_step is not None else -1),
                ]

                t0 = time.perf_counter()
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                entry["active_pid"] = proc.pid
                entry["updated_at"] = _now_iso()
                self._save_state(state)
                self._emit(
                    spec.name,
                    "stage_attempt_started",
                    {"stage": stage.name, "attempt": attempt, "pid": proc.pid},
                )

                stdout, stderr = proc.communicate(timeout=60)
                rc = proc.returncode
                elapsed_s = time.perf_counter() - t0
                steps_lines = sum(1 for ln in stdout.splitlines() if " Step " in ln)
                sim_min = max(steps_lines * simulated_min_per_step, simulated_min_per_step * 0.25)
                entry["simulated_billed_min"] = round(entry["simulated_billed_min"] + sim_min, 2)
                entry["simulated_cost_usd"] = round(
                    entry["simulated_billed_min"] * rate_per_min, 4
                )
                entry["active_pid"] = None
                entry["updated_at"] = _now_iso()

                if rc == 0:
                    entry["stages_completed"].append(stage.name)
                    self._save_state(state)
                    self._emit(
                        spec.name,
                        "stage_completed",
                        {"stage": stage.name, "attempt": attempt, "elapsed_s": round(elapsed_s, 3)},
                    )
                    stage_done = True
                    break
                if rc == PREEMPT_EXIT_CODE:
                    entry["preemptions"] += 1
                    ckpt_state = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {}
                    self._save_state(state)
                    self._emit(
                        spec.name,
                        "preempted_and_checkpointed",
                        {
                            "stage": stage.name,
                            "attempt": attempt,
                            "saved_step": ckpt_state.get("step", 0),
                        },
                    )
                    continue

                entry["status"] = "failed"
                entry["error"] = stderr.strip() or f"Worker exited with code {rc}"
                self._save_state(state)
                self._emit(
                    spec.name,
                    "stage_failed",
                    {"stage": stage.name, "exit_code": rc, "stderr": entry["error"]},
                )
                return entry

            if not stage_done:
                entry["status"] = "failed_max_attempts"
                self._save_state(state)
                return entry

        entry["status"] = "completed"
        entry["updated_at"] = _now_iso()
        self._save_state(state)
        self._emit(
            spec.name,
            "job_completed",
            {
                "stages_completed": entry["stages_completed"],
                "preemptions_survived": entry["preemptions"],
                "simulated_cost_usd": entry["simulated_cost_usd"],
            },
        )
        return entry
