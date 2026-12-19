"""Standalone stdlib-only dummy worker for offline APA preemption/recovery testing."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from pathlib import Path

PREEMPT_EXIT_CODE = 75
_stop_requested = False


def _handle_signal(signum: int, _frame: object) -> None:
    global _stop_requested
    _stop_requested = True
    print(f"[apa_worker] Caught signal {signum}; scheduling atomic checkpoint.", flush=True)


def save_atomic_checkpoint(ckpt_path: Path, state: dict[str, object]) -> None:
    """Crash-safe write-then-fsync-then-replace checkpoint save."""
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = ckpt_path.with_suffix(ckpt_path.suffix + ".tmp")
    payload = json.dumps(state, indent=2)
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, ckpt_path)


def load_checkpoint(ckpt_path: Path) -> dict[str, object] | None:
    if not ckpt_path.exists():
        return None
    return json.loads(ckpt_path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="APA offline dummy worker")
    parser.add_argument("--stage", required=True)
    parser.add_argument("--total-steps", type=int, default=20)
    parser.add_argument("--step-sleep", type=float, default=0.05)
    parser.add_argument("--ckpt-every", type=int, default=5)
    parser.add_argument("--ckpt-path", required=True)
    parser.add_argument("--preempt-flag", required=True)
    parser.add_argument("--attempt", type=int, default=1)
    parser.add_argument("--inject-preempt-step", type=int, default=-1)
    args = parser.parse_args(argv)

    signal.signal(signal.SIGTERM, _handle_signal)
    if hasattr(signal, "SIGINT"):
        signal.signal(signal.SIGINT, _handle_signal)

    ckpt_path = Path(args.ckpt_path)
    preempt_flag = Path(args.preempt_flag)

    state = load_checkpoint(ckpt_path)
    if state and state.get("stage") == args.stage:
        start_step = int(state.get("step", 0))
        accum = float(state.get("accum", 0.0))
        print(
            f"[apa_worker] Resuming stage={args.stage} from step {start_step}/{args.total_steps}",
            flush=True,
        )
    else:
        start_step = 0
        accum = 0.0
        print(
            f"[apa_worker] Starting stage={args.stage} fresh (0/{args.total_steps})",
            flush=True,
        )

    for step in range(start_step + 1, args.total_steps + 1):
        if _stop_requested or preempt_flag.exists() or (
            args.attempt == 1 and args.inject_preempt_step == step
        ):
            save_atomic_checkpoint(
                ckpt_path,
                {
                    "stage": args.stage,
                    "step": step - 1,
                    "total_steps": args.total_steps,
                    "accum": round(accum, 6),
                    "reason": "preempted",
                    "attempt": args.attempt,
                    "timestamp": time.time(),
                },
            )
            preempt_flag.unlink(missing_ok=True)
            print(
                f"[apa_worker] Preempted cleanly at step {step - 1}/{args.total_steps}; checkpoint saved.",
                flush=True,
            )
            return PREEMPT_EXIT_CODE

        time.sleep(max(args.step_sleep, 0.0))
        accum += step * 0.5
        print(f"[apa_worker] stage={args.stage} Step {step}/{args.total_steps}", flush=True)

        if step % max(args.ckpt_every, 1) == 0 or step == args.total_steps:
            save_atomic_checkpoint(
                ckpt_path,
                {
                    "stage": args.stage,
                    "step": step,
                    "total_steps": args.total_steps,
                    "accum": round(accum, 6),
                    "reason": "complete" if step == args.total_steps else "periodic",
                    "attempt": args.attempt,
                    "timestamp": time.time(),
                },
            )

    print(f"[apa_worker] Stage {args.stage} complete.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
