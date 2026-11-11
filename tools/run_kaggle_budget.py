"""Finite checkpoint-resume controller for the authorized Kaggle training job.

Runs on the host, never trains locally. Only launches another PRIVATE session
after the previous session completes and its trainer state is downloaded.
"""
import argparse
import csv
import contextlib
import io
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_kaggle import build


def cli(*args):
    result = subprocess.run(
        [sys.executable, str(ROOT / "tools/kaggle_cli.py"), *map(str, args)],
        cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr)[-3000:])
    return result.stdout


def remaining_quota():
    rows = csv.DictReader(line for line in io.StringIO(cli("quota", "-v")) if line.strip())
    gpu = next(row for row in rows if row["resource"] == "GPU")
    return float(gpu["remaining"].removesuffix("h")), gpu


def trainer_state(kernel, destination):
    destination.mkdir(parents=True, exist_ok=True)
    cli("kernels", "output", kernel, "-p", destination,
        "--file-pattern", r"trainer_state\.json$", "-q")
    states = [(json.loads(path.read_text(encoding="utf-8")), path)
              for path in destination.rglob("trainer_state.json")]
    if not states:
        raise RuntimeError("Completed kernel has no trainer state; refusing a fresh restart")
    state, path = max(states, key=lambda pair: pair[0]["global_step"])
    if state["global_step"] <= 0 or state["max_steps"] <= 0:
        raise RuntimeError("Invalid trainer progress")
    # A partial session must have a resumable checkpoint, not just adapter weights.
    if state["global_step"] < state["max_steps"]:
        if not any(p.parent.name == f"checkpoint-{state['global_step']}" for _, p in states):
            raise RuntimeError("Latest step has no saved optimizer/RNG checkpoint")
    return state


def stage_session(owner, number, source, hours, output, epochs=1.0, model_source=None):
    args = ["--mode", "train", "--model", "Qwen/Qwen3-4B-Instruct-2507",
            "--profile", "16gb", "--backend", "peft", "--gpus", "2",
            "--grad-accum", "8", "--seq-length", "6144", "--max-steps", "-1",
            "--epochs", str(epochs), "--time-budget-hours", str(hours),
            "--asr-views", "--reuse-inputs", "--attention", "xformers",
            "--optim", "adamw_8bit"]
    build(ROOT, output, args, isolated_torch=True)
    kernel = f"{owner}/lifemate-qwen3-budget-{number:02d}"
    metadata = {
        "id": kernel, "title": f"Lifemate Qwen3 Budget {number:02d}",
        "code_file": "run_kaggle.py", "language": "python", "kernel_type": "script",
        "is_private": "true", "enable_gpu": "true", "enable_internet": "true",
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{owner}/lifemate-train-public-test",
                            f"{owner}/lifemate-train-asr-cache"],
        "kernel_sources": list(dict.fromkeys([source, model_source or source])),
        "competition_sources": [], "model_sources": []}
    (output / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return kernel


@contextlib.contextmanager
def controller_lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as handle:
        handle.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-kernel", required=True)
    parser.add_argument("--next-run", type=int, default=3)
    parser.add_argument("--max-sessions", type=int, default=4)
    parser.add_argument("--reserve-hours", type=float, default=1.0)
    parser.add_argument("--quota-rate", type=float, default=2.0,
                        help="Quota hours per wall hour; default2 is conservative, use measured account rate")
    parser.add_argument("--poll-seconds", type=int, default=45)
    parser.add_argument("--epochs", type=float, default=1.0,
                        help="Measured T4 throughput fits one complete epoch within 30h")
    parser.add_argument("--model-source", help="Completed base-weight kernel; defaults to start-kernel")
    args = parser.parse_args()
    with controller_lock(ROOT / ".publish/kaggle-budget/controller.lock"):
        run_controller(args)


def run_controller(args):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/lifemate-qwen3-budget-\d+", args.start_kernel):
        raise ValueError("Use the authorized LifeMate budget kernel")
    if (args.reserve_hours < 1 or not 1 <= args.max_sessions <= 4
            or not 10 <= args.poll_seconds <= 60 or not 1 <= args.epochs <= 2
            or not 1 <= args.quota_rate <= 2):
        raise ValueError("Keep >=1h quota reserve, <=4 sessions and 10-60s polling")
    owner = args.start_kernel.split("/")[0]
    if args.model_source and not re.fullmatch(re.escape(owner) + r"/lifemate-qwen3-budget-\d+", args.model_source):
        raise ValueError("Base weights must come from the same owner's LifeMate kernel")
    kernel = args.start_kernel
    work = ROOT / ".publish/kaggle-budget"
    ledger = work / "controller-state.json"
    previous_step = -1
    sessions = 0
    number = args.next_run
    unchanged = None
    if ledger.exists():
        saved = json.loads(ledger.read_text(encoding="utf-8"))
        if saved.get("status") == "training_complete":
            print("TRAINING_COMPLETE", json.dumps(saved), flush=True)
            return
        if saved.get("status") in {"running_resume", "launching_resume"}:
            kernel = saved["kernel"] if saved["status"] == "running_resume" else saved["next_kernel"]
            # A launch with an unknown response is checked, never pushed twice.
            print("Recovering recorded session:", cli("kernels", "status", kernel).strip(), flush=True)
            sessions = saved["sessions_launched"] + (saved["status"] == "launching_resume")
            number = int(kernel.rsplit("-", 1)[1]) + 1
            previous_step = saved["step"]
    while True:
        try:
            status = cli("kernels", "status", kernel).strip()
        except RuntimeError as exc:
            print("Status temporarily unavailable:", str(exc)[-200:], flush=True)
            time.sleep(args.poll_seconds)
            continue
        if status != unchanged:
            print(status, flush=True)
            unchanged = status
        if any(word in status.upper() for word in ("ERROR", "CANCEL", "TIMEOUT", "FAILED")):
            raise RuntimeError(f"Session failed; preserving outputs for review: {status}")
        if "COMPLETE" not in status.upper():
            time.sleep(args.poll_seconds)
            continue
        state = trainer_state(kernel, work / "states" / kernel.split("/")[1])
        step, target = state["global_step"], state["max_steps"]
        if step <= previous_step:
            raise RuntimeError("No training progress; refusing repeated sessions")
        previous_step = step
        remaining, quota = remaining_quota()
        report = {"kernel": kernel, "step": step, "target_steps": target,
                  "epoch": state.get("epoch"), "quota": quota,
                  "sessions_launched": sessions, "updated_unix": time.time()}
        if step >= target:
            report["status"] = "training_complete"
            ledger.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("TRAINING_COMPLETE", json.dumps(report), flush=True)
            return
        # Rate is in the account quota's units, including setup. Keep the
        # default conservative; a measured pair allocation can use a lower rate.
        # The train callback leaves30min inside the server hard timeout.
        hard_seconds = math.floor(min(8.0, (remaining - args.reserve_hours) / args.quota_rate) * 3600)
        if sessions >= args.max_sessions or hard_seconds < 3600:
            report["status"] = "stopped_with_checkpoint_at_budget_reserve"
            ledger.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print("BUDGET_STOP", json.dumps(report), flush=True)
            return
        directory = work / f"run{number:02d}"
        next_kernel = stage_session(owner, number, kernel, hard_seconds / 3600 - .5,
                                    directory, epochs=args.epochs,
                                    model_source=args.model_source or args.start_kernel)
        try:
            existing = cli("kernels", "status", next_kernel)
        except RuntimeError as exc:
            # The official SDK rewrites a missing kernel's 403/404 into this
            # generic permission message. The same owner's source and quota
            # have already authenticated successfully above.
            if not any(code in str(exc) for code in (
                    "404", "403", "not found", "Not Found", "Permission 'kernels.get' was denied")):
                raise
        else:
            raise RuntimeError("Resume destination already exists; refusing duplicate launch: " + existing)
        report.update(status="launching_resume", next_kernel=next_kernel,
                      hard_timeout_seconds=hard_seconds, quota_rate=args.quota_rate)
        ledger.write_text(json.dumps(report, indent=2), encoding="utf-8")
        pushed = cli("kernels", "push", "-p", directory, "--accelerator", "NvidiaTeslaT4",
                     "--timeout", hard_seconds)
        if "successfully pushed" not in pushed.lower() or "invalid" in pushed.lower():
            raise RuntimeError("Kaggle did not accept the resume session: " + pushed)
        print(pushed.strip(), flush=True)
        kernel, number, sessions = next_kernel, number + 1, sessions + 1
        report.update(status="running_resume", kernel=kernel, sessions_launched=sessions)
        ledger.write_text(json.dumps(report, indent=2), encoding="utf-8")
        unchanged = None
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
