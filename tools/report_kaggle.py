"""Summarize recorded metrics; never turn training loss into an accuracy score."""
import argparse
import json
from pathlib import Path


def summarize(paths):
    records = []
    for path in paths:
        body = path.read_text(encoding="utf-8", errors="replace")
        if body.lstrip().startswith("["):
            body = "\n".join(e.get("data", "") for e in json.loads(body))
        for line in body.splitlines():
            if line.startswith("LIVE_METRICS "):
                row = json.loads(line[len("LIVE_METRICS "):])
                records.append({**row, "source_log": str(path)})
    train = sorted((r for r in records if "loss" in r), key=lambda r: r["unix_time"])
    if not train:
        raise ValueError("No recorded training metric; progress is unverified")
    latest = train[-1]
    evaluations = sorted((r for r in records if "eval_loss" in r), key=lambda r: r["unix_time"])
    unique = {r["step"]: r for r in train if r["source_log"] == latest["source_log"]}
    recent = sorted(unique.values(), key=lambda r: r["step"])[-10:]
    seconds = ((recent[-1]["unix_time"]-recent[0]["unix_time"])
               / (recent[-1]["step"]-recent[0]["step"])) if len(recent) > 1 else None
    eval_events = {r["unix_time"]: r for r in evaluations
                   if r["source_log"] == latest["source_log"]
                   and recent[0]["unix_time"] < r["unix_time"] <= latest["unix_time"]}
    eval_seconds = sum(r.get("eval_runtime", 0) for r in eval_events.values())
    training_seconds = ((latest["unix_time"]-recent[0]["unix_time"]-eval_seconds)
                        / (latest["step"]-recent[0]["step"])) if len(recent) > 1 else None
    return {"latest_training": latest,
            "progress_percent": 100*latest["step"]/latest["max_steps"],
            "latest_validation": evaluations[-1] if evaluations else None,
            "recent_seconds_per_step_including_intervening_eval_and_save": seconds,
            "recent_training_seconds_per_step_excluding_recorded_eval": training_seconds,
            "remaining_training_hours_at_recent_rate":
                training_seconds*(latest["max_steps"]-latest["step"])/3600 if training_seconds else None,
            "note": "Training ETA excludes future evaluation/setup; remote liveness and final checkpoints require separate verification."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summarize(args.logs)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
