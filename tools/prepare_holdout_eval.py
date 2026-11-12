"""Prepare episode-level evaluation IDs from the existing TRAIN-only holdout.

No public labels, app state files, ToolEnv instances or model execution.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.data import catalog_path, load_items, partition, read_json
from lifemate.reference_controller import ASK


def prepare(root, output, limit=64):
    train, valid = partition(load_items(root, "train"))
    train_ids = {item["id"] for item in train}
    assert not train_ids.intersection(item["id"] for item in valid)
    catalog = read_json(catalog_path(root, "train"))
    kinds = {tool["name"]: tool["kind"] for app in catalog["apps"] for tool in app["tools"]}
    groups = defaultdict(list)
    for item in valid:
        names = [call["name"] for call in item["label"]["tool_calls"]]
        counts = Counter(kinds[name] for name in names)
        category = ("clarification" if ASK in names else "out_of_scope" if not names
                    else "multi_action" if counts["write"] >= 2
                    else "read_then_write" if counts["read"] and counts["write"]
                    else "other_action")
        groups[category].append(item["id"])
    if not 1 <= limit <= len(valid):
        raise ValueError("Requested evaluation size exceeds the held-out episode count")
    quotas = {key: int(limit*len(values)/len(valid)) for key, values in groups.items()}
    order = sorted(groups, key=lambda key: (-(limit*len(groups[key])/len(valid)-quotas[key]), key))
    for key in order[:limit-sum(quotas.values())]:
        quotas[key] += 1
    chosen = []
    generator = random.Random(42)
    for key in sorted(groups):
        chosen.extend(generator.sample(sorted(groups[key]), quotas[key]))
    assert len(chosen) == limit and len(set(chosen)) == limit
    output.mkdir(parents=True, exist_ok=True)
    (output/"validation_ids.json").write_text(json.dumps(sorted(item["id"] for item in valid), indent=2), encoding="utf-8")
    (output/"diagnostic_ids.json").write_text(json.dumps(sorted(chosen), indent=2), encoding="utf-8")
    report = {"source": "existing seed42 train/holdout split; no new split",
              "train_episodes": len(train), "holdout_episodes": len(valid),
              "diagnostic_episodes": limit,
              "holdout_categories": {k: len(v) for k, v in sorted(groups.items())},
              "diagnostic_categories": quotas,
              "purpose": "Closed-loop episode evaluation, not teacher-forced decision loss",
              "official_score": None, "target_score": 80,
              "scorer_status": "Official/equivalent scorer must be verified before claiming a score/100"}
    (output/"evaluation-plan.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("build/evaluation"))
    parser.add_argument("--limit", type=int, default=64)
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.output, args.limit), ensure_ascii=False))
