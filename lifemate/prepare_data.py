"""Convert organizer TRAIN labels into causal next-action SFT rows."""
from __future__ import annotations

import argparse
import copy
import json
import hashlib
from collections import Counter, defaultdict
from pathlib import Path

from .data import (catalog_path, gold_trace, latest_train_text, load_items,
                   make_messages, partition, read_json, step_rows, visible_history)
from .reference_controller import ASK, compact_catalog, referenced_values, select_tools


def id_paths(value, prefix=""):
    if isinstance(value, dict):
        for key, child in value.items():
            path = f"{prefix}.{key}" if prefix else key
            if (key == "id" or key.endswith("_id")) and isinstance(child, (str, int)):
                yield path, child
            yield from id_paths(child, path)
    elif isinstance(value, list):
        for child in value:
            yield from id_paths(child, f"{prefix}.*" if prefix else "*")


def learn_exports(items, catalog):
    """Derive provenance paths from TRAIN read results and later gold ID uses."""
    votes = defaultdict(Counter)
    all_specs = {t["name"]: t for app in catalog["apps"] for t in app["tools"]}
    for item in items:
        history = []
        for turn in item.get('history', []):
            if turn.get('role') != 'assistant':
                continue
            for call, result in zip(turn.get('tool_calls', []), turn.get('tool_results', [])):
                name = call.get('name')
                if name not in all_specs:
                    continue
                if isinstance(result, dict) and 'result' in result and 'ok' not in result:
                    result = result['result']
                if not isinstance(result, dict) or not result.get('ok', False):
                    continue
                arguments = call.get('arguments', {})
                if isinstance(arguments, str):
                    arguments = json.loads(arguments)
                history.append((name, arguments, result))
        # Earlier successful tool results are visible input, including objects
        # created in earlier turns. Learn their ID paths using TRAIN evidence.
        trace = history + gold_trace(item)
        for index, (name, _, result) in enumerate(trace):
            if all_specs[name]["kind"] not in {"read", "write"}:
                continue
            paths = list(id_paths(result))
            for later_name, args, _ in trace[index+1:]:
                for namespace, reference in referenced_values(all_specs[later_name]["parameters"], args):
                    for path, candidate in paths:
                        if reference == candidate:
                            votes[(name, namespace)][path] += 1
    exports = defaultdict(dict)
    for (name, namespace), paths in votes.items():
        # One stable path per tool/namespace. Report alternatives for review.
        exports[name][namespace] = paths.most_common(1)[0][0]
    return dict(exports), {f"{name}|{ns}": dict(paths) for (name, ns), paths in votes.items()}


def prepare(root, output, asr_cache=None):
    items = load_items(root, "train")  # public_test labels are never training input.
    train, valid = partition(items)
    catalog = read_json(catalog_path(root, "train"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    transcripts = read_json(asr_cache) if asr_cache else {}
    stats = {}
    for name, subset in (("train", train), ("valid", valid)):
        count = 0
        asr_views = 0
        with (output / f"{name}_steps.jsonl").open("w", encoding="utf-8") as handle:
            for index, item in enumerate(subset):
                tools = select_tools(catalog, item["context"])
                clean = latest_train_text(item)
                history = visible_history(item)
                views = [clean]
                noisy = transcripts.get(str(item["audio"]))
                if noisy:
                    # Bounded 50/50 clean/ASR mixture, not an unbounded doubling
                    # of training tokens under the 30h Kaggle budget.
                    if hashlib.sha256(("asr42:"+item["id"]).encode()).digest()[0] < 128:
                        views = [noisy]
                        history = visible_history(item, transcripts)
                        asr_views += 1
                for text in views:
                    for row in step_rows(item, tools, text, history):
                        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                        count += 1
                # No installed apps => every action in a positive request is out of scope.
                if name == "train" and index % 4 == 0 and any(n != ASK for n, _, _ in gold_trace(item)):
                    context = copy.deepcopy(item["context"])
                    context["installed_apps"] = {}
                    only_meta = {ASK: tools[ASK]}
                    row = {"messages": make_messages({"context": context, "history": history,
                           "transcript": clean, "catalog": compact_catalog(only_meta, prompt=True),
                           "observations": []}), "target": {"op": "done"}}
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                    count += 1
        stats[name] = {"episodes": len(subset), "rows": count,
                       "asr_view_episodes": asr_views,
                       "ids": [item["id"] for item in subset]}
    exports, evidence = learn_exports(train, catalog)
    (output / "result_exports.json").write_text(json.dumps(exports, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "export_evidence.json").write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print({key: {k: v for k, v in value.items() if k != "ids"} for key, value in stats.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asr-cache", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.output, args.asr_cache)
