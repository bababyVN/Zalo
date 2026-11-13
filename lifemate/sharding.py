"""Disjoint inference samples and strict, ordered merging of our output files."""
import json
from pathlib import Path


def completed_ids(path, expected_ids):
    """Strict append-only resume: a malformed/incomplete row is never replayed."""
    path = Path(path)
    if not path.is_file():
        return set()
    expected, done = set(expected_ids), set()
    with path.open(encoding='utf-8') as source:
        for line in source:
            row = json.loads(line)
            if (set(row) != {'id', 'tool_calls', 'state_hash'} or row['id'] not in expected
                    or row['id'] in done or not isinstance(row['tool_calls'], list)
                    or not isinstance(row['state_hash'], str) or not row['state_hash']):
                raise ValueError('Invalid existing output; refusing to replay or overwrite it')
            done.add(row['id'])
    return done


def select_items(items, ids=None, limit=0):
    """Validate an explicit episode selection before limiting or sharding."""
    if limit < 0:
        raise ValueError("Prediction limit cannot be negative")
    if ids is not None:
        if not isinstance(ids, list) or not ids or any(not isinstance(i, str) for i in ids):
            raise ValueError("Episode IDs must be a nonempty list of strings")
        wanted = set(ids)
        if len(wanted) != len(ids):
            raise ValueError("Duplicate requested episode ID")
        items = [item for item in items if item["id"] in wanted]
        if {item["id"] for item in items} != wanted:
            raise ValueError("Unknown requested episode ID")
    return items[:limit] if limit else items


def shard_items(items, index=0, count=1):
    if count not in (1, 2) or not 0 <= index < count:
        raise ValueError("Use one or two disjoint inference shards")
    return items[index::count]


def merge_jsonl(paths, expected_ids, output, *, submission=True):
    expected_ids = list(expected_ids)
    if len(set(expected_ids)) != len(expected_ids):
        raise ValueError("Expected IDs must be unique")
    expected = set(expected_ids)
    records = {}
    for path in paths:
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                identifier = row["id"]
                if identifier not in expected or identifier in records:
                    raise ValueError("Unexpected or duplicate inference ID")
                if submission:
                    if (set(row) != {"id", "tool_calls", "state_hash"}
                            or not isinstance(row["tool_calls"], list)
                            or not isinstance(row["state_hash"], str) or not row["state_hash"]):
                        raise ValueError("Malformed submission record")
                records[identifier] = row
    if set(records) != expected:
        raise ValueError("Missing inference IDs; refusing a partial merged result")
    output = Path(output)
    temporary = output.with_name(output.name + ".partial")
    with temporary.open("w", encoding="utf-8") as handle:
        for identifier in expected_ids:
            handle.write(json.dumps(records[identifier], ensure_ascii=False) + "\n")
    temporary.replace(output)
