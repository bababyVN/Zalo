"""Check completeness and format only; never replay a ToolEnv or claim score."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.data import load_items
from lifemate.predict import unique_object


def validate(path, expected_ids, timed=False):
    expected_ids = list(expected_ids)
    if not expected_ids or len(set(expected_ids)) != len(expected_ids):
        raise ValueError('Expected IDs must be nonempty and unique')
    records = {}
    counts = Counter()
    fields = {'id', 'tool_calls', 'state_hash'} | ({'time'} if timed else set())
    with Path(path).open(encoding='utf-8') as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                raise ValueError(f'Blank submission line {number}')
            row = json.loads(line, object_pairs_hook=unique_object)
            if set(row) != fields or not isinstance(row['id'], str):
                raise ValueError(f'Unexpected fields or invalid ID at line {number}')
            if row['id'] in records:
                raise ValueError('Duplicate submitted ID')
            if not isinstance(row['state_hash'], str) or not row['state_hash']:
                raise ValueError('Missing final-state hash')
            if not isinstance(row['tool_calls'], list):
                raise ValueError('tool_calls must be an array')
            for call in row['tool_calls']:
                if (not isinstance(call, dict) or set(call) != {'name', 'arguments'}
                        or not isinstance(call['name'], str) or not isinstance(call['arguments'], dict)):
                    raise ValueError('Malformed tool call')
            if timed and (type(row['time']) is not int or row['time'] < 0):
                raise ValueError('time must be nonnegative integer milliseconds')
            records[row['id']] = row
            counts['tool_calls'] += len(row['tool_calls'])
            counts['episodes_without_calls'] += not row['tool_calls']
            if timed: counts['episodes_over30s'] += row['time'] > 30000
    if set(records) != set(expected_ids):
        raise ValueError(f'ID mismatch: missing{len(set(expected_ids)-set(records))}, extra{len(set(records)-set(expected_ids))}')
    return {'rows': len(records), 'complete': True, 'unique_ids': True,
        'input_order_preserved': list(records) == expected_ids, **counts,
        'format': 'docker_with_time' if timed else 'public_three_fields',
        'state_hash_verified_by_replay': False, 'official_score': None}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('submission', type=Path)
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--split', default='public_test')
    parser.add_argument('--timed', action='store_true')
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = validate(args.submission, [i['id'] for i in load_items(args.data_root, args.split)], args.timed)
    if args.report: args.report.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report))
