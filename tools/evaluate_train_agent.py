"""TRAIN-ONLY assessor. Never import this module from public/private inference.

get_state() is used ONLY by the train assessor before the policy, as permitted
for train debugging. Its result and gold labels are never exposed to the agent.
Each calibration/evaluation sample gets one ToolEnv; no reset or replay.
"""
import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from lifemate.data import load_items, partition, read_json, catalog_path, gold_trace, latest_train_text, visible_history
from lifemate.reference_controller import Controller, Limits, select_tools, canonical
from lifemate.predict import LocalPolicy, basic_ask_audit


def expected_train_hash(env, label, hash_function):
    expected = copy.deepcopy(env.get_state())  # TRAIN ASSESSOR ONLY, not policy input.
    for app, state in label['final_state'].items():
        expected[app] = copy.deepcopy(state)
    return hash_function(expected)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--ids-file', type=Path, required=True)
    parser.add_argument('--model', type=Path, default=Path('/models/llm'))
    parser.add_argument('--adapter', type=Path, default=Path('/models/adapter'))
    parser.add_argument('--exports', type=Path, default=Path('/models/result_exports.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--sanity-only', action='store_true')
    parser.add_argument('--base-only', action='store_true', help='Train-holdout diagnostic: omit LoRA adapter')
    parser.add_argument('--asr-cache', type=Path, help='TRAIN-only frozen ASR text for realistic-input diagnostics')
    args = parser.parse_args()
    sys.path.insert(0, str(args.root/'train'))
    from zaic_tools import ToolEnv
    from zaic_tools.utils import state_hash
    train, valid = partition(load_items(args.root, 'train'))
    requested = read_json(args.ids_file)
    if (not isinstance(requested, list) or not requested or len(requested) != len(set(requested))
            or not set(requested) <= {item['id'] for item in valid}):
        raise ValueError('Evaluation requires unique existing holdout IDs')
    items = [item for item in valid if item['id'] in set(requested)]
    # Disjoint training samples calibrate the hash formula, not policy accuracy.
    sanity = []
    for raw in [item for item in train if gold_trace(item)][:8]:
        env = ToolEnv('train', raw['id'], root=args.root)
        expected = expected_train_hash(env, raw['label'], state_hash)
        for name, arguments, _ in gold_trace(raw): env.call(name, arguments)
        sanity.append(env.get_state_hash() == expected)
    if len(sanity) != 8 or not all(sanity):
        raise RuntimeError(f'Train assessor calibration failed: {sum(sanity)}/{len(sanity)}')
    print('TRAIN_HASH_ASSESSOR_SANITY 8/8; disjoint calibration samples; no model decisions', flush=True)
    if args.sanity_only: return
    catalog = read_json(catalog_path(args.root, 'train'))
    exports = read_json(args.exports)
    transcripts = read_json(args.asr_cache) if args.asr_cache else None
    policy = LocalPolicy(str(args.model), None if args.base_only else str(args.adapter))
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    with (args.output/'episodes.jsonl').open('w', encoding='utf-8') as output:
        for index, raw in enumerate(items):
            item = {key: copy.deepcopy(raw[key]) for key in ('id', 'audio', 'context', 'history')}
            item['history'] = visible_history(raw, transcripts)
            transcript = transcripts[str(raw['audio'])] if transcripts is not None else latest_train_text(raw)
            tools = select_tools(catalog, item['context'])
            env = ToolEnv('train', item['id'], root=args.root)  # ONE per holdout episode.
            expected = expected_train_hash(env, raw['label'], state_hash)  # Scorer, not agent.
            controller = Controller(tools, result_exports=exports, ask_audit=basic_ask_audit(tools), limits=Limits(seconds=26))
            policy.remaining, policy.metrics = 1024, []
            started = time.monotonic()
            result = controller.run(env, item, transcript, policy)
            gold = [{'name': name, 'arguments': arguments} for name, arguments, _ in gold_trace(raw)]
            row = {'id': item['id'], 'state_hash_match': result['state_hash'] == expected,
                'strict_trace_match': canonical(result['tool_calls']) == canonical(gold),
                'tool_name_sequence_match': [c['name'] for c in result['tool_calls']] == [c['name'] for c in gold],
                'stop_reason': result['stop_reason'], 'seconds': time.monotonic()-started,
                'predicted_calls': result['tool_calls'], 'gold_calls': gold, 'policy_steps': policy.metrics}
            rows.append(row)
            output.write(json.dumps(row, ensure_ascii=False)+'\n'); output.flush()
            print('HOLDOUT', index+1, '/', len(items), item['id'], 'state_match', row['state_hash_match'], result['stop_reason'], flush=True)
    condition = 'Frozen train ASR transcript/history' if transcripts is not None else 'Gold transcript and history'
    report = {'episodes': len(rows), 'condition': condition+'; no ASR time; diagnostic only, not submission',
        'model_condition': 'base_only' if args.base_only else 'checkpoint267_adapter',
        'calibration': '8/8 disjoint train episodes',
        'state_hash_matches': sum(r['state_hash_match'] for r in rows),
        'strict_trace_matches': sum(r['strict_trace_match'] for r in rows),
        'tool_name_sequence_matches': sum(r['tool_name_sequence_match'] for r in rows),
        'stop_reasons': dict(Counter(r['stop_reason'] for r in rows)), 'official_score': None}
    (args.output/'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print('HOLDOUT_REPORT', json.dumps(report), flush=True)


if __name__ == '__main__': main()
