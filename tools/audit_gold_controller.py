"""TRAIN-label-only controller audit with a mock, never an official ToolEnv.

A perfect oracle proposes gold calls. This tests whether local guards block
them even with perfect policy decisions. It is NOT a score or state replay.
"""
from collections import Counter
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lifemate.data import catalog_path, load_items, partition, read_json, gold_trace, latest_train_text
from lifemate.reference_controller import Controller, Limits, canonical, select_tools
from lifemate.predict import basic_ask_audit


class TraceMock:
    def __init__(self, trace): self.trace, self.calls = trace, []
    def validate(self, name, arguments): return {'ok': True}  # Isolate our local guards.
    def call(self, name, arguments):
        expected_name, expected_args, result = self.trace[len(self.calls)]
        assert canonical([name, arguments]) == canonical([expected_name, expected_args])
        self.calls.append({'name': name, 'arguments': arguments})
        return result
    def get_tool_calls(self): return self.calls
    def get_state_hash(self): return 'MOCK_NOT_AN_OFFICIAL_STATE_HASH'


def audit(root, exports_path=None):
    catalog = read_json(catalog_path(root, 'train'))
    exports = read_json(exports_path or ROOT/'.publish/final-artifacts/lifemate/prepared/result_exports.json')
    train, valid = partition(load_items(root, 'train'))
    output = {}
    for split, items in [('train', train), ('holdout', valid)]:
        passed = 0; reasons = Counter(); tools_blocked = Counter(); examples = []
        for item in items:
            trace = gold_trace(item)
            env = TraceMock(trace)
            tools = select_tools(catalog, item['context'])
            rejection = []
            def oracle(view, schema, deadline):
                for observation in view['observations']:
                    if 'local_rejection' in observation: rejection.append(observation['local_rejection'])
                index = len(env.calls)
                if index == len(trace): return {'op': 'done'}
                name, arguments, _ = trace[index]
                return {'op': 'call', 'name': name, 'arguments': arguments}
            result = Controller(tools, result_exports=exports, ask_audit=basic_ask_audit(tools),
                limits=Limits(seconds=3600)).run(env, item, latest_train_text(item), oracle)
            success = len(env.calls) == len(trace)
            passed += success
            if not success:
                name = trace[len(env.calls)][0]
                tools_blocked[name] += 1
                reason = str(rejection[-1]) if rejection else result['stop_reason']
                reasons[reason] += 1
                if len(examples) < 12:
                    examples.append({'id': item['id'], 'blocked_tool': name,
                        'executed_gold_calls': len(env.calls), 'expected_gold_calls': len(trace),
                        'reason': reason})
        output[split] = {'episodes': len(items), 'perfect_policy_trace_fully_permitted': passed,
            'blocked_episodes': len(items)-passed, 'reasons': dict(reasons.most_common()),
            'blocked_tools': dict(tools_blocked.most_common()), 'examples': examples}
    output['scope'] = 'Train labels and holdout only; mock environment, no app states, no model, not official score'
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exports', type=Path)
    parser.add_argument('--output', type=Path, default=ROOT/'runs/local-inference/gold-controller-audit.json')
    args = parser.parse_args()
    report = audit(Path(r'C:\Users\Admin\Downloads\train+public_test'), args.exports)
    path = args.output
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    for split in ('train', 'holdout'):
        row = report[split]
        print(json.dumps({'split': split, 'episodes': row['episodes'], 'permitted': row['perfect_policy_trace_fully_permitted'],
            'blocked': row['blocked_episodes'], 'top_reasons': list(row['reasons'].items())[:8]}, ensure_ascii=False))
