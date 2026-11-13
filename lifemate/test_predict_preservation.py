import argparse
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch
from lifemate.predict import predict


class PredictionPreservationTests(unittest.TestCase):
    def test_model_failure_preserves_call_log_and_resume_never_replays_saved_id(self):
        catalog = {'apps': [
            {'id': 'x', 'tools': [{'name': 'x.read', 'kind': 'read',
                'parameters': {'type': 'object', 'properties': {}}}]},
            {'id': 'sys', 'tools': [{'name': 'sys.ask_missing_info', 'kind': 'meta',
                'parameters': {'type': 'object', 'properties': {}}}]}]}
        class Env:
            def __init__(self): self.calls = []
            def validate(self, name, args): return {'ok': True}
            def call(self, name, args):
                self.calls.append({'name': name, 'arguments': args})
                return {'ok': True}
            def get_tool_calls(self): return self.calls.copy()
            def get_state_hash(self): return 'fixture-hash'
        class Policy:
            remaining = 1024
            metrics = []
            count = 0
            def __call__(self, *args):
                self.count += 1
                if self.count == 1: return {'op': 'call', 'name': 'x.read', 'arguments': {}}
                raise RuntimeError('fixture GPU failure')
        made = []
        def factory(*args, **kwargs):
            env = Env(); made.append(env); return env
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); (root/'public_test').mkdir()
            args = argparse.Namespace(root=root, split='public_test', asr_cache=root/'asr.json',
                asr_seconds=root/'seconds.json', exports=root/'exports.json',
                model=root/'model', adapter=root/'adapter', limit=0, ids_file=None,
                shard_index=0, num_shards=1, resume_output=True, seconds=26,
                output=root/'result.jsonl')
            item = {'id': 'p', 'audio': 'p.wav', 'context': {'installed_apps': {'x': {}}}, 'history': []}
            def read(path):
                return {'asr.json': {'p.wav': 'fixture'}, 'seconds.json': {'p.wav': .01},
                        'exports.json': {}}.get(path.name, catalog)
            policy = Policy()
            with patch.dict('sys.modules', {'zaic_tools': types.SimpleNamespace(ToolEnv=factory)}), \
                 patch('lifemate.predict.read_json', side_effect=read), \
                 patch('lifemate.predict.load_items', return_value=[item]), \
                 patch('lifemate.predict.LocalPolicy', return_value=policy) as loader:
                with self.assertRaisesRegex(RuntimeError, 'after preserving'):
                    predict(args)
                row = json.loads(args.output.read_text())
                self.assertEqual(row['tool_calls'], [{'name': 'x.read', 'arguments': {}}])
                self.assertEqual(row['state_hash'], 'fixture-hash')
                diagnostic = json.loads(args.output.with_suffix('.diagnostics.jsonl').read_text())
                self.assertEqual(diagnostic['stop_reason'], 'inference_error')
                predict(args)
                self.assertEqual(len(made), 1)
                self.assertEqual(loader.call_count, 1)
