import json
from pathlib import Path
import tempfile
import unittest
from lifemate.offline_infer import OfflineEngine, resolve_layout


def catalog():
    return {'apps': [{'id': 'sys', 'tools': [{'name': 'sys.ask_missing_info',
        'kind': 'meta', 'parameters': {'type': 'object', 'properties': {
            'tool_name': {'type': 'string'}, 'params': {'type': 'array', 'items': {'type': 'string'}}},
            'required': ['tool_name', 'params']}}]}]}


class OfflineInferenceTests(unittest.TestCase):
    def test_mount_layout_uses_metadata_and_rejects_ambiguity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/'private_test').mkdir()
            (root/'private_test/private_test.jsonl').write_text('')
            self.assertEqual(resolve_layout(root), (root.resolve(), 'private_test'))
            (root/'public_test').mkdir()
            (root/'public_test/public_test.jsonl').write_text('')
            with self.assertRaises(ValueError):
                resolve_layout(root)
            self.assertEqual(resolve_layout(root, 'private_test'), (root.resolve(), 'private_test'))

    def test_sample_uses_one_env_strips_labels_and_records_integer_milliseconds(self):
        engine = OfflineEngine.__new__(OfflineEngine)
        engine.root, engine.split, engine.seconds = Path('/data'), 'private_test', 26
        engine.catalog, engine.exports = catalog(), {}
        made, seen = [], []
        class Env:
            def get_tool_calls(self): return []
            def get_state_hash(self): return 'example-hash'
        def factory(*args, **kwargs):
            made.append((args, kwargs)); return Env()
        class Policy:
            remaining = 1024
            def __call__(self, view, schema, deadline):
                seen.append(view)
                return {'op': 'done'}
        engine.env_factory, engine.policy = factory, Policy()
        engine.transcribe = lambda root, split, path: 'test transcript'
        item = {'id': 'p', 'audio': 'audio/p/p.wav', 'context': {'installed_apps': {}},
                'history': [], 'label': {'secret': 'NEVER EXPOSE'}, 'audio_text': 'NEVER EXPOSE'}
        row, diagnostic = engine.infer(item)
        self.assertEqual(len(made), 1)
        self.assertEqual(set(row), {'id', 'tool_calls', 'state_hash', 'time'})
        self.assertIsInstance(row['time'], int)
        self.assertNotIn('NEVER EXPOSE', json.dumps(seen))
        self.assertEqual(row['state_hash'], 'example-hash')

    def test_asr_timeout_keeps_original_single_env_and_makes_no_policy_call(self):
        engine = OfflineEngine.__new__(OfflineEngine)
        engine.root, engine.split, engine.seconds = Path('/data'), 'private_test', 0
        engine.catalog, engine.exports = catalog(), {}
        made = []
        class Env:
            def get_tool_calls(self): return []
            def get_state_hash(self): return 'unchanged-hash'
        def factory(*args, **kwargs): made.append(1); return Env()
        engine.env_factory = factory
        engine.transcribe = lambda *args: self.fail('Expired sample started ASR')
        item = {'id': 'p', 'audio': 'a.wav', 'context': {'installed_apps': {}}, 'history': []}
        row, diagnostic = engine.infer(item)
        self.assertEqual(len(made), 1)
        self.assertEqual(diagnostic['stop_reason'], 'deadline_during_asr')
        self.assertEqual(row['tool_calls'], [])
