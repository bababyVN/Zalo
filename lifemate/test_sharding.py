import json
import tempfile
import unittest
from pathlib import Path
from lifemate.sharding import completed_ids, select_items, shard_items, merge_jsonl


class InferenceShardingTests(unittest.TestCase):
    def test_resume_rejects_duplicate_unknown_and_truncated_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'result.jsonl'
            row = {'id': 'a', 'tool_calls': [], 'state_hash': 'saved-hash'}
            self.assertEqual(completed_ids(path, ['a', 'b']), set())
            path.write_text(json.dumps(row)+'\n', encoding='utf-8')
            self.assertEqual(completed_ids(path, ['a', 'b']), {'a'})
            for text in (json.dumps(row)+'\n'+json.dumps(row)+'\n', '{"id":',
                         json.dumps({**row, 'id': 'unknown'})+'\n'):
                path.write_text(text, encoding='utf-8')
                with self.assertRaises(ValueError): completed_ids(path, ['a', 'b'])

    def test_episode_selection_precedes_global_limit_and_shards(self):
        items = [{"id": str(i)} for i in range(12)]
        chosen = select_items(items, ["9", "3", "5", "7"], 3)
        self.assertEqual([i["id"] for i in chosen], ["3", "5", "7"])
        parts = [shard_items(chosen, rank, 2) for rank in range(2)]
        self.assertEqual({i["id"] for part in parts for i in part}, {"3", "5", "7"})
        for ids in (["unknown"], ["3", "3"], [], "3", [3]):
            with self.assertRaises(ValueError):
                select_items(items, ids)
        with self.assertRaises(ValueError):
            select_items(items, limit=-1)

    def test_two_workers_cover634_samples_once(self):
        items = list(range(634))
        left, right = shard_items(items, 0, 2), shard_items(items, 1, 2)
        self.assertFalse(set(left) & set(right))
        self.assertEqual(sorted(left + right), items)
        self.assertEqual(shard_items(items), items)
        with self.assertRaises(ValueError):
            shard_items(items, 2, 2)

    def test_merge_restores_input_order_and_rejects_incomplete_or_duplicate_results(self):
        def row(identifier):
            return {"id": identifier, "tool_calls": [], "state_hash": "example_hash"}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            left, right, output = root/'left.jsonl', root/'right.jsonl', root/'out.jsonl'
            def write(path, values):
                path.write_text(''.join(json.dumps(v)+'\n' for v in values), encoding='utf-8')
            write(left, [row('c'), row('a')]); write(right, [row('b')])
            merge_jsonl([left, right], ['a', 'b', 'c'], output)
            expected = output.read_text(encoding='utf-8')
            self.assertEqual([json.loads(x)['id'] for x in expected.splitlines()], ['a', 'b', 'c'])
            for invalid in ([row('a')], [], [row('unknown')]):
                write(right, invalid)
                with self.assertRaises(ValueError):
                    merge_jsonl([left, right], ['a', 'b', 'c'], output)
                self.assertEqual(output.read_text(encoding='utf-8'), expected)

    def test_diagnostics_merge_preserves_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); source = root/'d.jsonl'; output = root/'all.jsonl'
            row = {"id": "a", "stop_reason": "done", "call_count": 2}
            source.write_text(json.dumps(row)+'\n', encoding='utf-8')
            merge_jsonl([source], ['a'], output, submission=False)
            self.assertEqual(json.loads(output.read_text()), row)
