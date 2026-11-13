import json
from pathlib import Path
import tempfile
import unittest
from tools.validate_submission import validate


class SubmissionContractTests(unittest.TestCase):
    def test_complete_file_and_bad_variants(self):
        row = {'id': 'a', 'tool_calls': [], 'state_hash': 'hash-a'}
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'submission.jsonl'
            def write(rows):
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows), encoding='utf-8')
            write([row])
            report = validate(path, ['a'])
            self.assertTrue(report['complete'])
            self.assertIsNone(report['official_score'])
            for rows in ([], [row, row], [{**row, 'id': 'b'}], [{**row, 'state_hash': ''}],
                         [{**row, 'tool_calls': [{'name': 'x', 'arguments': 'bad'}]}]):
                write(rows)
                with self.assertRaises(ValueError): validate(path, ['a'])

    def test_docker_time_is_integer_milliseconds_and_keeps_public_contract_separate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'submission.jsonl'
            row = {'id': 'a', 'tool_calls': [], 'state_hash': 'hash', 'time': 31000}
            path.write_text(json.dumps(row)+'\n', encoding='utf-8')
            self.assertEqual(validate(path, ['a'], timed=True)['episodes_over30s'], 1)
            with self.assertRaises(ValueError): validate(path, ['a'])
            for value in (True, -1, 1.5):
                path.write_text(json.dumps({**row, 'time': value})+'\n', encoding='utf-8')
                with self.assertRaises(ValueError): validate(path, ['a'], timed=True)
