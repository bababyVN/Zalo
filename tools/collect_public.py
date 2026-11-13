"""Bounded collector for the one authorized public Kaggle run; no GPU launch."""
import argparse
from collections import Counter
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from lifemate.data import load_items
from tools.validate_submission import validate
from tools.run_kaggle_budget import controller_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    kernel = 'huyle234/lifemate-qwen3-public-submit-01'
    destination = ROOT/'.publish/public-result'
    destination.mkdir(parents=True, exist_ok=True)
    def cli(*command):
        result = subprocess.run([sys.executable, str(ROOT/'tools/kaggle_cli.py'), *command],
            text=True, encoding='utf-8', capture_output=True, timeout=120)
        if result.returncode: raise RuntimeError((result.stdout+result.stderr)[-1500:])
        return result.stdout
    with controller_lock(destination/'collector.lock'):
        deadline = time.monotonic()+3*3600
        while time.monotonic() < deadline:
            status = cli('kernels', 'status', kernel)
            if 'COMPLETE' in status.upper(): break
            if any(word in status.upper() for word in ('ERROR', 'CANCEL', 'FAILED', 'TIMEOUT')):
                raise RuntimeError('Public kernel did not complete: '+status)
            time.sleep(45)
        else: raise TimeoutError('Collector stopped after3h; no partial file delivered')
        cli('kernels', 'output', kernel, '-p', str(destination), '--file-pattern',
            r'(submission\.jsonl|submission\.diagnostics\.jsonl)$', '-q')
        files = list(destination.rglob('submission.jsonl'))
        if len(files) != 1: raise RuntimeError('Expected exactly one merged submission')
        source = files[0]
        report = validate(source, [i['id'] for i in load_items(args.data_root, 'public_test')])
        diagnostic = source.with_suffix('.diagnostics.jsonl')
        if diagnostic.is_file():
            rows = [json.loads(line) for line in diagnostic.read_text(encoding='utf-8').splitlines()]
            report['stop_reasons'] = dict(Counter(row['stop_reason'] for row in rows))
        output = ROOT/'output/submission'
        output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output/'submission.jsonl')
        if diagnostic.is_file(): shutil.copyfile(diagnostic, output/'submission.diagnostics.jsonl')
        (output/'submission-validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('PUBLIC_FILE_READY', json.dumps(report), flush=True)


if __name__ == '__main__': main()
