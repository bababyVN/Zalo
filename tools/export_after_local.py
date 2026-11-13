"""Finite post-run export: give local JSONL priority over CPU-heavy packaging."""
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_kaggle_budget import controller_lock


def main():
    work = ROOT/'runs/local-inference'
    with controller_lock(work/'export-after-local.lock'):
        deadline = time.monotonic()+6*3600
        path = ROOT/'output/submission/local/submission-validation.json'
        while time.monotonic() < deadline:
            try:
                report = json.loads(path.read_text(encoding='utf-8'))
                if report.get('complete') and report.get('rows') == 634: break
            except (FileNotFoundError, json.JSONDecodeError): pass
            log = (work/'controller.log').read_text(encoding='utf-8', errors='replace')
            if 'Traceback (most recent call last)' in log:
                raise RuntimeError('Local prediction failed; no replacement archive exported')
            time.sleep(30)
        else: raise TimeoutError('No complete local JSONL after6h')
        print('LOCAL_JSONL_VERIFIED_START_V2_EXPORT', flush=True)
        subprocess.run([sys.executable, str(ROOT/'tools/export_docker.py'),
            '--image', 'zac2026-lifemate:v2', '--config', str(ROOT/'.publish/docker-config'),
            '--output', str(ROOT/'output/submission'),
            '--archive-name', 'zac2026_lifemate_v2.tar.gz'], check=True)


if __name__ == '__main__': main()
