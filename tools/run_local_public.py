"""Finish the authorized local public run using the trained adapter, no training."""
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
    parser.add_argument('--image', default='zac2026-lifemate:v2')
    args = parser.parse_args()
    work = ROOT/'runs/local-inference'
    work.mkdir(parents=True, exist_ok=True)
    docker = ['docker', '--config', str(ROOT/'.publish/docker-config')]
    items = load_items(args.data_root, 'public_test')
    expected = [item['id'] for item in items]
    audio = {str(item['audio']) for item in items}
    audio.update(str(turn['audio']) for item in items for turn in item.get('history', [])
                 if turn.get('role') == 'user' and turn.get('audio'))
    with controller_lock(work/'local-run.lock'):
        deadline = time.monotonic()+3600
        while True:
            inspect = subprocess.run([*docker, 'inspect', '--format', '{{.State.Running}}',
                'lifemate-local-asr-01'], capture_output=True, text=True, timeout=30)
            active = inspect.returncode == 0 and inspect.stdout.strip() == 'true'
            complete = False
            try:
                cache = json.loads((work/'asr/public_test_asr.json').read_text(encoding='utf-8'))
                timings = json.loads((work/'asr/public_test_asr_seconds.json').read_text(encoding='utf-8'))
                complete = audio <= set(cache) and audio <= set(timings)
            except (FileNotFoundError, json.JSONDecodeError): pass
            if not active:
                if not complete: raise RuntimeError('Local ASR stopped without a complete audio cache')
                break
            if time.monotonic() >= deadline: raise TimeoutError('Local ASR wait exceeded1h')
            time.sleep(15)
        print('ASR_CACHE_VERIFIED', len(audio), 'audio; ASR GPU process exited', flush=True)
        command = [*docker, 'run', '--rm', '--name', 'lifemate-local-predict-01',
            '--gpus', 'device=0', '--network', 'none',
            '--mount', f'type=bind,source={args.data_root.resolve()},target=/data,readonly',
            '--mount', f'type=bind,source={work},target=/work',
            '--mount', f'type=bind,source={ROOT/"lifemate"},target=/code/lifemate,readonly',
            args.image, '/bin/bash', '/work/run_predict.sh']
        with (work/'predict.log').open('w', encoding='utf-8') as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=6*3600)
        source = work/'result/submission.local.jsonl'
        report = validate(source, expected)
        diagnostic = source.with_suffix('.diagnostics.jsonl')
        rows = [json.loads(line) for line in diagnostic.read_text(encoding='utf-8').splitlines()]
        report.update(execution='local RTX3070, SDPA, checkpoint267',
            stop_reasons=dict(Counter(row['stop_reason'] for row in rows)),
            computed_samples_over30s=sum(row['compute_seconds_including_cached_asr'] > 30 for row in rows),
            latency_hardware='RTX3070 with cached ASR accounting; not RTX5090 benchmark')
        output = ROOT/'output/submission/local'
        output.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, output/'submission.jsonl')
        shutil.copyfile(diagnostic, output/'submission.diagnostics.jsonl')
        (output/'submission-validation.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        print('LOCAL_PUBLIC_FILE_READY', json.dumps(report), flush=True)


if __name__ == '__main__': main()
