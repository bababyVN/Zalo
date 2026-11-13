"""One bounded local repair experiment, selected only with TRAIN holdout."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.run_kaggle_budget import controller_lock


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    args = parser.parse_args()
    work = ROOT/'runs/local-inference'
    docker = ['docker', '--config', str(ROOT/'.publish/docker-config')]
    mounts = ['--mount', f'type=bind,source={args.data_root.resolve()},target=/data,readonly',
        '--mount', f'type=bind,source={work},target=/work',
        '--mount', f'type=bind,source={ROOT/"lifemate"},target=/code/lifemate,readonly',
        '--mount', f'type=bind,source={ROOT/"tools"},target=/code/tools,readonly']
    def run(name, command, logfile, hours):
        print('START', name, flush=True)
        with (work/logfile).open('w', encoding='utf-8') as output:
            subprocess.run([*docker, 'run', '--rm', '--name', name, '--gpus', 'device=0',
                '--network', 'none', *mounts, 'zac2026-lifemate:v2', *command],
                stdout=output, stderr=subprocess.STDOUT, check=True, timeout=hours*3600)
        print('COMPLETE', name, flush=True)
    def evaluate(name, output, adapter, exports, noisy):
        command = ['/bin/bash', '/work/holdout-audit/run_eval_condition.sh',
            '--output', '/work/'+output, '--adapter', adapter, '--exports', exports]
        if noisy: command += ['--asr-cache', '/code/training_code/data/train_asr.json']
        run(name, command, output+'.log', 1)
    with controller_lock(work/'repair-pilot.lock'):
        target = work/'repair-adapter-pilot'
        if target.exists():
            raise FileExistsError('Pilot output already exists; review before a new training attempt')
        evaluate('lifemate-baseline-asr-01', 'holdout-audit/baseline-asr',
            '/models/adapter', '/models/result_exports.json', True)
        run('lifemate-repair-pilot-01', ['/bin/bash', '/work/run_repair_pilot.sh'], 'repair-pilot-train.log', 4)
        state = json.loads((target/'trainer_state.json').read_text(encoding='utf-8'))
        if state['global_step'] != 25: raise RuntimeError('Pilot did not save the required25steps')
        evaluate('lifemate-repair-clean-01', 'holdout-audit/repair-clean',
            '/work/repair-adapter-pilot', '/work/repair-prepared/result_exports.json', False)
        evaluate('lifemate-repair-asr-01', 'holdout-audit/repair-asr',
            '/work/repair-adapter-pilot', '/work/repair-prepared/result_exports.json', True)
        reports = {}
        for name, folder in [('baseline_clean', 'clean'), ('baseline_asr', 'baseline-asr'),
                             ('repair_clean', 'repair-clean'), ('repair_asr', 'repair-asr')]:
            reports[name] = json.loads((work/'holdout-audit'/folder/'report.json').read_text(encoding='utf-8'))
        result = {'training_phase_steps': 25, 'baseline_checkpoint': 267,
            'no_public_labels_used': True, 'reports': reports, 'official_score': None,
            'new_public_predictions_generated': False}
        (work/'repair-pilot-comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
        print('PILOT_FINISHED', json.dumps(result), flush=True)


if __name__ == '__main__': main()
