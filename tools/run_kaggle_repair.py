"""Bounded Kaggle-only repair: evaluate TRAIN holdout, train, evaluate again.

No public labels or public predictions. Resume from original adapter weights
with a fresh optimizer, never a checkpoint trained on a different data view.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from kaggle_pipeline import prior_outputs, preflight_lengths
from lifemate.data import find_data_root
from tools.prepare_holdout_eval import prepare


def main():
    if not Path('/kaggle/working').is_dir():
        raise RuntimeError('This runner is for Kaggle only; local training is disabled')
    started = time.monotonic()
    work = Path('/kaggle/working/repair')
    work.mkdir(parents=True, exist_ok=True)
    try:
        data = find_data_root(Path('/kaggle/input'))
    except ValueError:
        from tools.materialize_data import materialize
        archives = list(Path('/kaggle/input').glob('**/lifemate-data.zip'))
        if len(archives) != 1:
            raise RuntimeError('Attach exactly one LifeMate data archive')
        data = find_data_root(materialize(archives[0], Path('/kaggle/working/lifemate_input')))
    model, cache, checkpoint = prior_outputs('/kaggle/input', 'Qwen3-4B-Instruct-2507')
    if not model or not cache or not checkpoint or checkpoint.name != 'checkpoint-267':
        raise RuntimeError(f'Expected base model, train ASR, checkpoint267: {model}, {cache}, {checkpoint}')
    os.environ.update(PYTHONHASHSEED='42', PYTHONUNBUFFERED='1', USE_TF='0', USE_FLAX='0',
                      CUBLAS_WORKSPACE_CONFIG=':4096:8', TOKENIZERS_PARALLELISM='false')
    asr = cache/'train_asr.json'
    prepared = work/'prepared'
    evaluation = work/'evaluation'

    def run(name, command, *, gpus='0', seconds=3600):
        print('REPAIR_START', name, flush=True)
        environment = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpus}
        with (work/f'{name}.log').open('w', encoding='utf-8') as logfile:
            process = subprocess.Popen([str(arg) for arg in command], cwd=ROOT,
                                       env=environment, stdout=subprocess.PIPE,
                                       stderr=subprocess.STDOUT, text=True, bufsize=1)
            # A child watchdog enforces the bound even if stdout is silent.
            import threading
            timer = threading.Timer(seconds, process.kill)
            timer.daemon = True
            timer.start()
            try:
                for line in process.stdout:
                    logfile.write(line)
                    logfile.flush()
                    print(line, end='', flush=True)
                if process.wait() != 0:
                    raise RuntimeError(f'{name} failed; see {logfile.name}')
            finally:
                timer.cancel()
                if process.poll() is None:
                    process.kill()
                    process.wait()
        print('REPAIR_COMPLETE', name, flush=True)

    run('prepare', [sys.executable, '-m', 'lifemate.prepare_data', '--root', data,
                    '--output', prepared, '--asr-cache', asr])
    preflight_lengths(prepared, model, 6144)
    prepare(data, evaluation, 64)
    exports = prepared/'result_exports.json'

    def evaluate(name, adapter):
        run(name, [sys.executable, ROOT/'tools/evaluate_train_agent.py',
                   '--root', data, '--ids-file', evaluation/'diagnostic_ids.json',
                   '--model', model, '--adapter', adapter, '--exports', exports,
                   '--output', work/name, '--asr-cache', asr], seconds=5400)
        return json.loads((work/name/'report.json').read_text())

    baseline = evaluate('baseline-asr', checkpoint)
    candidate = work/'adapter'
    run('train', [sys.executable, '-m', 'torch.distributed.run', '--standalone',
        '--nproc_per_node=2', '-m', 'lifemate.train_lora', '--model', model,
        '--initial-adapter', checkpoint, '--train', prepared/'train_steps.jsonl',
        '--valid', prepared/'valid_steps.jsonl', '--output', candidate,
        '--backend', 'peft', '--profile', '16gb', '--seq-length', '6144',
        '--max-steps', '-1', '--epochs', '1', '--grad-accum', '8',
        '--learning-rate', '0.00002', '--attention', 'xformers', '--optim', 'adamw_8bit',
        '--stop-after-step', '75', '--save-steps', '25', '--logging-steps', '1',
        '--eval-steps', '100', '--time-budget-hours', '4'], gpus='0,1', seconds=16200)
    state = json.loads((candidate/'trainer_state.json').read_text())
    if state['global_step'] <= 0:
        raise RuntimeError('No training progress; do not select candidate')
    repaired = evaluate('candidate-asr', candidate)
    result = {'baseline_checkpoint': 267, 'repair_steps': state['global_step'],
              'baseline': baseline, 'candidate': repaired,
              'same_corrected_exports_both_conditions': True,
              'no_public_labels_used': True, 'official_score': None,
              'elapsed_hours': (time.monotonic()-started)/3600}
    (work/'comparison.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print('REPAIR_COMPARISON', json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
