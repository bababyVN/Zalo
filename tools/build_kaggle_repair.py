"""Package the bounded repair experiment; does not start any GPU work."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.build_kaggle import build


def stage(output, owner='huyle234'):
    output = build(ROOT, output, ['--gpus', '2'], isolated_torch=True)
    script = (output/'run_kaggle.py').read_text(encoding='utf-8')
    script = script[:script.index('sys.path.insert(0, str(target))')]
    script += "subprocess.run([train_python, str(target/'tools/run_kaggle_repair.py')], cwd=target, check=True)\n"
    (output/'run_kaggle.py').write_text(script, encoding='utf-8')
    notebook_path = output/'lifemate_kaggle.ipynb'
    notebook = json.loads(notebook_path.read_text(encoding='utf-8'))
    notebook['cells'][0]['source'] = ['# LifeMate: bounded Kaggle repair\n',
        'TRAIN-only holdout comparison; up to75steps / four hours training.\n']
    notebook['cells'][1]['source'] = script.splitlines(keepends=True)
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding='utf-8')
    metadata = {'id': f'{owner}/lifemate-qwen3-repair-01', 'title': 'Lifemate Qwen3 Repair 01',
        'code_file': 'run_kaggle.py', 'language': 'python', 'kernel_type': 'script',
        'is_private': 'true', 'enable_gpu': 'true', 'enable_internet': 'true',
        'machine_shape': 'NvidiaTeslaT4',
        'dataset_sources': [f'{owner}/lifemate-train-public-test', f'{owner}/lifemate-train-asr-cache'],
        'kernel_sources': [f'{owner}/lifemate-qwen3-budget-08', f'{owner}/lifemate-qwen3-budget-02'],
        'competition_sources': [], 'model_sources': []}
    (output/'kernel-metadata.json').write_text(json.dumps(metadata, indent=2), encoding='utf-8')
    compile(script, str(output/'run_kaggle.py'), 'exec')
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, default=Path('build/kaggle-repair'))
    args = parser.parse_args()
    print(stage(args.output))
