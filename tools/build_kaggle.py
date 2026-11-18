"""Build a self-contained Kaggle script/notebook without a GitHub token."""
import argparse
import base64
import hashlib
import io
import json
import zipfile
from pathlib import Path


def source_files(root):
    paths = [root / "kaggle_pipeline.py", root / "requirements-kaggle.txt",
             root / "tools" / "materialize_data.py", root / "tools" / "prepare_holdout_eval.py",
             root / "tools" / "evaluate_train_agent.py", root / "tools" / "run_kaggle_repair.py"]
    paths += sorted(p for p in (root / "lifemate").glob("*.py") if not p.name.startswith("test_"))
    return paths


def build(root, output, cli_args=None, isolated_torch=False):
    root, output = Path(root).resolve(), Path(output).resolve()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for path in source_files(root):
            info = zipfile.ZipInfo(path.relative_to(root).as_posix(), date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, path.read_bytes())
    payload = buffer.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    args = cli_args or ["--mode", "all", "--max-steps", "100"]
    setup = "subprocess.run([sys.executable, '-m', 'pip', 'install', '-r', str(target/'requirements-kaggle.txt')], check=True)"
    if isolated_torch:
        setup = '''import venv
env_dir = Path('/tmp/lifemate_train_env')
venv.EnvBuilder(with_pip=False).create(env_dir)
train_python = str(env_dir/'bin'/'python')
pip = [sys.executable, '-m', 'pip', '--python', train_python, 'install', '--disable-pip-version-check']
subprocess.run([*pip, 'pip==25.3'], check=True)
subprocess.run([*pip, 'torch==2.7.1', '--index-url', 'https://download.pytorch.org/whl/cu126'], check=True)
subprocess.run([*pip, '-r', str(target/'requirements-kaggle.txt')], check=True)
subprocess.run([*pip, '--no-deps', 'xformers==0.0.31.post1', '--index-url', 'https://download.pytorch.org/whl/cu126'], check=True)
'''
    else:
        setup += "\ntrain_python = sys.executable\n"
    script = f'''# Generated from readable source with tools/build_kaggle.py.
# Code only: no competition data, credentials, model weights, or GitHub token.
import base64, hashlib, io, os, subprocess, sys, zipfile
from pathlib import Path
ARGS = {args!r}
PAYLOAD_SHA256 = {digest!r}
PAYLOAD = {base64.b64encode(payload).decode()!r}
code = base64.b64decode(PAYLOAD)
assert hashlib.sha256(code).hexdigest() == PAYLOAD_SHA256
target = Path('/kaggle/working/lifemate_code')
target.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(io.BytesIO(code)) as archive:
    for member in archive.infolist():
        if not (target / member.filename).resolve().is_relative_to(target.resolve()):
            raise ValueError('Invalid source archive member')
    archive.extractall(target)
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1' if '--gpus' in ARGS and ARGS[ARGS.index('--gpus')+1]=='2' else '0'
os.environ['PYTHONHASHSEED'] = '42'
os.environ['PYTHONUTF8'] = '1'
os.environ['PYTHONUNBUFFERED'] = '1'
os.environ['HF_HUB_DISABLE_XET'] = '1'
os.environ['USE_TF'] = '0'
os.environ['USE_FLAX'] = '0'
{setup}
sys.path.insert(0, str(target))
from lifemate.data import find_data_root
try:
    find_data_root(Path('/kaggle/input'))
except ValueError:
    candidates = list(Path('/kaggle/input').glob('**/lifemate-data.zip'))
    if len(candidates) != 1:
        raise RuntimeError('Attach exactly one private LifeMate dataset')
    from tools.materialize_data import materialize
    extracted = materialize(candidates[0], Path('/kaggle/working/lifemate_input'))
    ARGS = [*ARGS, '--data-root', str(extracted)]
subprocess.run([train_python, str(target/'kaggle_pipeline.py'), *ARGS], cwd=target, check=True)
'''
    output.mkdir(parents=True, exist_ok=True)
    (output / "run_kaggle.py").write_text(script, encoding="utf-8")
    notebook = {"nbformat": 4, "nbformat_minor": 5,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [{"id": "instructions", "cell_type": "markdown", "metadata": {},
                   "source": ["# LifeMate: train + inference\n", "Add the PRIVATE competition dataset, enable Internet and GPU T4.\n",
                              "Edit ARGS in the next cell. No GitHub token is required.\n"]},
                  {"id": "run", "cell_type": "code", "metadata": {}, "execution_count": None,
                   "outputs": [], "source": script.splitlines(keepends=True)}]}
    (output / "lifemate_kaggle.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")
    (output / "source_manifest.json").write_text(json.dumps({"sha256": digest,
        "files": [p.relative_to(root).as_posix() for p in source_files(root)]}, indent=2), encoding="utf-8")
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("build/kaggle"))
    parser.add_argument("--isolated-torch", action="store_true")
    args, rest = parser.parse_known_args()
    build(Path(__file__).resolve().parents[1], args.output, rest or None, args.isolated_torch)
