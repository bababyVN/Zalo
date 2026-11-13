"""Check and export the built BTC image; never publish or upload it."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import shlex
import subprocess
from contextlib import nullcontext
from collections import deque
from concurrent.futures import ThreadPoolExecutor


def compress_archive(source, destination):
    """Bounded parallel gzip members; Docker load verifies the final stream."""
    pending = deque()
    completed = 0
    input_context = nullcontext(source) if hasattr(source, 'read') else Path(source).open('rb')
    with input_context as fin, Path(destination).open('wb') as fout, ThreadPoolExecutor(max_workers=4) as pool:
        while True:
            block = fin.read(16*1024*1024)
            if block:
                pending.append(pool.submit(gzip.compress, block, compresslevel=1, mtime=0))
            if len(pending) >= 4 or (not block and pending):
                fout.write(pending.popleft().result())
                completed += 1
                if completed % 128 == 0:
                    print('GZIP_INPUT_GIB', completed/64, flush=True)
            if not block and not pending:
                break


def export(image, directory, config, archive_name='zac2026_lifemate_v2.tar.gz'):
    directory.mkdir(parents=True, exist_ok=True)
    docker = ['docker', '--config', str(config)]
    def run(*args):
        subprocess.run([*docker, *map(str, args)], check=True)
    # No GPU samples or ToolEnv instances are created by this smoke check.
    check_code = '''import torch, transformers, peft, ctranslate2, faster_whisper, json
from pathlib import Path
assert Path('/models/llm/model.safetensors.index.json').is_file()
assert Path('/models/asr/model.bin').is_file()
assert Path('/models/adapter/adapter_model.safetensors').is_file()
assert 'attn_implementation="sdpa"' in Path('/code/lifemate/predict.py').read_text()
n = json.loads(Path('/code/predict_notebook.ipynb').read_text())
for cell in n['cells']:
    if cell['cell_type'] == 'code':
        compile(''.join(cell['source']), 'notebook', 'exec')
print('OFFLINE_ASSET_IMPORT_CHECK_OK')
'''
    run('run', '--rm', '--network', 'none', image, '/bin/bash', '-c',
        'set -e; bash -n /code/predict.sh; bash -n /code/start_jupyter.sh; '
        'bash /code/predict.sh --help; python3 -c ' + shlex.quote(check_code))
    if Path(archive_name).name != archive_name or not archive_name.endswith('.tar.gz'):
        raise ValueError('Choose a .tar.gz filename, without directories')
    archive = directory/archive_name
    partial = archive.with_name(archive.name+'.partial')
    # Stream binary tar straight into gzip: no second full-size tar on C:.
    process = subprocess.Popen([*docker, 'image', 'save', '--platform', 'linux/amd64', image],
                               stdout=subprocess.PIPE)
    try:
        compress_archive(process.stdout, partial)
    except BaseException:
        process.terminate()
        process.wait()
        raise
    finally:
        process.stdout.close()
    if process.wait() != 0:
        raise RuntimeError('Docker save failed; partial archive was not delivered')
    partial.replace(archive)
    hashes = {}
    digests = {name: hashlib.new(name) for name in ('md5', 'sha256')}
    with archive.open('rb') as handle:
        while block := handle.read(8*1024*1024):
            for digest in digests.values(): digest.update(block)
    for algorithm, digest in digests.items():
        hashes[algorithm] = digest.hexdigest()
        archive.with_name(archive.name+'.'+algorithm).write_text(
            hashes[algorithm]+'  '+archive.name+'\n', encoding='ascii')
    run('image', 'load', '--input', archive)
    report = {'image': image, 'archive': str(archive.resolve()), 'bytes': archive.stat().st_size,
        **hashes, 'offline_asset_import_check': True, 'archive_load_check': True,
        'gpu_inference_tested': False, 'rtx5090_latency_tested': False,
        'official_score': None, 'uploaded_to_drive': False}
    local_report = directory/'local/submission-validation.json'
    if local_report.is_file():
        measured = json.loads(local_report.read_text(encoding='utf-8'))
        report['staged_local_gpu_inference_tested'] = measured.get('complete', False) and measured.get('rows') == 634
        report['local_validation_report'] = str(local_report.resolve())
    (directory/'docker-export-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    archive.with_name(archive.name+'.report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default='zac2026-lifemate:v2')
    parser.add_argument('--output', type=Path, default=Path('output/submission'))
    parser.add_argument('--config', type=Path, default=Path('.publish/docker-config'))
    parser.add_argument('--archive-name', default='zac2026_lifemate_v2.tar.gz')
    args = parser.parse_args()
    export(args.image, args.output.resolve(), args.config.resolve(), args.archive_name)
