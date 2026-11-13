"""Check and export the built BTC image; never publish or upload it."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess


def export(image, directory, config):
    directory.mkdir(parents=True, exist_ok=True)
    docker = ['docker', '--config', str(config)]
    def run(*args):
        subprocess.run([*docker, *map(str, args)], check=True)
    # No GPU samples or ToolEnv instances are created by this smoke check.
    run('run', '--rm', '--network', 'none', image, '/bin/bash', '-c',
        'set -e; bash -n /code/predict.sh; bash -n /code/start_jupyter.sh; '
        'bash /code/predict.sh --help; '
        'python3 -c "import torch,transformers,peft,ctranslate2,faster_whisper,json; '
        'from pathlib import Path; '
        'assert Path(\"/models/llm/model.safetensors.index.json\").is_file(); '
        'assert Path(\"/models/asr/model.bin\").is_file(); '
        'assert Path(\"/models/adapter/adapter_model.safetensors\").is_file(); '
        'n=json.loads(Path(\"/code/predict_notebook.ipynb\").read_text()); '
        '[compile(\"\".join(c[\"source\"]),\"notebook\",\"exec\") for c in n[\"cells\"] if c[\"cell_type\"]==\"code\"]; '
        'print(\"OFFLINE_ASSET_IMPORT_CHECK_OK\")"')
    tar = directory/'zac2026_lifemate.tar.partial'
    run('image', 'save', '--output', tar, image)
    archive = directory/'zac2026_lifemate.tar.gz'
    partial = archive.with_name(archive.name+'.partial')
    with tar.open('rb') as source, partial.open('wb') as destination:
        with gzip.GzipFile(filename='', mode='wb', fileobj=destination, compresslevel=1, mtime=0) as zipped:
            shutil.copyfileobj(source, zipped, length=8*1024*1024)
    partial.replace(archive)
    hashes = {}
    for algorithm in ('md5', 'sha256'):
        with archive.open('rb') as handle:
            hashes[algorithm] = hashlib.file_digest(handle, algorithm).hexdigest()
        archive.with_name(archive.name+'.'+algorithm).write_text(
            hashes[algorithm]+'  '+archive.name+'\n', encoding='ascii')
    run('image', 'load', '--input', archive)
    report = {'image': image, 'archive': str(archive.resolve()), 'bytes': archive.stat().st_size,
        **hashes, 'offline_asset_import_check': True, 'archive_load_check': True,
        'gpu_inference_tested': False, 'rtx5090_latency_tested': False,
        'official_score': None, 'uploaded_to_drive': False}
    (directory/'docker-export-report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', default='zac2026-lifemate:v1')
    parser.add_argument('--output', type=Path, default=Path('output/submission'))
    parser.add_argument('--config', type=Path, default=Path('.publish/docker-config'))
    args = parser.parse_args()
    export(args.image, args.output.resolve(), args.config.resolve())
