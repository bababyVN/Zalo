"""Explicit source/adapter/train-metadata allowlist for the BTC build context."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


def package(root, data, output):
    context = output/'docker_source'
    context.mkdir(parents=True, exist_ok=True)
    def copy(source, relative):
        destination = context/relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
    for path in (root/'docker').iterdir():
        if path.is_file():
            copy(path, 'docker'/Path(path.name))
    copy(root/'docker/README.md', 'README.md')
    copy(root/'docker/TRAINING_README.md', 'training_code/README.md')
    for directory in ('lifemate', 'tools'):
        for path in (root/directory).glob('*.py'):
            copy(path, Path('training_code')/directory/path.name)
            if directory == 'lifemate' and not path.name.startswith('test_'):
                copy(path, Path(directory)/path.name)
    for name in ('requirements-kaggle.txt', 'kaggle_pipeline.py'):
        copy(root/name, name)
        copy(root/name, Path('training_code')/name)
    for name in ('train.jsonl', 'train_tools_catalog.json'):
        copy(data/'train'/name, Path('training_code/data/train')/name)
    copy(root/'.publish/asr-cache-dataset/train_asr.json', 'training_code/data/train_asr.json')
    for name in ('adapter_config.json', 'adapter_model.safetensors'):
        copy(root/'.publish/final-artifacts/lifemate/adapter'/name, Path('assets/adapter')/name)
    copy(root/'.publish/final-artifacts/lifemate/prepared/result_exports.json', 'assets/result_exports.json')
    manifest = {}
    for path in sorted(context.rglob('*')):
        if not path.is_file() or path.name == 'build-manifest.json': continue
        relative = path.relative_to(context)
        if path.name in {'credentials.json', 'state.json', 'kaggle.json'} or any(p.endswith('_environment') for p in relative.parts):
            raise ValueError('Forbidden build-context input')
        manifest[relative.as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    (context/'build-manifest.json').write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    archive = output/'lifemate_docker_source.zip'
    with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(context.rglob('*')):
            if path.is_file(): bundle.write(path, path.relative_to(context).as_posix())
    with archive.open('rb') as handle:
        digest = hashlib.file_digest(handle, 'sha256').hexdigest()
    archive.with_suffix('.zip.sha256').write_text(digest+'  '+archive.name+'\n', encoding='ascii')
    print(json.dumps({'source_bundle': str(archive), 'bytes': archive.stat().st_size,
        'files': len(manifest)+1, 'sha256': digest, 'docker_image_built': False}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=Path('output/submission'))
    args = parser.parse_args()
    package(Path(__file__).resolve().parents[1], args.data_root, args.output)
