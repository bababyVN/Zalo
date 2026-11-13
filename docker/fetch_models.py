"""Build-time downloads only. Never executed by the offline entrypoint."""
from pathlib import Path
from huggingface_hub import snapshot_download
from ctranslate2.converters import TransformersConverter
import json

root = Path('/models')
revisions = json.loads(Path('/code/model-revisions.json').read_text())
snapshot_download('Qwen/Qwen3-4B-Instruct-2507', local_dir=str(root/'llm'),
    revision=revisions['Qwen/Qwen3-4B-Instruct-2507'],
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'LICENSE*'], max_workers=2)
original = snapshot_download('openai/whisper-large-v3-turbo', local_dir=str(root/'asr-hf'),
    revision=revisions['openai/whisper-large-v3-turbo'],
    allow_patterns=['*.json', '*.safetensors', '*.txt', '*.model', 'LICENSE*'], max_workers=2)
TransformersConverter(original, copy_files=['tokenizer.json', 'preprocessor_config.json']).convert(
    str(root/'asr'), quantization='float16')
# Avoid shipping the extra unconverted ASR weights as a second model component.
import shutil
for path in (root/'asr-hf').glob('LICENSE*'):
    shutil.copyfile(path, root/'asr'/path.name)
shutil.rmtree(root/'asr-hf')
