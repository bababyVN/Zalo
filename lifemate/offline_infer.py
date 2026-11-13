"""Single-GPU, streaming audio-to-tools entrypoint for an offline container."""
import argparse
import json
import os
from pathlib import Path
import random
import sys
import time
import wave

from .data import checked_input, load_items, catalog_path, read_json, visible_history
from .predict import LocalPolicy, basic_ask_audit
from .reference_controller import Controller, Limits, select_tools


def resolve_layout(data, split=None, staging=Path('/tmp/lifemate_mount')):
    """Inspect metadata paths only; never enumerate app environments."""
    data = Path(data).resolve()
    candidates = []
    for name in ([split] if split else ['private_test', 'public_test']):
        if name not in {'private_test', 'public_test'}:
            raise ValueError('Only public_test/private_test inference is supported')
        if (data/name/f'{name}.jsonl').is_file():
            candidates.append((data, name))
        elif (data/f'{name}.jsonl').is_file():
            staging.mkdir(parents=True, exist_ok=True)
            link = staging/name
            if not link.exists():
                link.symlink_to(data, target_is_directory=True)
            if link.resolve() != data:
                raise ValueError('Existing mount alias points at different data')
            candidates.append((staging, name))
    if len(candidates) != 1:
        raise ValueError('Mount exactly one split at /data, or pass --split explicitly')
    return candidates[0]


class AudioReader:
    def __init__(self, model):
        from faster_whisper import WhisperModel
        self.model = WhisperModel(str(model), device='cuda', compute_type='float16',
                                  cpu_threads=4, num_workers=1, local_files_only=True)

    def __call__(self, root, split, relative):
        import numpy as np
        path = checked_input(root/split/relative)
        if not path.is_relative_to((root/split).resolve()) or path.suffix.lower() != '.wav':
            raise ValueError('Invalid input audio path')
        with wave.open(str(path), 'rb') as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, 16000):
                raise ValueError('Expected PCM16 mono 16k WAV')
            audio = np.frombuffer(reader.readframes(reader.getnframes()), dtype='<i2').astype(np.float32)/32768
        segments, _ = self.model.transcribe(audio, language='vi', task='transcribe',
            beam_size=1, best_of=1, temperature=0, condition_on_previous_text=False,
            vad_filter=False, word_timestamps=False)
        return ' '.join(segment.text.strip() for segment in segments)


def seed_everything():
    os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    import numpy as np
    import torch
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class OfflineEngine:
    def __init__(self, data=Path('/data'), models=Path('/models'), split=None, seconds=26):
        started = time.monotonic()
        self.root, self.split = resolve_layout(data, split)
        self.seconds = seconds
        sys.path.insert(0, str(self.root/self.split))
        from zaic_tools import ToolEnv
        self.env_factory = ToolEnv
        self.catalog = read_json(catalog_path(self.root, self.split))
        self.exports = read_json(models/'result_exports.json')
        self.policy = LocalPolicy(str(models/'llm'), str(models/'adapter'))
        self.transcribe = AudioReader(models/'asr')
        print(f'MODEL_LOAD_SECONDS {time.monotonic()-started:.6f}', flush=True)

    def infer(self, raw):
        started = time.monotonic()
        item = {key: raw[key] for key in ('id', 'audio', 'context', 'history')}
        env = self.env_factory(self.split, item['id'], root=self.root)  # ONE, no reset.
        paths = [str(item['audio'])] + [str(turn['audio']) for turn in item['history']
                 if turn.get('role') == 'user' and turn.get('audio')]
        texts = {}
        for path in dict.fromkeys(paths):
            if time.monotonic()-started >= self.seconds:
                break
            texts[path] = self.transcribe(self.root, self.split, path)
        tools = select_tools(self.catalog, item['context'])
        if len(texts) == len(set(paths)) and time.monotonic()-started < self.seconds:
            item['history'] = visible_history(item, texts)
            self.policy.remaining = 1024
            result = Controller(tools, result_exports=self.exports,
                ask_audit=basic_ask_audit(tools), limits=Limits(seconds=self.seconds)).run(
                    env, item, texts[str(item['audio'])], self.policy, sample_started=started)
            reason = result['stop_reason']
        else:
            reason = 'deadline_during_asr'
        calls, state_hash = env.get_tool_calls(), env.get_state_hash()
        elapsed = time.monotonic()-started
        return {'id': item['id'], 'tool_calls': calls, 'state_hash': state_hash,
                'time': int(elapsed*1000)}, {'id': item['id'], 'seconds': elapsed, 'stop_reason': reason}


def run(args):
    seed_everything()
    engine = OfflineEngine(args.data, args.models, args.split, args.seconds)
    items = load_items(engine.root, engine.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    partial = args.output.with_name(args.output.name+'.partial')
    with partial.open('w', encoding='utf-8') as fout, args.output.with_suffix('.diagnostics.jsonl').open('w', encoding='utf-8') as diagnostics:
        for index, raw in enumerate(items):
            row, diagnostic = engine.infer(raw)
            fout.write(json.dumps(row, ensure_ascii=False)+'\n'); fout.flush()
            diagnostics.write(json.dumps(diagnostic)+'\n')
            diagnostics.flush()
            print(f'INFER {index+1}/{len(items)} {row["id"]} {diagnostic["stop_reason"]} {row["time"]}ms', flush=True)
    partial.replace(args.output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('/data'))
    parser.add_argument('--split', choices=['public_test', 'private_test'])
    parser.add_argument('--models', type=Path, default=Path('/models'))
    parser.add_argument('--output', type=Path, default=Path('/result/submission.jsonl'))
    parser.add_argument('--seconds', type=float, default=26)
    run(parser.parse_args())
