"""Frozen local Whisper inference on audio only; never uses app environments."""
import argparse
import json
import time
import wave
from pathlib import Path

from .data import checked_input, load_items


def transcribe_split(root, split, model_path, output):
    from faster_whisper import WhisperModel
    import ctranslate2
    supported = ctranslate2.get_supported_compute_types("cuda")
    compute = "float16" if "float16" in supported else "float32"
    model = WhisperModel(str(model_path), device="cuda", compute_type=compute,
                         cpu_threads=8, num_workers=1)
    items = load_items(root, split)
    paths = set()
    for item in items:
        paths.add(str(item["audio"]))
        paths.update(str(turn["audio"]) for turn in item.get("history", [])
                     if turn.get("role") == "user" and turn.get("audio"))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    cache_path = output / f"{split}_asr.json"
    timing_path = output / f"{split}_asr_seconds.json"
    texts = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.exists() else {}
    timing = json.loads(timing_path.read_text()) if timing_path.exists() else {}
    for index, relative in enumerate(sorted(paths)):
        if relative in texts:
            continue
        audio = checked_input(Path(root) / split / relative)
        if not audio.is_relative_to((Path(root) / split).resolve()) or audio.suffix.lower() != ".wav":
            raise ValueError("Invalid input audio path")
        started = time.monotonic()
        # The competition guarantees PCM16 mono/16k WAV. Read that directly
        # instead of relying on a changing PyAV file-decoding API.
        import numpy as np
        with wave.open(str(audio), "rb") as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate()) != (1, 2, 16000):
                raise ValueError(f"Expected PCM16 mono 16k WAV: {relative}")
            waveform = np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(np.float32)/32768
        segments, _ = model.transcribe(
            waveform, language="vi", task="transcribe", beam_size=1,
            best_of=1, temperature=0.0, condition_on_previous_text=False,
            vad_filter=False, word_timestamps=False)
        texts[relative] = " ".join(s.text.strip() for s in segments)
        timing[relative] = time.monotonic() - started
        if index % 20 == 0 or index == len(paths)-1:
            cache_path.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")
            timing_path.write_text(json.dumps(timing), encoding="utf-8")
            print(f"ASR {split}: {index+1}/{len(paths)}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    transcribe_split(args.root, args.split, args.model, args.output)
