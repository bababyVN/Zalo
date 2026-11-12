"""Run from a Kaggle notebook/script OR a local checkout.

Examples:
 python kaggle_pipeline.py --mode check --data-root /kaggle/input
 python kaggle_pipeline.py --mode all --max-steps 100
"""
import argparse
import json
import os
import subprocess
import sys
import time
import site
from pathlib import Path

from lifemate.data import find_data_root, load_items


def run(*args):
    print("RUN", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=True)


def snapshot(repo, destination, *, weights=True):
    from huggingface_hub import snapshot_download
    patterns = ["*.json", "*.txt", "*.model", "LICENSE*", "merges.txt", "vocab.json"]
    if weights:
        patterns += ["*.safetensors"]
    path = snapshot_download(repo_id=repo, local_dir=str(destination),
                             allow_patterns=patterns, max_workers=2)
    return Path(path)


def prior_outputs(start, model_slug):
    """Find only our own model/checkpoint outputs, pruning app environments."""
    models, caches, checkpoints = [], [], []
    start = Path(start)
    for current, dirs, files in os.walk(start):
        current = Path(current)
        dirs[:] = [d for d in dirs if not d.endswith("_environment") and
                   d not in {"audio", ".cache", "zaic_tools", "train", "public_test"}]
        if len(current.relative_to(start).parts) > 10:
            dirs[:] = []
        if current.name == "lifemate":
            candidate = current / "models" / model_slug
            if (candidate / "config.json").is_file():
                models.append(candidate)
            if (current / "asr" / "train_asr.json").is_file():
                caches.append(current / "asr")
        if "train_asr.json" in files and current not in caches:
            caches.append(current)
        if current.name.startswith("checkpoint-") and "trainer_state.json" in files:
            state = json.loads((current / "trainer_state.json").read_text())
            checkpoints.append((state["global_step"], current))
    return (models[0] if models else None, caches[0] if caches else None,
            max(checkpoints)[1] if checkpoints else None)


def ensure_asr(work):
    if sys.platform == "linux":
        # Current Kaggle images use CUDA 13; CT2's Whisper wheel needs the
        # CUDA-12 CUBLAS soname. Both runtimes can coexist in this environment.
        import ctypes
        try:
            ctypes.CDLL("libcublas.so.12")
        except OSError:
            run(sys.executable, "-m", "pip", "install", "--quiet",
                "nvidia-cublas-cu12==12.6.4.1", "nvidia-cuda-runtime-cu12==12.6.77")
        libraries = []
        for folder in site.getsitepackages():
            for name in ("cublas", "cuda_runtime", "cudnn"):
                path = Path(folder) / "nvidia" / name / "lib"
                if path.is_dir():
                    libraries.append(str(path))
        os.environ["LD_LIBRARY_PATH"] = ":".join(libraries + [os.environ.get("LD_LIBRARY_PATH", "")])
    elif sys.platform == "win32":
        for folder in site.getsitepackages():
            torch_lib = Path(folder)/"torch"/"lib"
            if torch_lib.is_dir():
                os.environ["PATH"] = str(torch_lib) + os.pathsep + os.environ["PATH"]
    converted = work / "models" / "whisper-turbo-ct2"
    if not (converted / "model.bin").exists():
        original = snapshot("openai/whisper-large-v3-turbo", work / "models" / "whisper-turbo-hf")
        run(sys.executable, "-c", "from ctranslate2.converters import TransformersConverter; "
            "import sys; TransformersConverter(sys.argv[1], "
            "copy_files=['tokenizer.json','preprocessor_config.json']).convert(sys.argv[2], "
            "quantization='float16')",
            original, converted)
    return converted


def preflight_lengths(prepared, model, limit):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(str(model), local_files_only=True)
    stats = {}
    for name in ("train", "valid"):
        lengths = []
        with (prepared / f"{name}_steps.jsonl").open(encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                prefix = tokenizer.apply_chat_template(row["messages"], tokenize=True, add_generation_prompt=True)
                target = tokenizer.encode(json.dumps(row["target"], ensure_ascii=False, separators=(",", ":"))
                                           + tokenizer.eos_token, add_special_tokens=False)
                lengths.append(len(prefix)+len(target))
        ordered = sorted(lengths)
        stats[name] = {"rows": len(lengths), "max": max(lengths),
                       "p95": ordered[int(.95*(len(ordered)-1))],
                       "over_limit": sum(n > limit for n in lengths)}
    (prepared / "lengths.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print("TOKEN_LENGTHS", stats, flush=True)
    if any(s["over_limit"] for s in stats.values()):
        raise ValueError(f"Có mẫu dài hơn {limit} tokens. Xem lengths.json; tăng --seq-length "
                         "hoặc nén prompt. Không tự cắt schema/lịch sử hay bỏ mẫu.")


def main():
    started = time.time()
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["check", "prepare", "train", "predict", "all"], default="all")
    parser.add_argument("--data-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--work-dir", type=Path, default=Path("/kaggle/working/lifemate"))
    parser.add_argument("--model", default="Qwen/Qwen3-4B-Instruct-2507")
    parser.add_argument("--backend", choices=["peft", "unsloth"], default="peft")
    parser.add_argument("--profile", choices=["8gb", "16gb"], default="16gb")
    parser.add_argument("--seq-length", type=int, default=8192)
    parser.add_argument("--max-steps", type=int, default=100)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--asr-views", action="store_true")
    parser.add_argument("--limit-predict", type=int, default=0)
    parser.add_argument("--predict-split", choices=["train", "public_test"], default="public_test")
    parser.add_argument("--predict-ids", type=Path, help="JSON episode IDs for held-out evaluation")
    parser.add_argument("--holdout-size", type=int, default=0, help="Generate a stratified train holdout selection")
    parser.add_argument("--gpus", type=int, choices=[1, 2], default=1)
    parser.add_argument("--time-budget-hours", type=float, default=0)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--adapter-dir", type=Path, help="Existing adapter/checkpoint for predict mode")
    parser.add_argument("--exports", type=Path, help="Training-derived result_exports.json for predict mode")
    parser.add_argument("--reuse-inputs", action="store_true")
    parser.add_argument("--attention", choices=["auto", "sdpa", "xformers"], default="auto")
    parser.add_argument("--optim", default="adamw_8bit")
    parser.add_argument("--stop-after-step", type=int, default=0)
    args = parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1" if args.gpus == 2 else "0"
    os.environ.setdefault("PYTHONHASHSEED", "42")
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    os.environ.setdefault("USE_TF", "0")
    os.environ.setdefault("USE_FLAX", "0")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    root = find_data_root(args.data_root)
    counts = {split: len(load_items(root, split)) for split in ("train", "public_test")}
    print("DATA", str(root), counts, flush=True)
    if args.mode == "check":
        return
    run("nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader")
    work = args.work_dir.resolve()
    work.mkdir(parents=True, exist_ok=True)
    prepared = work / "prepared"
    asr_cache = work / "asr"
    train_asr_json = asr_cache / "train_asr.json"
    model = args.model_dir or work / "models" / args.model.split("/")[-1]
    adapter = work / "adapter"
    if args.reuse_inputs:
        prior_model, prior_asr, prior_checkpoint = prior_outputs(args.data_root, args.model.split("/")[-1])
        if prior_model:
            args.model_dir = model = prior_model
        if prior_asr:
            train_asr_json = prior_asr / "train_asr.json"
        if not args.resume and prior_checkpoint:
            args.resume = prior_checkpoint
        if args.asr_views and not prior_asr:
            raise FileNotFoundError("Attach the private train ASR cache dataset before resuming")
        print("REUSE", {"model": str(prior_model), "asr": str(prior_asr),
                        "checkpoint": str(prior_checkpoint)}, flush=True)
    if args.mode == "predict":
        adapter = args.adapter_dir or args.resume or adapter
        for candidate in (adapter.parent / "prepared", adapter.parent.parent / "prepared"):
            if (candidate / "result_exports.json").is_file():
                prepared = candidate
                break
    if args.mode in {"prepare", "train", "all"}:
        extra = []
        if args.asr_views:
            if not train_asr_json.is_file():
                asr = ensure_asr(work)
                run(sys.executable, "-m", "lifemate.asr_cache", "--root", root, "--split", "train",
                    "--model", asr, "--output", asr_cache)
            extra = ["--asr-cache", train_asr_json]
        run(sys.executable, "-m", "lifemate.prepare_data", "--root", root, "--output", prepared, *extra)
    if args.mode == "prepare":
        return
    if args.mode in {"train", "all"}:
        if not args.model_dir:
            snapshot(args.model, model)
        preflight_lengths(prepared, model, args.seq_length)
        prefix = [sys.executable, "-m", "lifemate.train_lora"]
        if args.gpus == 2:
            if args.backend != "peft":
                raise ValueError("Use PEFT for this DDP path")
            prefix = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                      "--nproc_per_node=2", "-m", "lifemate.train_lora"]
        command = [*prefix, "--backend", args.backend,
                   "--profile", args.profile, "--seq-length", args.seq_length,
                   "--model", model, "--train", prepared / "train_steps.jsonl",
                   "--valid", prepared / "valid_steps.jsonl", "--output", adapter,
                   "--max-steps", args.max_steps, "--epochs", args.epochs,
                   "--grad-accum", args.grad_accum, "--save-steps", 25,
                   "--logging-steps", 1, "--attention", args.attention,
                   "--optim", args.optim, "--stop-after-step", args.stop_after_step]
        if args.time_budget_hours:
            remaining = args.time_budget_hours - (time.time()-started)/3600 - .1
            if remaining <= 0:
                raise TimeoutError("Session setup exhausted the training budget")
            command += ["--time-budget-hours", remaining]
        if args.resume:
            command += ["--resume", args.resume]
        run(*command)
    if args.mode in {"predict", "all"}:
        if not (adapter / "adapter_config.json").exists() or not model.exists():
            raise FileNotFoundError("Cần model local và adapter đã train trước khi predict")
        exports = args.exports or prepared / "result_exports.json"
        if not exports.is_file():
            raise FileNotFoundError("Attach prepared/result_exports.json from training or pass --exports")
        # Setup download happens before inference; no inference API is called.
        from lifemate.sharding import select_items
        from lifemate.data import partition, read_json
        if args.holdout_size:
            if args.predict_split != "train" or args.predict_ids:
                raise ValueError("Use holdout-size with train split and no explicit predict-ids")
            from tools.prepare_holdout_eval import prepare
            prepare(root, work / "evaluation", args.holdout_size)
            args.predict_ids = work / "evaluation" / "diagnostic_ids.json"
        selected = select_items(load_items(root, args.predict_split),
                                read_json(args.predict_ids) if args.predict_ids else None,
                                args.limit_predict)
        if args.predict_split == "train":
            _, valid = partition(load_items(root, "train"))
            if not args.predict_ids or not set(read_json(args.predict_ids)) <= {i["id"] for i in valid}:
                raise ValueError("Train evaluation requires explicit held-out episode IDs")
        cache = asr_cache
        if args.predict_split == "train" and args.reuse_inputs:
            cache = train_asr_json.parent
        if not all((cache / f"{args.predict_split}_{suffix}.json").is_file()
                   for suffix in ("asr", "asr_seconds")):
            cache = asr_cache
            asr = ensure_asr(work)
            run(sys.executable, "-m", "lifemate.asr_cache", "--root", root, "--split", args.predict_split,
                "--model", asr, "--output", cache)
        prediction = [sys.executable, "-m", "lifemate.predict", "--root", root,
            "--split", args.predict_split,
            "--model", model, "--adapter", adapter,
            "--asr-cache", cache / f"{args.predict_split}_asr.json",
            "--asr-seconds", cache / f"{args.predict_split}_asr_seconds.json",
            "--exports", exports,
            "--limit", args.limit_predict]
        if args.predict_ids:
            prediction += ["--ids-file", args.predict_ids]
        output = work / "result" / ("holdout.jsonl" if args.predict_split == "train" else "submission.jsonl")
        if args.gpus == 1:
            run(*prediction, "--output", output)
        else:
            from lifemate.sharding import merge_jsonl
            output.parent.mkdir(parents=True, exist_ok=True)
            shards = [output.with_name(f"{output.stem}.rank{rank}.jsonl") for rank in range(2)]
            jobs = []
            try:
                for rank, shard in enumerate(shards):
                    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": str(rank)}
                    command = [*prediction, "--output", shard, "--shard-index", rank, "--num-shards", 2]
                    jobs.append(subprocess.Popen(list(map(str, command)), env=environment))
                while True:
                    codes = [job.poll() for job in jobs]
                    if any(code not in (None, 0) for code in codes):
                        raise RuntimeError("Inference worker failed; partial shard outputs preserved")
                    if all(code is not None for code in codes):
                        break
                    time.sleep(1)
            finally:
                for job in jobs:
                    if job.poll() is None:
                        job.terminate()
                        job.wait()
            identifiers = [item["id"] for item in selected]
            merge_jsonl(shards, identifiers, output)
            merge_jsonl([p.with_suffix(".diagnostics.jsonl") for p in shards], identifiers,
                        output.with_suffix(".diagnostics.jsonl"), submission=False)
    with (work / "packages.txt").open("w", encoding="utf-8") as handle:
        subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=handle, check=True)


if __name__ == "__main__":
    main()
