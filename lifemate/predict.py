"""Offline local-model inference, with exactly one official ToolEnv per item.

Kaggle workbench uses staged ASR caching to fit a single 16GB GPU. Timing
diagnostics add the recorded ASR cost; this is not an A30 latency benchmark.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from .data import catalog_path, load_items, make_messages, read_json, visible_history
from .reference_controller import Controller, Limits, canonical, TokenBudgetExceeded


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON key")
        result[key] = value
    return result


class LocalPolicy:
    def __init__(self, model_path, adapter_path):
        import torch
        # Two independent workers share the Kaggle CPU allocation. Avoid
        # oversubscribed CPU quantization while loading the four-bit model.
        torch.set_num_threads(4)
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed
        from peft import PeftModel
        set_seed(42)
        torch.backends.cudnn.benchmark = False
        torch.backends.cuda.matmul.allow_tf32 = False
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        base = AutoModelForCausalLM.from_pretrained(
            model_path, local_files_only=True, torch_dtype=dtype,
            device_map={"": 0}, attn_implementation="sdpa",
            quantization_config=BitsAndBytesConfig(load_in_4bit=True,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype))
        self.model = (PeftModel.from_pretrained(base, adapter_path, local_files_only=True)
                      if adapter_path else base).eval()
        self.remaining = 1024
        self.metrics = []
        from lmformatenforcer.integrations.transformers import build_token_enforcer_tokenizer_data
        self.tokenizer_data = build_token_enforcer_tokenizer_data(self.tokenizer)

    def __call__(self, view, schema, deadline):
        import torch
        from jsonschema import ValidationError, validate
        from transformers import StoppingCriteria, StoppingCriteriaList
        from lmformatenforcer import JsonSchemaParser
        from lmformatenforcer.integrations.transformers import build_transformers_prefix_allowed_tokens_fn
        if self.remaining <= 0:
            raise TokenBudgetExceeded("sample output-token budget")
        if time.monotonic() >= deadline:
            raise TimeoutError("sample wall-clock budget")
        tokenize_started = time.monotonic()
        ids = self.tokenizer.apply_chat_template(make_messages(view), tokenize=True,
              add_generation_prompt=True, return_tensors="pt").to(self.model.device)
        tokenize_seconds = time.monotonic()-tokenize_started
        max_new = min(256, self.remaining)
        if ids.shape[-1] + max_new > 16384:
            raise ValueError("Prompt exceeds the 16K context cap; no silent truncation")
        # Parser state belongs to each generation; do not share mutable parsers.
        prefix = build_transformers_prefix_allowed_tokens_fn(
            self.tokenizer_data, JsonSchemaParser(schema))
        class Deadline(StoppingCriteria):
            def __call__(self, input_ids, scores, **kwargs):
                return time.monotonic() >= deadline
        generate_started = time.monotonic()
        with torch.inference_mode():
            output = self.model.generate(
                ids, attention_mask=torch.ones_like(ids), do_sample=False,
                num_beams=1, max_new_tokens=max_new, use_cache=True,
                pad_token_id=self.tokenizer.eos_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                prefix_allowed_tokens_fn=prefix,
                stopping_criteria=StoppingCriteriaList([Deadline()]))
        tokens = output[0, ids.shape[-1]:]
        self.remaining -= len(tokens)
        self.metrics.append({"prompt_tokens": int(ids.shape[-1]), "output_tokens": len(tokens),
            "tokenize_seconds": tokenize_seconds,
            "generate_seconds": time.monotonic()-generate_started})
        if time.monotonic() >= deadline:
            raise TimeoutError("generation exceeded sample budget")
        text = self.tokenizer.decode(tokens, skip_special_tokens=True)
        decision = json.loads(text, object_pairs_hook=unique_object,
                              parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        try:
            validate(decision, schema)
        except ValidationError as exc:
            raise ValueError("Generated decision does not satisfy the tool schema") from exc
        return decision


def basic_ask_audit(tools):
    """Conservative structural audit; semantic choice is learned from train.

    This baseline does not claim a complete Vietnamese slot resolver.
    It rejects obvious home-address omissions and invalid target parameters.
    """
    def audit(name, params, view):
        if name not in tools or not params:
            return False
        properties = tools[name]["parameters"].get("properties", {})
        if any(p not in properties for p in params):
            return False
        text = view["transcript"].lower()
        profile = view["context"].get("user_profile", {})
        if any(p in {"to", "destination", "destination_address"} for p in params):
            if "về nhà" in text and any(profile.get(p) for p in ("home", "home_address")):
                return False
        return True
    return audit


def predict(args):
    from .reference_controller import select_tools
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    root = args.root.resolve()
    sys.path.insert(0, str(root / args.split))
    from zaic_tools import ToolEnv
    catalog = read_json(catalog_path(root, args.split))
    texts = read_json(args.asr_cache)
    timings = read_json(args.asr_seconds)
    exports = read_json(args.exports)
    items = load_items(root, args.split)
    from .sharding import select_items, shard_items, completed_ids
    ids_path = getattr(args, "ids_file", None)
    ids = read_json(ids_path) if ids_path else None
    items = select_items(items, ids, args.limit)
    if args.split == "train":
        from .data import partition
        _, valid = partition(load_items(root, "train"))
        if ids is None or not set(ids) <= {i["id"] for i in valid}:
            raise ValueError("Train evaluation requires explicit held-out episode IDs")
    items = shard_items(items, getattr(args, "shard_index", 0), getattr(args, "num_shards", 1))
    resume_output = getattr(args, "resume_output", False)
    if resume_output:
        done = completed_ids(args.output, [item['id'] for item in items])
        items = [item for item in items if item['id'] not in done]
        print(f'RESUME_OUTPUT preserved={len(done)} remaining={len(items)}', flush=True)
    elif args.output.is_file() and args.output.stat().st_size:
        raise FileExistsError('Existing predictions are protected; use --resume-output or a new output path')
    if not items:
        print('All requested episodes already have saved results.', flush=True)
        return
    policy = LocalPolicy(str(args.model), str(args.adapter))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    diagnostics = args.output.with_suffix(".diagnostics.jsonl")
    mode = 'a' if resume_output else 'w'
    with args.output.open(mode, encoding="utf-8") as fout, diagnostics.open(mode, encoding="utf-8") as log:
        for index, raw in enumerate(items):
            # Never consume test audio_text/labels, even if accidentally present.
            item = {key: raw[key] for key in ("id", "audio", "context", "history")}
            audio_paths = [str(item["audio"])] + [str(t["audio"]) for t in item["history"]
                           if t.get("role") == "user" and t.get("audio")]
            audio_paths = list(dict.fromkeys(audio_paths))
            for path in audio_paths:
                if path not in texts or path not in timings:
                    raise ValueError(f"ASR cache missing {path}")
            transcript = texts[str(item["audio"])]
            item["history"] = visible_history(item, texts)
            tools = select_tools(catalog, item["context"])
            controller = Controller(tools, result_exports=exports,
                ask_audit=basic_ask_audit(tools), limits=Limits(seconds=args.seconds))
            policy.remaining = 1024
            policy.metrics = []
            asr_seconds = sum(timings[p] for p in audio_paths)
            started = time.monotonic()
            env = ToolEnv(args.split, item["id"], root=root)  # ONE, no reset/replay.
            failure = None
            try:
                result = controller.run(env, item, transcript, policy,
                                        sample_started=started-asr_seconds)
            except Exception as exc:
                # Keep every call/hash before stopping; do not replay a failed sample.
                failure = exc
                result = {'id': item['id'], 'tool_calls': env.get_tool_calls(),
                          'state_hash': env.get_state_hash(), 'stop_reason': 'inference_error'}
            record = {k: result[k] for k in ("id", "tool_calls", "state_hash")}
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            log.write(json.dumps({"id": item["id"], "stop_reason": result["stop_reason"],
                      "compute_seconds_including_cached_asr": time.monotonic()-started+asr_seconds,
                      "asr_seconds": asr_seconds, "generated_tokens": 1024-policy.remaining,
                      "policy_steps": policy.metrics,
                      "error_type": type(failure).__name__ if failure else None,
                      "call_count": len(result["tool_calls"])}) + "\n")
            log.flush()
            print(f"PREDICT {index+1}/{len(items)} {item['id']} {result['stop_reason']}", flush=True)
            if failure is not None:
                raise RuntimeError(f'Inference stopped after preserving {item["id"]}; no replay') from failure
    print(f"Saved {args.output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--split", default="public_test")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--asr-cache", type=Path, required=True)
    parser.add_argument("--asr-seconds", type=Path, required=True)
    parser.add_argument("--exports", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--ids-file", type=Path, help="Explicit episode IDs; mandatory for train holdout evaluation")
    parser.add_argument("--seconds", type=float, default=26)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--resume-output", action="store_true", help="Append only unsaved IDs; never overwrite/replay existing results")
    predict(parser.parse_args())
