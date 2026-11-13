"""Assistant-target-only SFT recipe; run in a GPU training environment.

Input JSONL: {"messages": [{"role": "system", "content": "..."}, ...],
              "target": {"op": "call", "name": "...", "arguments": {...}}}
Each row contains ONLY observations available BEFORE that target action.
This file is syntax-checked here; GPU dependencies/training are not tested.
"""
import argparse
import json
import os
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="Pinned local model snapshot")
    parser.add_argument("--train", required=True)
    parser.add_argument("--valid", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backend", choices=["unsloth", "peft"], default="unsloth")
    parser.add_argument("--profile", choices=["8gb", "16gb"], default="8gb")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--initial-adapter", help="Warm-start trainable LoRA weights with a fresh optimizer")
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--seq-length", type=int)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--time-budget-hours", type=float, default=0)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--max-eval-rows", type=int, default=128)
    parser.add_argument("--attention", choices=["auto", "sdpa", "xformers"], default="auto")
    parser.add_argument("--optim", default="adamw_torch")
    parser.add_argument("--quantization", choices=["nf4", "bf16"], default="nf4")
    parser.add_argument("--stop-after-step", type=int, default=0)
    args = parser.parse_args()
    if args.initial_adapter and (args.resume or args.backend != 'peft'):
        raise ValueError('initial-adapter is PEFT-only and separate from full optimizer resume')
    if not 0 < args.learning_rate <= 1e-3:
        raise ValueError('learning-rate must be positive and <=1e-3')

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    # Unsloth must be imported before transformers/PEFT.
    if args.backend == "unsloth":
        from unsloth import FastLanguageModel

    import torch
    from torch.utils.data import Dataset
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    set_seed(42)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    profile_8gb = args.profile == "8gb"
    length, rank = (1024, 8) if profile_8gb else (2048, 16)
    if args.seq_length:
        length = args.seq_length
    if not 128 <= length <= 16384:
        raise ValueError("seq-length must be between 128 and 16384")
    targets = ["q_proj", "k_proj", "v_proj", "o_proj"]
    if not profile_8gb:
        targets += ["gate_proj", "up_proj", "down_proj"]
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16
    capability = torch.cuda.get_device_capability(0)
    if args.backend == "unsloth":
        if capability < (7, 0):
            raise RuntimeError("Use --backend peft on a P100, with an sm60 CUDA build")
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=args.model, max_seq_length=length, dtype=dtype,
            load_in_4bit=True)
        model = FastLanguageModel.get_peft_model(
            model, r=rank, lora_alpha=2*rank, lora_dropout=0.0, bias="none",
            target_modules=targets, use_gradient_checkpointing="unsloth",
            random_state=42, use_rslora=False, loftq_config=None)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
        attention = "sdpa" if capability >= (7, 5) else "eager"
        if args.attention == "xformers":
            from lifemate.xformers_attention import register_xformers
            attention = register_xformers()
        print({"attention_backend": attention, "local_rank": local_rank}, flush=True)
        load_kwargs = {}
        if args.quantization == "nf4":
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True, bnb_4bit_compute_dtype=dtype)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, local_files_only=True, torch_dtype=dtype,
            device_map={"": local_rank}, attn_implementation=attention, **load_kwargs)
        if args.quantization == "nf4":
            model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True,
                        gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            for parameter in model.parameters():
                parameter.requires_grad_(False)
        # Frozen embeddings/head were upcast by PEFT; autocast already uses this
        # lower precision for their math. Keeping frozen storage low saves VRAM.
        model.get_input_embeddings().to(dtype=dtype)
        model.get_output_embeddings().to(dtype=dtype)
        if args.initial_adapter:
            model = PeftModel.from_pretrained(model, args.initial_adapter, is_trainable=True,
                                              local_files_only=True)
            print({'warm_started_trainable_adapter': args.initial_adapter}, flush=True)
        else:
            model = get_peft_model(model, LoraConfig(
                r=rank, lora_alpha=2*rank, lora_dropout=0.0, bias="none",
                target_modules=targets, task_type="CAUSAL_LM"))
        from lifemate.loss import install_assistant_forward
        install_assistant_forward(model, dtype)
    model.config.use_cache = False
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    class StepDataset(Dataset):
        def __init__(self, path):
            self.rows = []
            overlong = []
            with open(path, encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    row = json.loads(line)
                    prefix = tokenizer.apply_chat_template(
                        row["messages"], tokenize=True, add_generation_prompt=True)
                    answer = json.dumps(row["target"], ensure_ascii=False,
                                        separators=(",", ":")) + tokenizer.eos_token
                    target = tokenizer.encode(answer, add_special_tokens=False)
                    if len(prefix) + len(target) > length:
                        overlong.append((line_number, len(prefix) + len(target)))
                        continue
                    self.rows.append({"input_ids": prefix + target,
                                      "labels": [-100]*len(prefix) + target})
            if overlong:
                raise ValueError(f"{len(overlong)} overlength rows in {path}; "
                                 f"first={overlong[:3]}. Compact inputs or change profile; "
                                 "do not silently truncate tool schemas/history.")
            if not self.rows:
                raise ValueError(f"Empty training/evaluation file: {path}")

        def __len__(self):
            return len(self.rows)

        def __getitem__(self, index):
            return self.rows[index]

    def collate(rows):
        width = (max(len(row["input_ids"]) for row in rows) + 7)//8*8
        ids, labels, masks = [], [], []
        for row in rows:
            pad = width - len(row["input_ids"])
            ids.append(row["input_ids"] + [tokenizer.pad_token_id]*pad)
            labels.append(row["labels"] + [-100]*pad)
            masks.append([1]*len(row["input_ids"]) + [0]*pad)
        return {"input_ids": torch.tensor(ids), "labels": torch.tensor(labels),
                "attention_mask": torch.tensor(masks)}

    training_args = TrainingArguments(
        output_dir=args.output, per_device_train_batch_size=1,
        per_device_eval_batch_size=1, gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs, max_steps=args.max_steps,
        learning_rate=args.learning_rate, warmup_ratio=0.05,
        lr_scheduler_type="cosine", weight_decay=0.0, max_grad_norm=1.0,
        optim=args.optim, bf16=bf16, fp16=not bf16,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False, logging_steps=args.logging_steps,
        eval_strategy="steps", eval_steps=args.eval_steps, prediction_loss_only=True,
        save_strategy="steps", save_steps=args.save_steps, save_total_limit=2,
        seed=42, data_seed=42, dataloader_num_workers=0,
        report_to="none", remove_unused_columns=False)
    train = StepDataset(args.train)
    valid = StepDataset(args.valid)
    if args.max_eval_rows and len(valid) > args.max_eval_rows:
        import random
        from torch.utils.data import Subset
        indices = random.Random(42).sample(range(len(valid)), args.max_eval_rows)
        valid = Subset(valid, indices)
    class ResumeTrainer(Trainer):
        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            if checkpoint:
                from lifemate.optimizer_state import normalize_restored_bnb_state
                count = normalize_restored_bnb_state(self.optimizer)
                print({"restored_optimizer_buffers_normalized": count,
                       "local_rank": local_rank}, flush=True)
    trainer = ResumeTrainer(model=model, args=training_args, train_dataset=train,
                            eval_dataset=valid, data_collator=collate)
    class LiveMetrics(TrainerCallback):
        def on_train_begin(self, args, state, control, **kwargs):
            self.started = time.monotonic()
            self.start_step = state.global_step
            if state.is_world_process_zero:
                print({"wrapped_model": type(trainer.model_wrapped).__name__,
                       "world_size": torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
                       "target_steps": state.max_steps}, flush=True)
            if os.environ.get("LIFEMATE_DEBUG_STACK") == "1":
                import faulthandler
                faulthandler.dump_traceback_later(60, repeat=True)
        def on_step_end(self, callback_args, state, control, **kwargs):
            stop = bool((args.time_budget_hours and
                        time.monotonic()-self.started >= args.time_budget_hours*3600)
                        or (args.stop_after_step and state.global_step >= args.stop_after_step))
            if torch.distributed.is_initialized():
                flag = torch.tensor(int(stop), device=torch.cuda.current_device())
                torch.distributed.all_reduce(flag, op=torch.distributed.ReduceOp.MAX)
                stop = bool(flag.item())
            if stop:
                control.should_save = True
                control.should_training_stop = True
                control.should_evaluate = False
            return control
        def on_log(self, args, state, control, logs=None, **kwargs):
            if os.environ.get("LIFEMATE_DEBUG_STACK") == "1":
                import faulthandler
                faulthandler.cancel_dump_traceback_later()
                faulthandler.dump_traceback_later(60, repeat=True)
            if not state.is_world_process_zero:
                return
            record = {"step": state.global_step, "max_steps": state.max_steps,
                      "epoch": state.epoch, "unix_time": time.time(),
                      "session_elapsed_seconds": time.monotonic()-self.started,
                      "optimizer_steps_in_session": state.global_step-self.start_step,
                      "session_steps_per_second": (state.global_step-self.start_step)/max(.001,time.monotonic()-self.started),
                      "gpu_allocated_gib": torch.cuda.memory_allocated()/2**30,
                      "gpu_peak_gib": torch.cuda.max_memory_allocated()/2**30,
                      **(logs or {})}
            with (Path(args.output_dir)/"live_metrics.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record) + "\n")
            print("LIVE_METRICS", json.dumps(record), flush=True)
    Path(args.output).mkdir(parents=True, exist_ok=True)
    trainer.add_callback(LiveMetrics())
    if args.backend == "peft":
        # Our loss is normalized per microbatch; Trainer scales accumulation.
        trainer.model_accepts_loss_kwargs = False
    torch.cuda.reset_peak_memory_stats()
    trainer.train(resume_from_checkpoint=args.resume)
    trainer.save_model(args.output)
    trainer.save_state()
    if trainer.is_world_process_zero():
        tokenizer.save_pretrained(args.output)
        print({"peak_allocated_gib": torch.cuda.max_memory_allocated()/2**30,
               "peak_reserved_gib": torch.cuda.max_memory_reserved()/2**30})


if __name__ == "__main__":
    main()
