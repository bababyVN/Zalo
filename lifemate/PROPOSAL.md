**LifeMate: a small, grounded Vietnamese voice-to-action agent**

Use a frozen Whisper-large-v3-turbo, one QLoRA-tuned Qwen3-4B-Instruct-2507, and a small deterministic controller. Train the next action from observed tool results, execute one action at a time, and spend engineering effort on entity grounding and missing-information decisions. Start without ASR fine-tuning, reinforcement learning, a learned retriever, or an inference ensemble.

This is an engineering proposal and a tested controller reference, not a measured competition result. Implementation update (9 November 2026): the supplied dataset contains 1,545 train and 634 public-input episodes; the grouped split produces 4,262 training decision rows and 1,091 validation rows. All 27 controller/data/loss/optimizer-state CPU tests pass. Frozen ASR is cached for 5,036 train/history audio files. The current training mixture replaces half of clean views with their ASR transcript and adds out-of-scope views; the larger augmentation table below remains a proposal. Kaggle training uses Qwen3-4B, rank16 all-linear QLoRA, two T4 GPUs with DDP, xformers causal attention and exact assistant-token-only loss. A two-step test succeeded (latest loss1.1684, peak allocation5.76GiB). Its second optimizer step took about270s, so the main target is now267 steps (1 complete epoch) to fit the user's30h quota; the original2-epoch target would take approximately40h at that measured rate. Checkpoint resume uses nonpaged AdamW8bit with exact migration of216 stale managed-memory buffers per rank. The resumed smoke test completed through step4 (latest loss0.9532, peak6.27GiB), with a saved optimizer/RNG checkpoint after this fix. No leaderboard score or A30 latency result has been measured. Local training was stopped at the user's request.

Two distinctions affect the whole design:

- The supplied competition description says every executed call is logged and the environment supplies a final-state hash. It does not establish that every extra read or failed call changes that hash. Treat wrong writes as state risks and unnecessary/invalid calls as log, F1, and latency risks. Use the actual README/evaluator for the precise score formula.
- A missing field in a generated JSON object is not necessarily missing information from the user. Resolve it from the utterance, history, context, or the appropriate read tool before asking. An uninstalled capability is out of scope; asking for its parameters does not make it available.

1. **Minimalist architecture and parameter budget**

| Component | Exact checkpoint / implementation | Decision |
|---|---|---|
| ASR | `openai/whisper-large-v3-turbo`, converted locally to CTranslate2 | Frozen; Vietnamese transcription with greedy decoding |
| ASR runtime | `faster-whisper` | An implementation of Whisper inference, not an additional model |
| Agent | `Qwen/Qwen3-4B-Instruct-2507` | Non-thinking model; one adapter trained for next-action JSON |
| Controller | Python, official catalog, `env.validate` | Permissions, grounding, deduplication, execution, submission |
| Retrieval / normalization | Token matching and typed parsers | No embedding model or neural reranker |

Whisper turbo has about 809M parameters and reduces the large-v3 decoder from 32 layers to four. Qwen3-4B-Instruct-2507 is a dense, non-thinking 4B model with an Apache-2.0 license. These checkpoints predate the 26 October 2026 resource cutoff. Archive a specific eligible revision and licenses during development rather than downloading mutable `main` at scoring time. [Whisper model card](https://huggingface.co/openai/whisper-large-v3-turbo), [Qwen model card](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507).

The published Qwen configuration gives hidden size 2,560, intermediate size 9,728, 36 layers, 32 query heads, eight KV heads, head dimension 128, vocabulary 151,936, and tied word embeddings. Counting that embedding once gives:

```text
Qwen base                                4,022,468,096
8GB adapter: r=8, q/k/v/o                    5,898,240
16GB adapter: r=16, q/k/v/o + three MLPs     33,030,144
Whisper turbo                          approximately 809,000,000

Largest proposed deployed system       approximately 4,864,498,240
Conservative total allowing 820M ASR                 4,875,498,240
```

For each adapted matrix of shape `(out, in)`, LoRA adds `r*(in+out)` parameters. The larger adapter has 33.03M parameters; it is not an extra full LLM. The conservative budget remains below 6B, and the LLM plus that adapter remains below 5B. Embeddings are already in the base count. Quantization changes storage, not parameter count. `budget_audit.py` reproduces this arithmetic from the [published configuration](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/raw/main/config.json).

Also audit the final artifacts with unquantized models on the meta device, before conversion:

```python
from accelerate import init_empty_weights
from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForSpeechSeq2Seq

with init_empty_weights():
    llm = AutoModelForCausalLM.from_config(AutoConfig.from_pretrained(LLM_LOCAL))
    asr = AutoModelForSpeechSeq2Seq.from_config(AutoConfig.from_pretrained(ASR_LOCAL))
llm.tie_weights()
asr.tie_weights()
n_llm = sum(p.numel() for p in llm.parameters())  # unique tied parameters
n_asr = sum(p.numel() for p in asr.parameters())
assert n_llm + ADAPTER_PARAMETERS < 5_000_000_000
assert n_llm + ADAPTER_PARAMETERS + n_asr < 6_000_000_000
```

If the adapter is merged, do not count it again as a separate deployed module. Conversely, count every inference model even if models are loaded sequentially. A development-only paraphrase generator is outside the deployed system only if it is absent from inference.

Qwen is the preferred starting point because its model card supports multilingual instruction following and tool use, and the July checkpoint avoids long thinking output. There is no supplied LifeMate benchmark establishing which small model is best or which tokenizer is most efficient on Vietnamese. Measure `tokens / Vietnamese word` on training utterances and schema prompts before making that claim.

If the 8GB machine cannot fit the actual required sequence length, use `Qwen/Qwen2.5-1.5B-Instruct` with the same controller, rather than dropping necessary history or schemas. The 4B model on one 16GB T4 is the primary training path. Qwen2.5-3B is an alternative, but its model card specifies a Qwen Research license; do not assume every Qwen checkpoint has the same license. Phi-4-mini is a legitimate 3.8B alternative, but a model swap should follow a grouped training-validation comparison, not an unsupported Vietnamese ranking. [Qwen2.5-3B card](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [Phi-4-mini card](https://huggingface.co/microsoft/Phi-4-mini-instruct).

For ASR, compare turbo against one PhoWhisper checkpoint on the held-out training fold, then ship one. PhoWhisper was fine-tuned on 844 hours spanning Vietnamese accents; this makes it a useful comparison, not proof that it wins on LifeMate. Prefer entity and number accuracy over aggregate WER when the rankings disagree. [PhoWhisper authors' repository](https://github.com/VinAIResearch/PhoWhisper).

```python
from faster_whisper import WhisperModel

asr = WhisperModel(ASR_CT2_LOCAL, device="cuda", compute_type="float16",
                   cpu_threads=8, num_workers=1)
segments, info = asr.transcribe(
    wav_path, language="vi", task="transcribe",
    beam_size=1, best_of=1, temperature=0.0,
    condition_on_previous_text=False, vad_filter=False,
    word_timestamps=False,
)
text = " ".join(segment.text.strip() for segment in segments)
```

Consume the segment iterator inside the timing measurement; transcription is lazy. Explicitly disable sampling fallback. Initially disable VAD to avoid removing short commands and to avoid adding its neural model to the budget. Benchmark FP16 first; try `int8_float16` only if it improves the measured tradeoff. Conversion is done before packaging, with the tokenizer/preprocessor files included. [faster-whisper documentation](https://github.com/SYSTRAN/faster-whisper).

2. **Schema engineering and representation**

Maintain two representations: the untouched official JSON Schema for validation/grammar construction, and a compact prompt representation. Schema text is input; the full grammar can be compiled on the host without pasting the entire JSON Schema into the LLM prompt.

Use this DSL, where `?` means optional and the prefix is read/write/meta:

```text
R smart_home.get_status {}
W smart_home.light_set {device_id:str@ref("smart_home.devices"),power?:"on"|"off",brightness?:int,color?:str}
M sys.ask_missing_info {tool_name:str,params:[str]}
```

Preserve required fields, enums, array/object structure, bounds, formats, defaults, and conditional requirements. Preserve `x-ref`, `x-match`, and the catalog's actual `x-one-of` encoding. For example, an abstract alternative group can be represented as `@one-of([["contact_id"],["phone_number"]])`. Do not invent the real banking tool's name or parameter names before reading its catalog entry.

Keep a short Vietnamese purpose/alias string per tool, plus parameter semantics that distinguish tools: money units, time format, account direction, and the source of an ID. Remove prose examples, duplicated titles, and boilerplate from the prompt projection. Leave full originals in the validator. Unsupported structural keywords remain as compact JSON annotations; they must not disappear because a compressor does not recognize them. The reference compiler preserves unknown fields with `@json(...)` and intentionally does not claim a measured compression ratio.

`select_tools()` in the reference performs filtering before compression. It includes only installed apps, respects an explicit per-app tool subset when provided, and always adds the official `sys.ask_missing_info` schema. If a subset entry is an empty list, it permits no tools from that app. Check the actual package's installed-app encoding before binding this adapter.

```python
from reference_controller import select_tools, compact_catalog

tools = select_tools(catalog, item["context"])
raw = json.dumps(list(tools.values()), ensure_ascii=False, separators=(",", ":"))
dsl = compact_catalog(tools)
raw_n = len(tokenizer.encode(raw, add_special_tokens=False))
dsl_n = len(tokenizer.encode(dsl, add_special_tokens=False))
print({"raw": raw_n, "dsl": dsl_n, "saving": 1 - dsl_n/raw_n})
```

Use a saving above 50% as a development acceptance target, measured on the same allowed tool set with the deployed tokenizer. Filtering the whole catalog to installed apps is an additional saving, not evidence of a 50% representation improvement. No representation can guarantee that reduction for every already-minified schema. If the target is missed, curate shorter descriptions/aliases and move duplicated schema scaffolding out of the prompt; do not discard constraints to manufacture a ratio.

Retain all tools of installed apps in the baseline. If inputs still exceed the training length, first compact observations and static boilerplate, preserving names, IDs, amounts, dates, candidate distinctions, and completion/error fields. Never truncate an input silently. If tool retrieval becomes necessary, use a fixed lexical router over utterance/history plus catalog aliases and include read dependencies. Apply that same router during training and inference; selecting the gold tool as the training shortlist leaks the answer. Validate routing recall for every clause, include hard negative tools, and allow expansion before declaring out of scope.

The model emits one of two internal decisions:

```json
{"op":"call","name":"smart_home.get_status","arguments":{}}
{"op":"done"}
```

`done` is not an environment tool call. Clarifications use the actual meta-tool branch. A union grammar binds each `name` to its own `arguments` schema; an enum of names plus an unconstrained dictionary is too weak. Grammar implementations may ignore extension keywords such as `x-ref`; the controller and official validator still enforce them. Dynamic enums from observed IDs can strengthen the grammar when the candidate set is small.

3. **Low-compute augmentation and trajectory synthesis**

Split the original training data before augmentation: roughly 1,280 training and 320 validation episodes. Group by conversation, speaker if available, and near-duplicate intent/template family. Keep every variant of a source episode in its source fold. Estimate confidence intervals or repeat a second grouped split before interpreting a small gain.

Start with about 6,400 training episode views, not 6,400 independently executed environments:

| View | Target count | Label source |
|---|---:|---|
| Original transcript | 1,280 | Organizer gold trace |
| Actual frozen-ASR transcript | 1,280 | Same verified semantics/trace |
| Light ASR-style text corruption | 1,280 | Same verified semantics/trace |
| Out-of-scope negatives | 640 | Catalog/context proof that every clause is unsupported |
| Missing-information negatives | 640 | Deliberately unresolved semantic slot |
| Paraphrase or one grounded counterfactual | 1,280 | Verified original or predicate-checked trajectory |

Treat these as targets to cap and rebalance, not a requirement to retain low-quality examples. Convert episode views to per-decision training rows afterward. The number of rows and processed tokens can be several times the episode count. Sample views to keep the first run near six million input-plus-target tokens per epoch; do not assume synthetic data is computationally free.

Use training ASR outputs to learn likely errors. Align transcript/reference pairs with `difflib.SequenceMatcher`, collect frequent short replacements, and stratify number/entity errors where possible. Start with one corruption on 20–30% of words/spans in a noisy view, capped at two edits per short command. Keep clean views. Useful transformations include:

- Equivalent number renderings: `năm trăm nghìn` to `500 nghìn`; `ba giờ` to `3 giờ`. Phone numbers remain strings, including leading zeros.
- Regional confusions such as tone changes, `s/x`, `ch/tr`, or `n/l`, only when supported by observed ASR errors. These are noisy observations of the same intended request, not new gold utterances.
- Common English/Vietnamese variants observed in train: `book`/`đặt`, `AC`/`điều hòa`; spacing and punctuation errors.
- Light diacritic removal as a minority view. Keep accented content for the written arguments; accentless matching is a resolver aid, not permission to strip accents from an email or address.

Do not reuse a label after deleting `không`, `hủy`, a recipient, a critical number, or a time expression that changes the intended action. Reject such a noise variant or relabel it through the training oracle. Optional cheap audio views use speed 0.95/1.05 and noise around 20–30 dB SNR; rerun ASR on train only. These augment acoustic noise, not authentic regional accents.

For an out-of-scope negative, take a known capability request, remove its supporting installed app(s), and verify that no remaining tool implements any clause. The target is immediate `done`, yielding `[]` and the untouched environment hash. Also include unsupported operations within an installed app. A mixed request with a supported clause is not an all-empty negative: retain its executable part according to the organizer's policy. Never call read tools merely to manufacture evidence for a capability that is already absent.

For a missing-information negative, remove a semantic argument such as amount or destination from the utterance and all relevant history/context witnesses. Check whether a profile default, conversation reference, or read tool still resolves it. Missing IDs are usually a discovery task, not an appropriate question for the user. If the schema has alternatives, honor `x-one-of`; do not ask for both a known contact ID and a phone number when either satisfies the tool. Ambiguous matches require the documented clarification fields, not a fabricated ID.

A train-only stateful synthesis job can use `get_state()` as an oracle:

```python
assert split == "train"
env = ToolEnv("train", item["id"], root=root)  # one env for this rollout
oracle_initial = env.get_state()             # privileged train oracle only
intent, candidate_plan, predicate = make_one_intent(oracle_initial, catalog)

# Model-visible inputs contain intent/context and returned tool observations,
# never oracle_initial, the future final state, or a future tool result.
observations = []
for name, args in candidate_plan:
    assert env.validate(name, args)["ok"]
    result = env.call(name, args)
    assert result["ok"]
    observations.append((name, args, result))

assert predicate(env.get_state())
save_verified_training_trajectory(intent, observations)
```

The intent is constructed from a small set of typed templates and IDs known to exist, with a separate expected-state predicate. Before an ID-dependent write, include the discovery call that exposes that ID to the policy. Check untouched objects as well as desired changes. Reject the rollout if a call or predicate fails; do not reset, clone, or try another branch in that environment. Execute at most one selected candidate per source environment in a synthesis job. Produce additional text/noise views by reusing the verified observations, without creating extra environments for those views.

The privileged state is an oracle for label construction only. State files under any `<split>_environment/` are never opened, copied, scanned, or serialized by solution code. Keep this training-only oracle in a separate development module and exclude it from the inference image.

No paid teacher is needed. Handwritten Vietnamese slot templates plus actual train entities are the reliable first expansion. Optionally ask the same local 4B model for paraphrases with fixed sampling seeds during development, after unloading ASR. Reject paraphrases that alter protected names, numbers, dates, or polarity. The teacher proposes text; deterministic predicates and observed execution establish the action labels.

Construct causal training pairs as follows:

```text
system: controller contract + compact installed schema
user: context + earlier dialogue + current ASR transcript
observation: results from gold calls 1..t-1 only
target: JSON for gold call t
```

Add a final `done` target after the completed trajectory, including zero-call negatives. Supervise only target tokens; mask prompts, schemas, user text, and tool results with `-100`. Never expose all future gold results or `label.final_state` to the model. History actions are already applied in the initial environment and must not be replayed.

4. **Training on 8–16GB VRAM**

Train the LLM adapter only. Precompute and cache training ASR transcripts, unload ASR, then start QLoRA. Use Unsloth on the RTX 3070 or T4. Use Transformers + PEFT + bitsandbytes on the P100 with a CUDA/PyTorch build containing `sm60`; NF4 support alone does not establish that every kernel in a training stack supports that GPU. Unsloth documents compute capability 7.0 as its minimum, while the P100 is 6.0. [Unsloth requirements](https://unsloth.ai/docs/get-started/fine-tuning-for-beginners/unsloth-requirements), [bitsandbytes hardware/build table](https://huggingface.co/docs/bitsandbytes/main/en/installation).

| Setting | RTX 3070 8GB starting profile | One T4 / P100 16GB starting profile |
|---|---|---|
| Quantization | NF4 4-bit, double quantization | Same |
| LoRA rank / alpha | 8 / 16 | 16 / 32 |
| Target modules | `q_proj,k_proj,v_proj,o_proj` | Those four + `gate_proj,up_proj,down_proj` |
| LoRA dropout / bias | 0.0 / none | Same |
| Max sequence length | 1,024 | 2,048 |
| Microbatch / accumulation | 1 / 16 | 1 / 16 |
| Effective batch, one GPU | 16 | 16 |
| Learning rate | `1e-4` | `1e-4` |
| Schedule / warmup | cosine / 5% | Same |
| Optimizer | `paged_adamw_8bit` | Same |
| Weight decay / max grad norm | 0 / 1.0 | Same |
| Epochs | Up to 2; select using held-out executions | Same |
| Checkpointing / KV cache | Enabled / disabled during training | Same |
| Precision | BF16 if supported | FP16 on T4/P100 |
| Seeds | 42 for Python/NumPy/PyTorch/data | Same |

Use Linux/WSL for a consistent CUDA setup. Do not install FlashAttention-2 as a universal requirement: older cards need compatible alternatives; the P100 PEFT reference uses eager attention. Check runtime GPU capability and binary architecture support before launching a long session. Preserve the successful package/CUDA versions in a lock file. The training and A30 inference environments may use separate locks.

`train_lora.py` implements both loading paths, target-token masking, variable-length padding, the hyperparameters above, checkpoint resume, and a peak-memory report. It raises on overlength rows instead of silently truncating. Run it after creating the causal JSONL rows and downloading an eligible model snapshot:

```bash
python train_lora.py --backend unsloth --profile 8gb \
  --model /models/qwen3-4b-pinned --train train_steps.jsonl \
  --valid valid_steps.jsonl --output runs/lifemate

# A P100 uses the ordinary PEFT path in an sm60-compatible environment.
python train_lora.py --backend peft --profile 16gb \
  --model /models/qwen3-4b-pinned --train train_steps.jsonl \
  --valid valid_steps.jsonl --output runs/lifemate
```

The 8GB profile requires the actual prompt to fit 1,024 tokens. If it does not, improve the lossless prompt projection, profile 2,048 with the same low rank, or use the 1.5B fallback. Training on arbitrarily truncated schemas to retain a 4B model defeats the purpose. Do not promise 4B/2K training on every 8GB setup.

Budget estimates, not measurements:

| Profile | Expected planning range for peak VRAM | Assumed processed tokens/s | Time for a 6M-token epoch |
|---|---:|---:|---:|
| 3070, Unsloth, r8 attention, 1K | about 5.5–7.8 GiB | 150–300 | 5.6–11.1 h |
| One T4, Unsloth, r16 all-linear, 2K | about 8–13 GiB | 80–180 | 9.3–20.8 h |
| P100, PEFT/eager, r16 all-linear, 2K | about 10–15.5 GiB | 30–80 | 20.8–55.6 h |

These ranges depend on actual lengths, fused-loss availability, library versions, and non-quantized embeddings. They are capacity-planning assumptions, not hardware benchmark results. Measure the first 50–100 warmed-up steps and replace them using:

```text
epoch_seconds = actual_processed_tokens / measured_processed_tokens_per_second
```

Count padded input plus target tokens, not just supervised answer tokens. Evaluation and checkpointing add overhead. Free Kaggle availability/session limits vary; save optimizer/scheduler state and resume across sessions. Two T4s are separate 16GB memories. Start with one card; if ordinary PEFT DDP is validated later, use accumulation 8 per card to retain an effective batch of 16. It does not create a single 32GB address space or guarantee twice the speed.

Use held-out action/state success to choose checkpoints; low teacher-forced loss can coexist with bad tool grounding. First compare clean-only versus clean+actual-ASR, then add negatives, then modest paraphrases. Do not perform broad rank/LR sweeps until those error sources are understood. Unsloth documents QLoRA, gradient checkpointing, and adapter module choices; the exact values here are proposed task settings, not claims of a universally optimal recipe. [Unsloth LoRA guide](https://unsloth.ai/docs/get-started/fine-tuning-llms-guide/lora-hyperparameters-guide).

5. **Deterministic inference and the 30-second budget**

Preload both models once per process. On the A30, merge the selected adapter into BF16 weights before packaging; merge on CPU or a sufficiently large training machine, not by trying to expand every weight inside an 8GB training allocation. Start with BF16 LLM inference rather than adding an untested deployment quantizer.

At 16,384 tokens, Qwen's BF16 KV cache for one sequence is approximately:

```text
2 * 36 layers * 8 KV heads * 128 head_dim * 16,384 tokens * 2 bytes
= 2,415,919,104 bytes = 2.25 GiB
```

Base LLM weights are about 7.49 GiB and ASR weights about 1.51 GiB, before workspaces/activations. The pair is plausible on 24GB, but constrain the LLM allocator so it leaves space for ASR. Start with `gpu_memory_utilization=0.65`, one sequence, and an explicit 16,384 total input-plus-output context cap. Profile after both models are loaded. A large native model context does not authorize using it in this competition; cap runtime configuration and prompt construction to 16K.

The structured decoding API below uses the documented `StructuredOutputsParams` interface. Pin a vLLM version supporting it, such as the documented 0.11.2 API, and smoke-test the actual catalog. Do not mix old `guided_json` examples with a newer API. [Structured-output documentation](https://docs.vllm.ai/en/v0.11.2/features/structured_outputs/).

```python
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

llm = LLM(
    model=MERGED_LLM_LOCAL, dtype="bfloat16", seed=42,
    max_model_len=16384, max_num_seqs=1,
    gpu_memory_utilization=0.65, enable_prefix_caching=True,
    enforce_eager=True, generation_config="vllm",
)
params = SamplingParams(
    temperature=0.0, top_p=1.0, top_k=-1, seed=42,
    repetition_penalty=1.0, max_tokens=256,
    structured_outputs=StructuredOutputsParams(json=decision_schema(tools)),
)
out = llm.generate([prompt], params, use_tqdm=False)[0]
if out.outputs[0].finish_reason != "stop":
    raise ValueError("incomplete generation: do not execute")
decision = json.loads(out.outputs[0].text)
```

A grammar constrains syntax and supported schema structure. It does not guarantee correct names, times, amounts, reference provenance, or a complete output when the token/time limit is reached. Compile grammar variants during initialization for distinct installed-tool sets where possible; cache compilation by schema hash, not by hidden state. Reject malformed/truncated output before any environment call.

Use the following execution order:

```text
create exactly one ToolEnv
transcribe current audio and any required earlier user audio
filter installed schemas; build context using the sample's current_time/timezone
generate one next decision
check permission, genuine clarification, ID provenance, and duplicate allowance
env.validate(name, args)
if valid: env.call(name, args), observe result, continue
if invalid: repair locally; ask only for genuinely unresolved information
finish: submit env.get_tool_calls() and env.get_state_hash() from this env
```

`reference_controller.py` implements this boundary and uses only `validate`, `call`, `get_tool_calls`, and `get_state_hash`. Its two dataset-specific hooks are explicit:

- `result_exports`: map each relevant tool to exact result paths exporting IDs, such as `smart_home.devices -> devices.*.id` if the actual status result has that shape. Learn the paths from train traces/catalog documentation, never environment files. Successful creation tools may also export an ID for subsequent actions.
- `ask_audit`: check that a proposed question concerns an unresolved semantic argument after available context/history/defaults/discovery have been considered. This is not a generic schema validator. Implement typed slot resolvers and train the policy's clarification behavior; retain this explicit interface rather than pretending syntactic validation solves intent understanding.

The reference's recursive provenance walker covers direct object/array `x-ref` fields. Before production, audit the real catalog for `$ref` or combinator-based reference constraints and implement those paths or reject unsupported schema constructs. Result shapes, `x-one-of` semantics, and time/default rules must be bound to the supplied package; no universal extractor can infer them perfectly from field names.

Preflight examples:

- A proposed `device_id` absent from observed result IDs causes a local rejection and a discovery step; no invented ID is tested with `env.call`.
- A missing `to` field that is available as an explicitly requested home address causes a local repair, not `ask_missing_info`.
- A truly absent destination causes a validated meta-call with the intended tool and only the unresolved parameters.
- A wrong type, invalid enum, forbidden tool, or ambiguous `x-one-of` is repaired through the specific schema/semantic rule. Do not convert every validation error into a question.
- After a successful light operation and an unresolved ride request, keep the light call and issue the clarification. Independent executable goals can be completed before the question; a question is not automatically a rollback or a reason to drop earlier calls.

Normalize relative dates using `context.current_time` and its timezone, never the machine clock. Normalize money/phone/date fields with typed parsers, preserving exact literal content for free-text writes. Resolve Vietnamese names by normalized exact match, then accent-insensitive/token matching; choose only a unique candidate supported by the request. Numeric amounts or account/phone identities should not be recovered by unconstrained fuzzy matching. `x-match: fuzzy` is a scoring allowance for designated text fields, not permission to improvise critical entities.

For loop prevention, reject a repeated read with identical arguments and no intervening mutation; reuse its already observed result. Allow a refreshed read after a write. Reject identical writes exceeding explicit goal multiplicity. If the user clearly requests two identical transfers, the allowance is two, established from that request; blind global deduplication would be wrong. Canonicalize argument key order for signatures, but do not case-fold IDs or rewrite content. Limit local repair to two rejected proposals per sample initially; cap calls/proposals based on training stress tests. The reference starts at 24 calls/32 proposals, which are guardrails to tune, not evidence that all tasks finish within those limits.

The simplest synchronous `llm.generate` example has only a cooperative deadline. A wall-clock check before generation does not interrupt an overlong native call. For strict deployment, use a persistent asynchronous generation engine and cancel the outstanding request at the remaining deadline:

```python
import asyncio
import time

async def generate_before(engine, prompt, params, request_id, deadline):
    async def consume():
        final = None
        async for result in engine.generate(prompt, params, request_id):
            final = result
        return final
    try:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("sample deadline")
        return await asyncio.wait_for(consume(), timeout=remaining)
    except (TimeoutError, asyncio.CancelledError):
        await engine.abort(request_id)
        raise
```

Bind this to a persistent event loop or a dedicated inference worker; do not create/reload the model per action. API details must match the pinned version. Cancelling the generator prevents a partial JSON action from reaching `env.call`. A bounded ASR worker and the same sample-wide deadline are also needed if audio duration is not safely bounded. [vLLM asynchronous engine API](https://docs.vllm.ai/en/v0.7.0/api/engine/async_llm_engine.html).

Set a target of 26 seconds for decisions/execution and reserve the remaining time for finalization and jitter. Count environment creation, all required history ASR, parsing, validation, grammar compilation misses, and hash/submission serialization. Start with 256 output tokens per decision and a sample-wide budget around 1,024 generated tokens; allow longer content-bearing actions only after profiling shows they fit. Count tokens in the backend, not just controller rounds. Never execute a prefix of a truncated action. A cap can cause an incomplete task and a wrong hash, so report cap hits rather than claiming they are correct fallback answers.

An illustrative latency budget for short commands is:

| Work | Target allocation |
|---|---:|
| All ASR needed for the sample | 4 s |
| All prompt prefill / controller / tool work | 5 s |
| Generated JSON, e.g. 850 tokens at an assumed 50 tokens/s | 17 s |
| Finalization / margin | 4 s |

These are allocations, not A30 measurements. For the measured workload use `T = T_ASR + sum(T_prefill + generated_tokens / decode_rate + T_tool) + T_finalize`. Long audio, many devices, long email bodies, and multi-turn audio histories can exceed this budget; no universal less-than-30-second guarantee follows from model size. Measure maximum as well as p50/p95/p99 on held-out train. Reduce verbose output, retain useful KV prefixes, or choose the smaller LLM if the slow cases do not fit. If a sample must stop, emit the actual partial call log/hash without fabricating completion; the resulting score may be zero.

At startup, fix Python, NumPy, PyTorch, and engine seeds; set `PYTHONHASHSEED=42` before launching Python, `CUBLAS_WORKSPACE_CONFIG=:4096:8`, disable cuDNN benchmarking, and use greedy ASR/LLM decoding. Run one sample at a time in a fixed order with fixed cache/scheduling settings. Temperature zero alone is not proof of identical GPU output. Pin GPU architecture, runtime, model/tokenizer revisions, library versions, locale/timezone behavior, and normalization code. Re-run the same inference configuration and compare canonical tool calls and hashes. vLLM documents reproducibility limits across hardware and versions. [vLLM reproducibility](https://docs.vllm.ai/en/latest/usage/reproducibility/).

The final runner imports the organizer library for the active split before model inference, creates one environment per item, and writes only the expected submission fields:

```python
import json
import sys
from pathlib import Path
from reference_controller import infer

ROOT, SPLIT = Path("/data"), "private_test"  # assumes /data/private_test/
sys.path.insert(0, str(ROOT / SPLIT))
from zaic_tools import ToolEnv

with (ROOT / SPLIT / f"{SPLIT}.jsonl").open(encoding="utf-8") as fin, \
     Path("result/submission.jsonl").open("w", encoding="utf-8") as fout:
    for line in fin:
        item = json.loads(line)
        # controller_for uses the active split catalog and sample permissions.
        record = infer(item, root=ROOT, split=SPLIT, env_factory=ToolEnv,
                       transcribe=asr_adapter, controller=controller_for(item),
                       decide=deadline_aware_policy)
        fout.write(json.dumps(record, ensure_ascii=False) + "\n")
```

Create the output directory before opening it. Reconcile the `/data` nesting and entrypoint with the organizers' separate Docker instructions; those were not included in the pasted brief. Do not ship a train-version `zaic_tools` that shadows the mounted private version. The ASR adapter must handle the actual history record structure; test earlier user turns without replaying their actions. Models and the result-ID/semantic adapters are intentionally not supplied by the reference runner.

Bundle local model/tokenizer/CT2 files and all wheels/shared libraries; set `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`. Test the frozen image with networking disabled and an empty model cache. Keep public/private labels and development-only state inspection out of the image. At inference, never use `get_state`, `states`, `Executor`, `Simulator`, environment cloning, a dry-run write, or a second environment to evaluate alternatives. Use `validate` for syntax preflight; a successfully validated action can still be semantically wrong.

Develop and select on the grouped training holdout. Do not create public/private labels manually or with another model, and do not use test predictions as pseudo-labels for tuning. Track ASR entity/number accuracy, permission errors, ungrounded references, clarification precision/recall, invalid executed calls, final-state success, call F1, latency tails, and cap hits. If train labels contain only changed apps, do not hash that partial dictionary and call it the gold environment hash. Use the official evaluator when available; otherwise compare predicted full app state against an expected state constructed from the permitted training initial state plus gold changed apps, clearly marking this as a development proxy.

Run the supplied local checks with:

```bash
python -m unittest discover -s lifemate -p 'test_*.py' -v
python lifemate/budget_audit.py
```

The tests use a mock environment and its own hash solely to check controller behavior. They do not claim compatibility with the organizer's unknown hashing or scoring implementation. Before freezing, the required integration measurements are the actual schema compression ratio, catalog/result-adapter coverage, GPU peak allocation, held-out execution score, and repeatable end-to-end timing on the scoring configuration.
