"""Analytical count from the published Qwen3-4B-Instruct-2507 config.

The final deployment should ALSO count unique parameters in the loaded,
unquantized models on the meta device; quantized tensor storage is not a
parameter count. The Whisper allowance below rounds its 809M card size UP
to a deliberately conservative 820M.
"""
import json


def audit():
    h, f, q, kv, d, layers, vocab = 2560, 9728, 32, 8, 128, 36, 151936
    attention = h * (q * d) * 2 + h * (kv * d) * 2
    mlp = 3 * h * f
    norms = 2 * h + 2 * d
    base = vocab * h + layers * (attention + mlp + norms) + h
    dims = [(h, q*d), (h, kv*d), (h, kv*d), (q*d, h)]
    attn_r8 = layers * 8 * sum(a+b for a, b in dims)
    all_r16 = layers * 16 * (sum(a+b for a, b in dims) + 3*(h+f))
    asr_upper_allowance = 820_000_000
    report = {"llm_unique_parameters": base, "attention_lora_r8": attn_r8,
              "all_linear_lora_r16": all_r16,
              "asr_conservative_allowance": asr_upper_allowance,
              "total_upper_budget": base + all_r16 + asr_upper_allowance}
    assert base < 5_000_000_000
    assert report["total_upper_budget"] < 6_000_000_000
    return report


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
