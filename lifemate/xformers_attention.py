"""Training-only causal attention for singleton right-padded batches.

This avoids the quadratic math-SDPA fallback in Windows torch builds without
FlashAttention. No KV cache or packed/segmented sequences are accepted here.
"""


def register_xformers():
    from transformers import AttentionInterface
    import xformers.ops as xops
    def attention(module, query, key, value, attention_mask=None,
                  dropout=0.0, scaling=None, **kwargs):
        if query.shape[0] != 1 or query.shape[-2] != key.shape[-2]:
            raise ValueError("xformers training path requires B=1 and no KV cache")
        repeats = query.shape[1] // key.shape[1]
        if repeats > 1:
            key = key.repeat_interleave(repeats, dim=1)
            value = value.repeat_interleave(repeats, dim=1)
        # Collator uses right-padding only. Causal real-token outputs cannot
        # attend to trailing padding; padded-query positions have masked loss.
        result = xops.memory_efficient_attention(
            query.transpose(1, 2).contiguous(), key.transpose(1, 2).contiguous(),
            value.transpose(1, 2).contiguous(), attn_bias=xops.LowerTriangularMask(),
            p=dropout, scale=scaling)
        return result, None
    name = "lifemate_xformers"
    AttentionInterface.register(name, attention)
    return name
