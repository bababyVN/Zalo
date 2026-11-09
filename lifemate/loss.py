"""Exact assistant-token causal CE without allocating prompt-length logits."""


def assistant_causal_loss(hidden, labels, lm_head, chunk_size=128):
    import torch
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint
    targets = labels[:, 1:]
    active = targets != -100
    selected_hidden = hidden[:, :-1, :][active]
    selected_labels = targets[active]
    if selected_labels.numel() == 0:
        raise ValueError("No supervised target tokens")
    loss = hidden.new_zeros((), dtype=torch.float32)
    def chunk_loss(states, target):
        return F.cross_entropy(lm_head(states).float(), target, reduction="sum")
    for start in range(0, selected_labels.numel(), chunk_size):
        states = selected_hidden[start:start+chunk_size]
        target = selected_labels[start:start+chunk_size]
        if torch.is_grad_enabled() and states.requires_grad:
            loss = loss + checkpoint(chunk_loss, states, target, use_reentrant=False)
        else:
            loss = loss + chunk_loss(states, target)
    return loss / selected_labels.numel()


def install_assistant_forward(model, dtype):
    """Patch before DDP wrapping so gradient synchronization sees forward()."""
    import types
    import torch
    def forward(self, input_ids=None, attention_mask=None, labels=None, **kwargs):
        if labels is None:
            raise ValueError("Training-only forward requires labels")
        base = self.get_base_model()
        if base.config.model_type not in {"qwen2", "qwen3"}:
            raise ValueError("Only Qwen2/Qwen3 supported")
        device = base.get_input_embeddings().weight.device
        with torch.autocast("cuda", dtype=dtype, enabled=device.type == "cuda"):
            hidden = base.model(input_ids=input_ids, attention_mask=attention_mask,
                                use_cache=False, return_dict=True).last_hidden_state
            loss = assistant_causal_loss(hidden, labels, base.get_output_embeddings())
        return {"loss": loss}
    model.forward = types.MethodType(forward, model)
