"""Normalize deserialized bitsandbytes state without resetting its moments."""


def normalize_restored_bnb_state(optimizer):
    import torch
    while hasattr(optimizer, "optimizer"):
        optimizer = optimizer.optimizer
    if not hasattr(optimizer, "is_paged"):
        return 0
    if optimizer.is_paged:
        raise ValueError("Resume with --optim adamw_8bit; serialized UVM storage is not managed memory")
    copied = 0
    for parameter, state in optimizer.state.items():
        for key, value in list(state.items()):
            if isinstance(value, torch.Tensor) and getattr(value, "is_paged", False):
                # torch.load restores Tensor attributes, but not CUDA's managed
                # allocation. Keep exact values/dtype in a fresh ordinary GPU
                # allocation and drop stale is_paged/page_deviceid attributes.
                state[key] = value.detach().to(device=parameter.device, copy=True)
                copied += 1
    return copied
