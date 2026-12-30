"""Bitwise cross entropy, averaged over batch, active tokens, and code bits."""
from math import prod

import torch.nn.functional as F


def reconstruction_loss(logits, targets, scale_schedule):
    if logits.ndim != 3 or targets.ndim != 3:
        raise ValueError("Expected logits [B,L,2D] and targets [B,L,D].")
    batch, length, channels = logits.shape
    bits = targets.shape[-1]
    lengths = [prod(scale) for scale in scale_schedule]
    if not lengths or min(lengths) <= 0 or sum(lengths) != length:
        raise ValueError("The scale schedule must cover exactly all logit tokens.")
    if targets.shape[:2] != (batch, length) or channels != 2 * bits:
        raise ValueError("Logits and bit targets have incompatible shapes.")
    per_token = F.cross_entropy(
        logits.reshape(batch, length, bits, 2).permute(0, 3, 1, 2),
        targets.long(), reduction="none",
    ).mean(dim=-1)
    total = per_token.mean()
    metrics = {"loss_ce_total": total}
    for scale, chunk in enumerate(per_token.split(lengths, dim=1), start=1):
        metrics[f"loss_scale_{scale}"] = chunk.mean()
        metrics[f"loss_token_count_scale_{scale}"] = total.new_tensor(chunk.shape[1])
    return total, metrics
