"""Full-resolution quantization followed by an active scale prefix."""
from math import prod

import numpy as np
import torch

from model.infinity.utils.dynamic_resolution import dynamic_resolution_h_w, h_div_w_templates


def image_scale_schedule(images, resolution="0.25M"):
    ratio = images.shape[-2] / images.shape[-1]
    templates = np.asarray(h_div_w_templates)
    template = templates[np.argmin(np.abs(ratio - templates))]
    return [(1, int(h), int(w)) for _, h, w in dynamic_resolution_h_w[template][resolution]["scales"]]


def select_scale_prefix(inputs, targets_by_scale, full_schedule, scales):
    if not 1 <= scales <= len(full_schedule):
        raise ValueError(f"Invalid active scale count: {scales}.")
    schedule = full_schedule[:scales]
    input_length = sum(prod(scale) for scale in schedule[1:])
    targets = torch.cat(targets_by_scale[:scales], dim=1).contiguous().long()
    return inputs[:, :input_length].contiguous(), targets, schedule


def ensure_prefix_rope(model, full_schedule, schedule):
    grid = model.rope2d_freqs_grid
    key = str(tuple(schedule))
    if key in grid:
        return
    cache = grid[str(tuple(full_schedule))]
    length = sum(prod(scale) for scale in schedule)
    if cache.shape[4] < length:
        raise ValueError("RoPE cache does not cover the active tokens.")
    prefix = cache[:, :, :, :, :length, :].contiguous()
    padding = (-length) % model.pad_to_multiplier
    if padding:
        shape = list(prefix.shape)
        shape[4] = padding
        prefix = torch.cat((prefix, prefix.new_zeros(shape)), dim=4)
    grid[key] = prefix
