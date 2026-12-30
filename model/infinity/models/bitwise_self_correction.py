"""Infinity teacher forcing with the noise-free settings used by SGF.

Derived from FoundationVision Infinity; see licenses/Infinity-LICENSE.
"""
import torch
import torch.nn.functional as F


class BitwiseSelfCorrection:
    def __init__(self, vae):
        self.vae = vae

    def flip_requant(self, scale_schedule, raw_features):
        with torch.amp.autocast('cuda', enabled=False):
            batch = raw_features.shape[0]
            codes = raw_features.unsqueeze(2) if raw_features.ndim == 4 else raw_features
            cumulative = 0
            targets, inputs = [], []
            for index, shape in enumerate(scale_schedule):
                residual = codes - cumulative
                if index != len(scale_schedule) - 1:
                    residual = F.interpolate(
                        residual, size=shape, mode=self.vae.quantizer.z_interplote_down,
                    ).contiguous()
                quantized, _, bits, _ = self.vae.quantizer.lfq(residual)
                targets.append(bits.reshape(batch, -1, self.vae.codebook_dim))
                cumulative = cumulative + F.interpolate(
                    quantized, size=scale_schedule[-1], mode=self.vae.quantizer.z_interplote_up,
                ).contiguous()
                if index < len(scale_schedule) - 1:
                    next_input = F.interpolate(
                        cumulative, size=scale_schedule[index + 1], mode=self.vae.quantizer.z_interplote_up,
                    ).contiguous()
                    inputs.append(next_input.reshape(*next_input.shape[:2], -1).permute(0, 2, 1))
            return torch.cat(inputs, dim=1), targets
