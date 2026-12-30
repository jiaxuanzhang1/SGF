"""Frozen Infinity-2B and its full-schedule bitwise supervision."""
import torch
from torch import nn

from model.infinity.models.bsq_vae.vae import vae_model
from model.infinity.models.bitwise_self_correction import BitwiseSelfCorrection
from model.infinity.models.infinity import Infinity
from .multiscale import image_scale_schedule, select_scale_prefix, ensure_prefix_rope


def load_transformer_weights(model, path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if "trainer" in state:
        trainer = state["trainer"]
        state = trainer.get("gpt_fsdp", trainer.get("gpt_ema_fsdp", trainer))
    if "state_dict" in state:
        state = state["state_dict"]
    cleaned = {}
    for key, value in state.items():
        for prefix in ("module.", "_orig_mod.", "gpt.", "gpt_wo_ddp."):
            if key.startswith(prefix):
                key = key[len(prefix):]
        cleaned[key] = value
    # Missing frozen weights must not silently leave a randomly initialized teacher.
    model.load_state_dict(cleaned, strict=True)


class InfinityBackbone(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.vae = vae_model(
            config.vae_path, schedule_mode="dynamic", codebook_dim=32,
            codebook_size=2**32, patch_size=16,
            encoder_ch_mult=[1, 2, 4, 4, 4], decoder_ch_mult=[1, 2, 4, 4, 4],
            test_mode=True,
        )
        self.transformer = Infinity(
            vae_local=self.vae, depth=32, embed_dim=2048, num_heads=16,
            mlp_ratio=4, block_chunks=8, drop_path_rate=0.1,
            text_channels=2048, text_maxlen=512, shared_aln=True,
            cond_drop_rate=0.0, raw_scale_schedule=None,
            checkpointing="full-block", customized_flash_attn=False,
            fused_norm=True, pad_to_multiplier=128, use_flex_attn=False,
            add_lvl_embeding_only_first_block=1, use_bit_label=1,
            rope2d_each_sa_layer=1, rope2d_normalized_by_hw=2,
            pn="0.25M", apply_spatial_patchify=0,
            inference_mode=False, train_h_div_w_list=[1.0],
        )
        load_transformer_weights(self.transformer, config.transformer_path)
        self.quantizer = BitwiseSelfCorrection(self.vae)
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        # Frozen dropout must stay disabled, but conditioning still needs gradients.
        return super().train(False)

    @torch.no_grad()
    def supervision(self, images, scales):
        full_schedule = image_scale_schedule(images)
        raw, _, _ = self.vae.encode_for_raw_features(images, scale_schedule=full_schedule)
        inputs, targets = self.quantizer.flip_requant(full_schedule, raw)
        inputs, targets, schedule = select_scale_prefix(inputs, targets, full_schedule, scales)
        ensure_prefix_rope(self.transformer, full_schedule, schedule)
        return inputs, targets, schedule

    def forward(self, conditions, inputs, schedule):
        conditions = conditions.float()
        batch, length, channels = conditions.shape
        packed = (
            conditions.reshape(batch * length, channels).contiguous(), [length] * batch,
            torch.arange(batch + 1, dtype=torch.int32, device=conditions.device) * length,
            length,
        )
        return self.transformer(packed, inputs, scale_schedule=schedule)
