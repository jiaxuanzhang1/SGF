"""SGF composition; stage 1 learns the projector, stage 2 learns visual LoRA."""
from contextlib import nullcontext

import torch
from torch import nn
import torch.nn.functional as F

from .clip_encoder import load_metaclip, encode_condition, attach_visual_lora, visual_lora_state
from .infinity_backbone import InfinityBackbone
from .projector import SequenceProjector
from loss.reconstruction import reconstruction_loss
from loss.margin import margin_regularization, margin_is_active


class SGF(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.stage = config.training.stage
        self.backbone = InfinityBackbone(config.infinity)
        self.clip_model = load_metaclip(config.clip.model_name_or_path)
        self.projector = SequenceProjector(
            self.clip_model.visual_projection.out_features,
            config.projector.hidden_dim, 2048, config.projector.cond_tokens,
        )
        if self.stage == "stage2":
            attach_visual_lora(self.clip_model, config.lora)
        self.clip_model.requires_grad_(False)
        self.projector.requires_grad_(self.stage == "stage1")
        if self.stage == "stage2":
            for name, parameter in self.clip_model.vision_model.named_parameters():
                parameter.requires_grad_("lora_" in name)
        self.register_buffer("clip_mean", torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("clip_std", torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1), persistent=False)
        self.train()

    def lora_state_dict(self):
        return visual_lora_state(self.clip_model) if self.stage == "stage2" else {}

    def forward(self, images, scales):
        images = images.float()
        clip_images = F.interpolate(images, size=(224, 224), mode="bicubic", align_corners=False)
        clip_images = (clip_images - self.clip_mean) / self.clip_std
        context = torch.no_grad() if self.stage == "stage1" else nullcontext()
        with context:
            features = encode_condition(self.clip_model, clip_images, self.config.projector.cond_tokens)
        conditions = self.projector(features)
        inputs, targets, schedule = self.backbone.supervision(images * 2 - 1, scales)
        logits = self.backbone(conditions, inputs, schedule)
        positive, metrics = reconstruction_loss(logits, targets, schedule)
        total = positive
        reg = self.config.margin_regularization
        active = margin_is_active(reg, self.stage, scales)
        hinge = positive.new_zeros(())
        if active:
            if images.shape[0] < 2:
                raise ValueError("Margin regularization needs at least two images per microbatch.")
            negative_logits = self.backbone(conditions.roll(1, dims=0), inputs, schedule)
            negative, _ = reconstruction_loss(negative_logits, targets, schedule)
            hinge = margin_regularization(positive, negative, reg.margin)
            total = total + reg.weight * hinge
            metrics["loss_mismatched_ce"] = negative
        metrics.update({
            "loss_margin": hinge, "margin_active": positive.new_tensor(float(active)),
            "loss_total": total, "active_scales": positive.new_tensor(scales),
        })
        return {"loss": total, "metrics": metrics}
