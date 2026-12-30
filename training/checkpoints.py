"""Checkpoint saving and loading for SGF projector and visual LoRA weights."""
from pathlib import Path

from omegaconf import OmegaConf
import torch


def load_projector(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if "projector" not in checkpoint:
        raise ValueError("Initialization requires a stage-1 checkpoint containing 'projector'.")
    if checkpoint.get("stage", "stage1") != "stage1":
        raise ValueError("Stage-2 initialization requires a stage-1 projector checkpoint.")
    model.projector.load_state_dict(checkpoint["projector"], strict=True)


def cpu_state(state):
    return {key: value.detach().cpu() for key, value in state.items()}


def save_checkpoint(model, optimizer, scheduler, config, step, epoch, lora_only=False):
    root = Path(config.training.output_dir)
    payload = {
        "global_step": step, "stage": config.training.stage,
        "config": OmegaConf.to_container(config, resolve=True),
        "lora": cpu_state(model.lora_state_dict()),
    }
    if lora_only:
        target = root / "lora_weights" / f"lora-step-{step}.pt"
    else:
        target = root / f"checkpoint-{step}.pt"
        payload.update(
            projector=cpu_state(model.projector.state_dict()), epoch=epoch,
            optimizer=optimizer.state_dict(), lr_scheduler=scheduler.state_dict(),
        )
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(target)
    return target
