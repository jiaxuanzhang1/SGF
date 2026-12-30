"""Single-GPU training shared by the two SGF stages."""
from collections import defaultdict
import json
import logging
from pathlib import Path

from accelerate import Accelerator
from accelerate.utils import GradientAccumulationPlugin
from omegaconf import OmegaConf
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm.auto import tqdm

from dataloader.cc3m import build_dataloader
from model.sgf.sgf import SGF
from .checkpoints import load_projector, save_checkpoint
from .reproducibility import configure_reproducibility
from .schedules import active_scales, cosine_scheduler, should_save

logger = logging.getLogger(__name__)


def validate_gradients(model):
    grads = [name for name, parameter in model.named_parameters() if parameter.grad is not None]
    if not grads:
        raise RuntimeError("No trainable gradients reached the model.")
    allowed = "projector." if model.stage == "stage1" else "clip_model.vision_model."
    for name in grads:
        if not name.startswith(allowed) or (model.stage == "stage2" and "lora_" not in name):
            raise RuntimeError(f"Unexpected gradient in {model.stage}: {name}")


def run_training(config):
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    train = config.training
    output = Path(train.output_dir)
    # A rerun must not mix events or replace an earlier experiment's checkpoints.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Output is not empty; choose a new --output-dir: {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("SGF training requires an available CUDA GPU and driver.")
    configure_reproducibility(train)
    accelerator = Accelerator(
        mixed_precision=train.mixed_precision,
        gradient_accumulation_plugin=GradientAccumulationPlugin(
            num_steps=train.gradient_accumulation_steps, sync_with_dataloader=False,
        ),
    )
    if accelerator.num_processes != 1:
        raise ValueError("SGF training expects single-GPU execution; use train_configs/accelerate_single.yaml.")
    output.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, output / "resolved_train_config.yaml")
    model = SGF(config).to(accelerator.device)
    if train.stage == "stage2":
        load_projector(model, train.init_from_checkpoint)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    logger.info("%s: %s trainable parameters", train.stage, f"{sum(p.numel() for p in parameters):,}")
    optimizer = torch.optim.AdamW(
        parameters, lr=config.optim.learning_rate,
        betas=(config.optim.adam_beta1, config.optim.adam_beta2),
        weight_decay=config.optim.adam_weight_decay, eps=config.optim.adam_epsilon,
    )
    loader = build_dataloader(config.data)
    scheduler = cosine_scheduler(
        optimizer, config.optim.lr_warmup_steps, train.max_train_steps, config.optim.min_lr_ratio,
    )
    model, optimizer, loader, scheduler = accelerator.prepare(model, optimizer, loader, scheduler)
    raw_model = accelerator.unwrap_model(model)
    global_step, epoch, microbatches = 0, 0, 0
    metrics = defaultdict(float)
    optimizer.zero_grad(set_to_none=True)
    progress = tqdm(total=train.max_train_steps, desc=train.stage)
    writer = SummaryWriter(output / "logs")
    try:
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as log:
            while global_step < train.max_train_steps:
                batches = 0
                for batch in loader:
                    batches += 1
                    scales = active_scales(config.hierarchical_boosting, global_step)
                    with accelerator.accumulate(model):
                        result = model(batch["image"], scales=scales)
                        loss = result["loss"]
                        if not torch.isfinite(loss):
                            raise FloatingPointError(f"Non-finite loss at update {global_step}.")
                        accelerator.backward(loss)
                        for name, value in result["metrics"].items():
                            metrics[name] += float(value.detach())
                        microbatches += 1
                        if accelerator.sync_gradients:
                            if global_step == 0:
                                validate_gradients(raw_model)
                            norm = accelerator.clip_grad_norm_(parameters, config.optim.max_grad_norm)
                            if not torch.isfinite(norm):
                                raise FloatingPointError(f"Non-finite gradients at update {global_step}.")
                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad(set_to_none=True)
                    if not accelerator.sync_gradients:
                        continue
                    global_step += 1
                    values = {name: value / microbatches for name, value in metrics.items()}
                    values.update(lr=scheduler.get_last_lr()[0], grad_norm=float(norm))
                    for name, value in values.items():
                        writer.add_scalar(name, value, global_step)
                    log.write(json.dumps({"step": global_step, **values}) + "\n")
                    log.flush()
                    progress.update(1)
                    progress.set_postfix(loss=f"{values['loss_total']:.4f}", scales=scales)
                    metrics.clear()
                    microbatches = 0
                    final = global_step == train.max_train_steps
                    if train.save_full_checkpoint and (final or should_save(
                        global_step, train.checkpointing_steps, train.checkpointing_schedule,
                    )):
                        logger.info("Saved %s", save_checkpoint(
                            raw_model, optimizer, scheduler, config, global_step, epoch,
                        ))
                    if train.stage == "stage2" and (final or should_save(
                        global_step, train.lora_checkpointing_steps, train.lora_checkpointing_schedule,
                    )):
                        logger.info("Saved %s", save_checkpoint(
                            raw_model, optimizer, scheduler, config, global_step, epoch, lora_only=True,
                        ))
                    if final:
                        break
                if not batches:
                    raise RuntimeError("The CC3M loader produced no complete microbatch.")
                epoch += 1
    finally:
        progress.close()
        writer.close()
        accelerator.end_training()
