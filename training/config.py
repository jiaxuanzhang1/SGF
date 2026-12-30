"""Portable configuration and fail-fast local asset checks."""
import argparse
from pathlib import Path

from omegaconf import OmegaConf

from .schedules import validate_boosting, validate_save_schedule

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path, overrides=()):
    path = Path(path).resolve()
    config = OmegaConf.load(path)
    OmegaConf.set_struct(config, True)
    config = OmegaConf.merge(config, OmegaConf.from_dotlist(list(overrides)))
    OmegaConf.resolve(config)
    for key in (
        "training.output_dir", "training.init_from_checkpoint", "data.img_dir",
        "clip.model_name_or_path", "infinity.transformer_path", "infinity.vae_path",
    ):
        value = OmegaConf.select(config, key)
        if value:
            value = Path(value).expanduser()
            OmegaConf.update(config, key, str(value if value.is_absolute() else PROJECT_ROOT / value))
    return config


def validate_config(config, stage, check_files=False):
    train = config.training
    if train.stage != stage:
        raise ValueError(f"Expected {stage}, found {train.stage} in config.")
    if config.clip.family != "metaclip" or config.clip.image_size != 224 or config.data.img_size != 512:
        raise ValueError("Supported setup: MetaCLIP-L/14-224, 512px square training crops.")
    if train.max_train_steps < 1 or train.gradient_accumulation_steps < 1:
        raise ValueError("Update and gradient accumulation counts must be positive.")
    if train.mixed_precision not in {"bf16", "no"}:
        raise ValueError("Use mixed_precision=bf16 or no.")
    if config.data.num_workers < 0 or config.data.train_batch_size < 1:
        raise ValueError("Invalid data loader batch size or worker count.")
    if config.projector.hidden_dim < 1 or config.projector.cond_tokens < 1:
        raise ValueError("Projector dimensions must be positive.")
    reg = config.margin_regularization
    if reg.weight < 0 or reg.margin < 0:
        raise ValueError("Margin regularization parameters must be nonnegative.")
    if stage == "stage1":
        if train.init_from_checkpoint:
            raise ValueError("Stage 1 starts with a fresh projector; initialization checkpoints are stage 2 only.")
        if reg.enabled and config.data.train_batch_size < 2:
            raise ValueError("Margin regularization needs microbatch size >= 2.")
    elif reg.enabled:
        raise ValueError("Margin regularization is used only in stage 1.")
    validate_boosting(config.hierarchical_boosting)
    validate_save_schedule(train.checkpointing_steps, train.checkpointing_schedule)
    validate_save_schedule(train.lora_checkpointing_steps, train.lora_checkpointing_schedule)
    if config.optim.learning_rate <= 0 or not 0 <= config.optim.min_lr_ratio <= 1:
        raise ValueError("Invalid learning rate or minimum learning rate ratio.")
    if config.optim.lr_warmup_steps < 0 or config.optim.max_grad_norm <= 0:
        raise ValueError("Warmup must be nonnegative and gradient clipping norm positive.")
    if not check_files:
        return
    paths = {
        "MetaCLIP directory": config.clip.model_name_or_path,
        "Infinity checkpoint": config.infinity.transformer_path,
        "VAE checkpoint": config.infinity.vae_path,
    }
    for name, value in paths.items():
        if not Path(value).exists():
            raise FileNotFoundError(f"{name} not found: {value}")
    clip = Path(config.clip.model_name_or_path)
    if not (clip / "config.json").is_file():
        raise FileNotFoundError(f"Expected a Hugging Face CLIP directory with config.json: {clip}")
    if not any(Path(config.data.img_dir).glob("cc3m-train-*.tar")):
        raise FileNotFoundError(f"No CC3M shards found: {config.data.img_dir}/cc3m-train-*.tar")
    if stage == "stage2" and not Path(train.init_from_checkpoint).is_file():
        raise FileNotFoundError("Stage 2 requires --init-from-checkpoint pointing to a stage-1 checkpoint.")


def main():
    parser = argparse.ArgumentParser(description="SGF training: MetaCLIP-L/14-224")
    parser.add_argument("--stage", required=True, choices=("stage1", "stage2"))
    parser.add_argument("--config")
    parser.add_argument("--output-dir")
    parser.add_argument("--init-from-checkpoint")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true", help="Validate and print config without loading assets.")
    parser.add_argument("--check", action="store_true", help="Also check local asset paths; do not train.")
    args = parser.parse_args()
    stage = args.stage
    config_path = args.config or PROJECT_ROOT / f"train_configs/metaclip_l_224_{stage}.yaml"
    config = load_config(config_path, args.set)
    for key, value in (("output_dir", args.output_dir), ("init_from_checkpoint", args.init_from_checkpoint)):
        if value is not None:
            config.training[key] = str(Path(value).expanduser().resolve())
    validate_config(config, stage, check_files=not args.dry_run)
    if args.dry_run or args.check:
        print(OmegaConf.to_yaml(config))
        print("Configuration valid" + ("; local paths verified." if args.check and not args.dry_run else "."))
        return
    from .engine import run_training
    run_training(config)


if __name__ == "__main__":
    main()
