"""Deterministically shuffled CC3M WebDataset shards, without text conditioning."""
from functools import partial
import random

from datasets import load_dataset
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision.transforms import Compose, InterpolationMode, RandomResizedCrop, ToTensor


def to_rgb(image):
    return image.convert("RGB")


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def decode(sample, transform):
    return {"image": transform(sample["jpg"])}


def collate(samples):
    return {"image": torch.stack([sample["image"] for sample in samples])}


def build_dataloader(config):
    transform = Compose([
        RandomResizedCrop(config.img_size, scale=(0.9, 1.0), interpolation=InterpolationMode.BICUBIC),
        to_rgb, ToTensor(),
    ])
    data = load_dataset(
        "webdataset", data_files={"train": f"{config.img_dir}/cc3m-train-*.tar"},
        split="train", streaming=True,
    ).shuffle(buffer_size=2000, seed=config.seed)
    data = data.map(partial(decode, transform=transform), remove_columns=["__key__", "__url__"])
    options = {}
    if config.num_workers:
        options.update(persistent_workers=config.persistent_workers, prefetch_factor=config.prefetch_factor)
    return DataLoader(
        data, batch_size=config.train_batch_size, num_workers=config.num_workers,
        pin_memory=config.pin_memory, collate_fn=collate, drop_last=True,
        generator=torch.Generator().manual_seed(config.seed), worker_init_fn=seed_worker,
        **options,
    )
