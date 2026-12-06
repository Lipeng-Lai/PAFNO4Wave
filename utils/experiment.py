from __future__ import annotations

from datetime import datetime
import os
from pathlib import Path
import sys

import torch
from omegaconf import OmegaConf
from torch.optim import Adam, AdamW

from configs.get_config import get_config
from models import build_model
from utils.checkpoint import load_checkpoint
from utils.datasets import OpenFWIDataset, OverthrustDataset
from utils.logger import Logger
from utils.lr import build_scheduler
from utils.training import build_loaders, run_training, seed_everything

ROOT = Path(__file__).resolve().parents[1]


def _resolve_repository_path(path: str | Path) -> Path:
    """Resolve a configured path relative to the PAFNO4Wave repository."""
    path = Path(str(path)).expanduser()
    return path if path.is_absolute() else ROOT / path


def launch(config_path: Path, dataset_name: str, autoregressive: bool) -> None:
    config = get_config(config_path)
    output_dir = _resolve_repository_path(config.train.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config.train.output_dir = str(output_dir)
    for key in ("base_path", "stats_path"):
        if key in config.data:
            config.data[key] = str(_resolve_repository_path(config.data[key]))
    timestamp = datetime.now().strftime("%Y_%m_%d_%H%M")
    OmegaConf.save(config, output_dir / f"{timestamp}_config.yaml")
    sys.stdout = Logger(str(output_dir / f"{timestamp}_runlog.txt"), sys.stdout)
    sys.stderr = sys.stdout
    seed_everything(int(config.train.seed))

    if dataset_name == "openfwi":
        dataset_class = OpenFWIDataset
    elif dataset_name == "overthrust":
        dataset_class = OverthrustDataset
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}")
    expected_in = (
        int(config.data.history_steps) + 1
        if autoregressive
        else (2 if dataset_name == "openfwi" else 1)
    )
    expected_out = 1 if autoregressive else int(config.data.nt)
    if (
        int(config.model.in_channels) != expected_in
        or int(config.model.out_channels) != expected_out
    ):
        raise ValueError(
            f"Channel mismatch: model=({config.model.in_channels},{config.model.out_channels}), "
            f"expected=({expected_in},{expected_out})"
        )

    train_loader, val_loader = build_loaders(dataset_class, config, autoregressive)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda" and bool(config.train.get("allow_tf32", False)):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        print("Enabled A100 TF32 and cuDNN benchmark")
    print(f"device={device}; dataset={dataset_name}; autoregressive={autoregressive}")
    model = build_model(config).to(device)
    if bool(config.train.get("parallel", False)) and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
    model, start_epoch = load_checkpoint(model, config, device)
    weight_decay = float(config.train.adam.get("weight_decay", 0.0))
    optimizer_class = AdamW if weight_decay else Adam
    optimizer = optimizer_class(
        model.parameters(),
        lr=float(config.train.adam.learning_rate),
        weight_decay=weight_decay,
    )
    scheduler = build_scheduler(optimizer, config)
    run_training(
        model,
        optimizer,
        scheduler,
        train_loader,
        val_loader,
        device,
        config,
        start_epoch,
        autoregressive,
    )
