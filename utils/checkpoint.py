import glob
import os
import re
from collections import OrderedDict

import torch
import torch.nn as nn


def _epoch_number(path: str) -> int:
    match = re.search(r"epoch_(\d+)", path)
    return int(match.group(1)) if match else -1


def _state_dict(checkpoint):
    for key in ("state_dict", "model_state_dict", "model"):
        value = checkpoint.get(key) if isinstance(checkpoint, dict) else None
        if isinstance(value, dict):
            return value
    return checkpoint


def save_checkpoint(model: nn.Module, path) -> None:
    model = model.module if isinstance(model, nn.DataParallel) else model
    model = getattr(model, "_orig_mod", model)
    torch.save(model.state_dict(), path)


def load_checkpoint(model: nn.Module, config, device: torch.device):
    if not config.train.get("resume", False):
        print("Starting training from scratch (resume=False).")
        return model, 0

    pattern = os.path.join(str(config.train.output_dir), "model_epoch_*.pth")
    checkpoint_files = glob.glob(pattern)
    if not checkpoint_files:
        print("Resume enabled, but no checkpoints found. Starting from scratch.")
        return model, 0

    latest = max(checkpoint_files, key=_epoch_number)
    start_epoch = _epoch_number(latest)
    print(f"Found checkpoint: {latest}. Resuming from epoch {start_epoch + 1}.")

    state_dict = _state_dict(
        torch.load(latest, map_location=device, weights_only=False)
    )
    if not isinstance(state_dict, dict):
        raise TypeError(f"Checkpoint {latest} did not contain a model state_dict.")

    state_dict.pop("_metadata", None)
    parallel_checkpoint = any(key.startswith("module.") for key in state_dict)
    if isinstance(model, nn.DataParallel) and not parallel_checkpoint:
        state_dict = OrderedDict(
            (f"module.{key}", value) for key, value in state_dict.items()
        )
    elif not isinstance(model, nn.DataParallel) and parallel_checkpoint:
        state_dict = OrderedDict(
            (key.removeprefix("module."), value) for key, value in state_dict.items()
        )

    model.load_state_dict(state_dict)
    return model, start_epoch
