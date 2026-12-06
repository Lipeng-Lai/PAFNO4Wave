"""Training routines for direct FNO, teacher-forced AFNO, and PAFNO."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
import math
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from utils.checkpoint import save_checkpoint
from utils.loss import LpLoss, build_loss


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def split_by_group(dataset, config):
    groups = defaultdict(list)
    for index, sample in enumerate(dataset.samples):
        groups[dataset.group_key(sample)].append(index)
    group_names = sorted(groups)
    val_count = int(config.train.val_group_count)
    if not 0 < val_count < len(group_names):
        raise ValueError(
            f"train.val_group_count must be in [1, {len(group_names) - 1}], "
            f"got {val_count}"
        )
    rng = np.random.default_rng(int(config.train.val_seed))
    rng.shuffle(group_names)
    val_groups = set(group_names[:val_count])
    val_indices = sorted(
        index for group in val_groups for index in groups[group]
    )
    val_index_set = set(val_indices)
    train_indices = [
        index for index in range(len(dataset)) if index not in val_index_set
    ]
    return train_indices, val_indices, sorted(val_groups)


def build_loaders(dataset_class, config, autoregressive: bool):
    catalog = dataset_class(config, autoregressive=autoregressive)
    if not catalog.samples:
        raise RuntimeError("Dataset is empty")
    train_indices, val_indices, val_groups = split_by_group(catalog, config)
    normalization = catalog.fit_normalization(train_indices)
    train_dataset = dataset_class(
        config,
        autoregressive=autoregressive,
        samples=catalog.samples,
        normalization=normalization,
    )
    if bool(config.data.get("cache_in_memory", False)):
        val_dataset = train_dataset
    else:
        val_dataset = dataset_class(
            config,
            autoregressive=autoregressive,
            samples=catalog.samples,
            normalization=normalization,
        )
    print(
        f"split: train={len(train_indices)}, val={len(val_indices)}, "
        f"validation groups={len(val_groups)}"
    )
    for group in val_groups:
        print(f"  val: {group}")
    loader_kwargs = {
        "num_workers": int(config.train.num_workers),
        "pin_memory": torch.cuda.is_available(),
    }
    return (
        DataLoader(
            Subset(train_dataset, train_indices),
            batch_size=int(config.train.batch_size),
            shuffle=True,
            **loader_kwargs,
        ),
        DataLoader(
            Subset(val_dataset, val_indices),
            batch_size=int(config.train.val_batch_size),
            shuffle=False,
            **loader_kwargs,
        ),
    )


def _limit(config, name: str):
    value = config.train.get(name, None)
    return None if value is None else int(value)


def _normalization_shape(tensor: torch.Tensor) -> tuple[int, ...]:
    return (tensor.shape[0],) + (1,) * (tensor.ndim - 1)


def direct_epoch(model, loader, criterion, device, optimizer=None, max_batches=None):
    """Run one direct, full-sequence FNO epoch."""
    training = optimizer is not None
    model.train(training)
    metric = LpLoss()
    total_loss = total_metric = 0.0
    batches = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(inputs)
            loss = criterion(predictions, targets)
            if training:
                loss.backward()
                optimizer.step()
        shape = _normalization_shape(predictions)
        means = batch["label_mean"].to(device).view(shape)
        stds = batch["label_std"].to(device).view(shape)
        total_loss += loss.item()
        total_metric += metric(
            predictions.detach() * stds + means,
            targets * stds + means,
        ).item()
        batches += 1
    if batches == 0:
        raise RuntimeError("No direct-training batches were processed")
    return total_loss / batches, total_metric / batches


def rollout_epoch(
    model,
    loader,
    criterion,
    device,
    teacher_forcing: bool,
    optimizer=None,
    max_batches=None,
    max_rollout_steps=None,
    bptt_steps: int = 1,
):
    """Run AFNO on exact histories or free-running histories."""
    training = optimizer is not None
    bptt_steps = int(bptt_steps)
    if bptt_steps < 1:
        raise ValueError("bptt_steps must be positive")
    model.train(training)
    total_loss = total_error_sq = total_target_sq = 0.0
    steps = 0
    for batch_index, batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break
        initial = batch["input"].to(device, non_blocking=True)
        targets = batch["label"].to(device, non_blocking=True)
        velocity, history = initial[..., :1], initial[..., 1:]
        rollout_steps = targets.shape[-1]
        if max_rollout_steps is not None:
            rollout_steps = min(rollout_steps, int(max_rollout_steps))
        shape = _normalization_shape(velocity)
        means = batch["label_mean"].to(device).view(shape)
        stds = batch["label_std"].to(device).view(shape)
        block_loss = None
        block_steps = 0
        if training:
            optimizer.zero_grad(set_to_none=True)
        for frame_index in range(rollout_steps):
            target = targets[..., frame_index : frame_index + 1]
            with torch.set_grad_enabled(training):
                prediction = model(torch.cat((velocity, history), dim=-1))
                loss = criterion(prediction, target)
                if training:
                    block_loss = loss if block_loss is None else block_loss + loss
                    block_steps += 1
            prediction_physical = prediction.detach() * stds + means
            target_physical = target * stds + means
            total_loss += loss.item()
            total_error_sq += (
                (prediction_physical - target_physical).pow(2).sum().item()
            )
            total_target_sq += target_physical.pow(2).sum().item()
            feedback = target.detach() if teacher_forcing else prediction.detach()
            history = torch.cat((history[..., 1:], feedback), dim=-1)
            steps += 1
            if training and (
                block_steps == bptt_steps or frame_index + 1 == rollout_steps
            ):
                (block_loss / block_steps).backward()
                optimizer.step()
                block_loss = None
                block_steps = 0
                if frame_index + 1 < rollout_steps:
                    optimizer.zero_grad(set_to_none=True)
    if steps == 0:
        raise RuntimeError("No autoregressive rollout steps were processed")
    relative_l2 = math.sqrt(total_error_sq) / max(math.sqrt(total_target_sq), 1e-12)
    return total_loss / steps, relative_l2


@torch.no_grad()
def validate_autoregressive(model, loader, criterion, device, max_batches=None):
    """Evaluate AFNO or PAFNO on both exact and generated histories."""
    exact = rollout_epoch(
        model, loader, criterion, device, True, max_batches=max_batches
    )
    free_running = rollout_epoch(
        model, loader, criterion, device, False, max_batches=max_batches
    )
    return exact + free_running


def progressive_geometric_parameter(config, epoch: int, total_epochs: int) -> float:
    """Linearly increase the PAFNO depth-distribution parameter."""
    schedule = config.train.progressive_geometric_pushforward
    warmup = int(schedule.get("warmup_epochs", 0))
    p_min = float(schedule.get("p_min", 0.0))
    p_max = float(schedule.get("p_max", 1.0))
    if epoch < warmup or total_epochs - warmup <= 1:
        return p_min
    alpha = (epoch - warmup) / (total_epochs - warmup - 1)
    return p_min + min(max(alpha, 0.0), 1.0) * (p_max - p_min)


def progressive_geometric_probabilities(
    p: float,
    max_unroll_steps: int,
    distribution: str = "truncated_geometric",
) -> torch.Tensor:
    """Return depth weights for truncated geometric, uniform, or fixed pushforward."""
    if max_unroll_steps < 0:
        raise ValueError("max_unroll_steps cannot be negative")
    if distribution == "fixed":
        probabilities = torch.zeros(max_unroll_steps + 1)
        probabilities[max_unroll_steps] = 1.0
        return probabilities
    if distribution == "uniform":
        return torch.full((max_unroll_steps + 1,), 1.0 / (max_unroll_steps + 1))
    if distribution != "truncated_geometric":
        raise ValueError(f"Unsupported pushforward distribution: {distribution!r}")
    if not 0.0 <= p <= 1.0:
        raise ValueError("The geometric parameter p must lie in [0, 1]")
    if p == 0.0:
        probabilities = torch.zeros(max_unroll_steps + 1)
        probabilities[0] = 1.0
        return probabilities
    if p == 1.0:
        return torch.full((max_unroll_steps + 1,), 1.0 / (max_unroll_steps + 1))
    powers = torch.pow(p, torch.arange(max_unroll_steps + 1, dtype=torch.float32))
    return powers / powers.sum()


def progressive_geometric_pushforward_epoch(
    model,
    loader,
    criterion,
    device,
    optimizer,
    *,
    p: float,
    max_unroll_steps: int,
    temporal_passes: int,
    gradient_accumulation_steps: int,
    distribution: str = "truncated_geometric",
    max_batches=None,
):
    """Train PAFNO with per-sample detached pushforward roll-ins."""
    if temporal_passes < 1 or gradient_accumulation_steps < 1:
        raise ValueError(
            "temporal_passes and gradient_accumulation_steps must be positive"
        )
    model.train()
    probabilities = progressive_geometric_probabilities(
        p, max_unroll_steps, distribution=distribution
    )
    total_loss = total_error_sq = total_target_sq = 0.0
    depth_counts = torch.zeros(max_unroll_steps + 1, dtype=torch.long)
    target_offsets = calls = batches = 0
    block_loss = None
    block_steps = 0

    for _ in range(temporal_passes):
        for batch_index, batch in enumerate(loader):
            if max_batches is not None and batch_index >= max_batches:
                break
            initial = batch["input"].to(device, non_blocking=True)
            targets = batch["label"].to(device, non_blocking=True)
            velocity, initial_history = initial[..., :1], initial[..., 1:]
            history_steps = initial_history.shape[-1]
            sequence = torch.cat((initial_history, targets), dim=-1)
            if max_unroll_steps >= targets.shape[-1]:
                raise ValueError(
                    "max_unroll_steps must be smaller than prediction_steps"
                )
            starts = torch.randint(
                targets.shape[-1] - max_unroll_steps,
                (sequence.shape[0],),
                device=device,
            )
            depths = torch.multinomial(
                probabilities.to(device), sequence.shape[0], replacement=True
            )
            history_indices = starts[:, None] + torch.arange(
                history_steps, device=device
            )[None]
            history = sequence.gather(
                -1,
                history_indices[:, None, None].expand(
                    -1, sequence.shape[1], sequence.shape[2], -1
                ),
            )
            with torch.no_grad():
                for step in range(max_unroll_steps):
                    active = depths > step
                    if not active.any():
                        break
                    if active.all():
                        prediction = model(torch.cat((velocity, history), dim=-1))
                        history = torch.cat((history[..., 1:], prediction), dim=-1)
                    else:
                        active_hist = history[active]
                        prediction = model(
                            torch.cat((velocity[active], active_hist), dim=-1)
                        )
                        history = history.clone()
                        history[active] = torch.cat(
                            (active_hist[..., 1:], prediction), dim=-1
                        )

            target_indices = starts + history_steps + depths
            target = sequence.gather(
                -1,
                target_indices[:, None, None, None].expand(
                    -1, sequence.shape[1], sequence.shape[2], 1
                ),
            )
            if block_steps == 0:
                optimizer.zero_grad(set_to_none=True)
            prediction = model(torch.cat((velocity, history), dim=-1))
            loss = criterion(prediction, target)
            block_loss = loss if block_loss is None else block_loss + loss
            block_steps += 1
            if block_steps == gradient_accumulation_steps:
                (block_loss / block_steps).backward()
                optimizer.step()
                block_loss = None
                block_steps = 0

            shape = _normalization_shape(prediction)
            means = batch["label_mean"].to(device).view(shape)
            stds = batch["label_std"].to(device).view(shape)
            prediction_physical = prediction.detach() * stds + means
            target_physical = target * stds + means
            total_loss += loss.item()
            total_error_sq += (
                (prediction_physical - target_physical).pow(2).sum().item()
            )
            total_target_sq += target_physical.pow(2).sum().item()
            depth_counts += torch.bincount(
                depths.cpu(), minlength=max_unroll_steps + 1
            )
            target_offsets += (starts + depths).sum().item()
            calls += depths.sum().item() + sequence.shape[0]
            batches += 1

    if block_loss is not None:
        (block_loss / block_steps).backward()
        optimizer.step()
    if batches == 0:
        raise RuntimeError("No PAFNO-training batches were processed")
    sample_count = int(depth_counts.sum())
    relative_l2 = math.sqrt(total_error_sq) / max(math.sqrt(total_target_sq), 1e-12)
    return (
        total_loss / batches,
        relative_l2,
        depth_counts.float() / sample_count,
        float(
            (depth_counts * torch.arange(max_unroll_steps + 1)).sum()
        )
        / sample_count,
        target_offsets / sample_count,
        calls / sample_count,
    )


def run_training(
    model,
    optimizer,
    scheduler,
    train_loader,
    val_loader,
    device,
    config,
    start_epoch: int,
    autoregressive: bool,
) -> None:
    output_dir = str(config.train.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    criterion, loss_name = build_loss(config)
    best_metric = float("inf")
    total_epochs = int(config.train.adam.epochs)
    if start_epoch:
        for _ in range(start_epoch):
            scheduler.step()

    for epoch in range(start_epoch, total_epochs):
        if not autoregressive:
            train_loss, train_metric = direct_epoch(
                model,
                train_loader,
                criterion,
                device,
                optimizer,
                _limit(config, "max_train_batches"),
            )
            with torch.no_grad():
                val_loss, val_metric = direct_epoch(
                    model,
                    val_loader,
                    criterion,
                    device,
                    max_batches=_limit(config, "max_val_batches"),
                )
            policy = ""
            validation = (
                f"Val {loss_name}: {val_loss:.8f}, Val RelL2: {val_metric:.8f}"
            )
        else:
            pafno = config.train.get("progressive_geometric_pushforward", None)
            if pafno and bool(pafno.get("enabled", False)):
                max_unroll_steps = int(pafno.max_unroll_steps)
                distribution = str(pafno.get("distribution", "truncated_geometric"))
                p = progressive_geometric_parameter(config, epoch, total_epochs)
                (
                    train_loss,
                    train_metric,
                    depth_rates,
                    mean_depth,
                    mean_target_offset,
                    calls_per_sample,
                ) = progressive_geometric_pushforward_epoch(
                    model,
                    train_loader,
                    criterion,
                    device,
                    optimizer,
                    p=p,
                    max_unroll_steps=max_unroll_steps,
                    temporal_passes=int(pafno.get("temporal_passes", 1)),
                    gradient_accumulation_steps=int(
                        pafno.get("gradient_accumulation_steps", 1)
                    ),
                    distribution=distribution,
                    max_batches=_limit(config, "max_train_batches"),
                )
                depth_text = "/".join(
                    f"{rate:.3f}" for rate in depth_rates.tolist()
                )
                fully_predicted = float(
                    depth_rates[int(config.data.history_steps) :].sum()
                )
                policy = (
                    f", PAFNO p: {p:.4f}, "
                    f"Depth mean/max: {mean_depth:.3f}/{max_unroll_steps}, "
                    f"Depth rates 0..N: {depth_text}, "
                    f"Fully predicted history: {fully_predicted:.3f}, "
                    f"Mean target offset: {mean_target_offset:.2f}, "
                    f"Calls/sample: {calls_per_sample:.2f}, "
                    f"Temporal passes: {int(pafno.get('temporal_passes', 1))}, "
                    f"Warmup: {int(pafno.get('warmup_epochs', 0))}, "
                    f"Grad accumulation: "
                    f"{int(pafno.get('gradient_accumulation_steps', 1))}"
                )
            else:
                bptt_steps = int(config.train.get("bptt_steps", 1))
                train_loss, train_metric = rollout_epoch(
                    model,
                    train_loader,
                    criterion,
                    device,
                    teacher_forcing=True,
                    optimizer=optimizer,
                    max_batches=_limit(config, "max_train_batches"),
                    bptt_steps=bptt_steps,
                )
                policy = f", Teacher forcing: 1.000, TBPTT: {bptt_steps}"

            (
                val_exact_loss,
                val_exact_metric,
                val_free_loss,
                val_free_metric,
            ) = validate_autoregressive(
                model,
                val_loader,
                criterion,
                device,
                _limit(config, "max_val_batches"),
            )
            val_loss, val_metric = val_free_loss, val_free_metric
            validation = (
                f"Val exact {loss_name}: {val_exact_loss:.8f}, "
                f"Val exact RelL2: {val_exact_metric:.8f}, "
                f"Val autoregressive {loss_name}: {val_free_loss:.8f}, "
                f"Val autoregressive RelL2: {val_free_metric:.8f}"
            )

        scheduler.step()
        print(
            f"[{datetime.now():%Y-%m-%d %H:%M:%S}] "
            f"Epoch [{epoch + 1}/{total_epochs}], "
            f"LR: {optimizer.param_groups[0]['lr']:.6e}{policy}, "
            f"Train {loss_name}: {train_loss:.8f}, "
            f"Train RelL2: {train_metric:.8f}, {validation}"
        )
        if val_metric < best_metric:
            best_metric = val_metric
            save_checkpoint(model, os.path.join(output_dir, "model_best.pth"))
        if (epoch + 1) % int(config.train.save_freq) == 0:
            save_checkpoint(
                model, os.path.join(output_dir, f"model_epoch_{epoch + 1}.pth")
            )
    metric_name = (
        "autoregressive validation RelL2" if autoregressive else "validation RelL2"
    )
    print(f"Training complete; best {metric_name}={best_metric:.8f}")
