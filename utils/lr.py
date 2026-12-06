from torch.optim.lr_scheduler import CosineAnnealingLR


def linear_teacher_prob(
    epoch_idx: int,
    total_epochs: int,
    start: float = 1.0,
    end: float = 0.1,
) -> float:
    if total_epochs <= 1:
        return float(end)
    alpha = min(max(epoch_idx / (total_epochs - 1), 0.0), 1.0)
    return start + (end - start) * alpha


def build_scheduler(optimizer, config):
    return CosineAnnealingLR(
        optimizer,
        T_max=int(config.train.adam.epochs),
        eta_min=float(config.train.adam.eta_min),
    )
