import torch
import torch.nn as nn


class LpLoss:
    """Relative Lp loss used as a reporting metric."""

    def __init__(self, p: int = 2):
        self.p = p

    def __call__(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        num_examples = x.size(0)
        x_flat = x.reshape(num_examples, -1)
        y_flat = y.reshape(num_examples, -1)
        y_norms = torch.norm(y_flat, self.p, dim=1)
        y_norms[y_norms < 1e-8] = 1.0
        diff_norms = torch.norm(x_flat - y_flat, self.p, dim=1)
        return torch.mean(diff_norms / y_norms)


def build_loss(config):
    loss_config = config.train.get("loss", {})
    name = str(loss_config.get("name", "huber")).lower()
    if name == "mse":
        return nn.MSELoss(), "MSE"
    if name == "huber":
        delta = float(loss_config.get("huber_delta", 1.0))
        return nn.SmoothL1Loss(beta=delta), f"Huber(delta={delta:g})"
    raise ValueError("train.loss.name must be one of: mse, huber.")
