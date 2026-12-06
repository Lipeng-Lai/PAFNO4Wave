import torch
import torch.nn as nn
import torch.nn.functional as F
from neuralop.models.fno import FNO


def get_activation(name: str):
    activation = {
        "relu": F.relu,
        "gelu": F.gelu,
        "silu": F.silu,
        "tanh": torch.tanh,
    }.get(name.lower())
    if activation is None:
        raise ValueError(f"Unsupported activation: {name}")
    return activation


class FNO2d(nn.Module):
    """2D FNO with channels-last input and output.

    The usual layout is ``(batch, nx, nz, channels)``.  A source axis can be
    inserted before the channels, ``(batch, nx, nz, ns, channels)``, so all
    sources for one velocity model can be evaluated in one call.  Each source
    is treated as an independent item in the operator batch; this preserves
    the learned 2D FNO and its checkpoints while exposing the source batch to
    the caller.
    """

    def __init__(self, config):
        super().__init__()
        modes = tuple(map(int, config.model.modes))
        if len(modes) != 2:
            raise ValueError("config.model.modes must contain two values for FNO2d.")

        self.in_channels = int(config.model.get("in_channels", 4))
        self.out_channels = int(config.model.get("out_channels", 2))
        self.fno = FNO(
            n_modes=modes,
            in_channels=self.in_channels,
            out_channels=self.out_channels,
            hidden_channels=int(config.model.width),
            n_layers=int(config.model.depth),
            non_linearity=get_activation(str(config.model.get("activation", "silu"))),
            positional_embedding="grid",
            lifting_channel_ratio=1,
            projection_channel_ratio=1,
            use_channel_mlp=True,
            channel_mlp_dropout=0.05,
            channel_mlp_expansion=0.5,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            if x.shape[-1] != self.in_channels:
                raise ValueError(
                    f"Expected {self.in_channels} input channels, got {x.shape[-1]}"
                )
            output = self.fno(x.permute(0, 3, 1, 2).contiguous())
            return output.permute(0, 2, 3, 1).contiguous()

        if x.ndim != 5:
            raise ValueError(
                "FNO2d expects (batch, nx, nz, channels) or "
                "(batch, nx, nz, ns, channels)"
            )
        batch, nx, nz, source_count, channels = x.shape
        if channels != self.in_channels:
            raise ValueError(
                f"Expected {self.in_channels} input channels, got {channels}"
            )
        flattened = x.permute(0, 3, 4, 1, 2).reshape(
            batch * source_count, channels, nx, nz
        )
        output = self.fno(flattened)
        output_channels = output.shape[1]
        return output.reshape(
            batch, source_count, output_channels, nx, nz
        ).permute(0, 3, 4, 1, 2).contiguous()
