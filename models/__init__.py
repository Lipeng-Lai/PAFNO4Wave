"""Neural-operator model factory for the FNO baselines and PAFNO."""

from models.fno2d import FNO2d


def build_model(config):
    if str(config.model.name).lower() != "fno2d":
        raise ValueError(f"Unsupported model: {config.model.name}")
    return FNO2d(config)


__all__ = ["FNO2d", "build_model"]
