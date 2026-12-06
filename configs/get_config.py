import torch
from omegaconf import OmegaConf


def get_config(path):
    config = OmegaConf.load(path)

    gpu_num = torch.cuda.device_count()
    config.gpu_num = gpu_num

    overrides = OmegaConf.from_cli()
    config = OmegaConf.merge(config, overrides)

    return config


if __name__ == "__main__":
    config_path = "configs/config.yaml"
    config = get_config(config_path)
    print(f"Detected {config.gpu_num} GPU(s).")
