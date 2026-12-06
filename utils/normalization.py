import os

import numpy as np
from tqdm import tqdm


class Normalizer:
    def __init__(self, mean: float, std: float):
        self.mean = float(mean)
        self.std = float(std) if std > 1e-8 else 1.0

    def transform(self, data: np.ndarray) -> np.ndarray:
        return (data - self.mean) / self.std

    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        return data * self.std + self.mean


def fit_normalization(
    samples,
    train_indices,
    load_wavefield,
    stats_path: str,
    description: str = "Wavefield stats",
) -> tuple[float, float]:
    train_files = sorted({samples[index][2] for index in train_indices})
    if not train_files:
        raise RuntimeError("No training wavefield files found for normalization.")

    if os.path.exists(stats_path):
        with np.load(stats_path) as stats:
            cached_files = (
                stats["train_files"].tolist() if "train_files" in stats else []
            )
            if cached_files == train_files:
                print(f"Loading training normalization stats from {stats_path}...")
                return float(stats["w_mean"]), float(stats["w_std"])

    total_count = 0
    total_sum = 0.0
    total_sum_sq = 0.0
    for path in tqdm(train_files, desc=description):
        values = np.asarray(load_wavefield(path), dtype=np.float64)
        total_count += values.size
        total_sum += float(values.sum())
        total_sum_sq += float(np.dot(values.reshape(-1), values.reshape(-1)))

    mean = total_sum / total_count
    variance = max(total_sum_sq / total_count - mean**2, 0.0)
    std = float(np.sqrt(variance))
    if std <= 1e-8:
        std = 1.0

    stats_dir = os.path.dirname(stats_path)
    if stats_dir:
        os.makedirs(stats_dir, exist_ok=True)
    np.savez(stats_path, w_mean=mean, w_std=std, train_files=np.asarray(train_files))
    print(f"Training wavefield stats -> mean: {mean:.4e}, std: {std:.4e}")
    return mean, std
