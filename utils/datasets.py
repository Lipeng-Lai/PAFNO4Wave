from __future__ import annotations

import os
from pathlib import Path
import re

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.normalization import Normalizer, fit_normalization

ROOT = Path(__file__).resolve().parents[1]


class OpenFWIDataset(Dataset):
    """OpenFWI full sequences for direct or autoregressive training."""

    def __init__(self, config, autoregressive: bool, samples=None, normalization=None):
        self.config = config
        self.autoregressive = autoregressive
        self.nx = int(config.data.nx)
        self.nz = int(config.data.nz)
        self.nt = int(config.data.nt)
        self.history_steps = int(config.data.get("history_steps", 0))
        self.samples = list(samples) if samples is not None else self._collect_samples()
        self._cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
        if normalization is not None:
            self.set_normalization(normalization)
            if bool(config.data.get("cache_in_memory", False)):
                self._preload_cache()

    def _collect_samples(self) -> list[tuple[str, int, str]]:
        base = Path(str(self.config.data.base_path))
        if not base.is_dir():
            raise FileNotFoundError(f"OpenFWI base_path does not exist: {base}")
        samples = []
        incompatible = 0
        for family in map(str, self.config.data.model_families):
            family_dir = base / family
            for model_dir in sorted(family_dir.glob(f"{family}_*")):
                velocity_path = model_dir / "vel.npy"
                if not self._array_matches(
                    velocity_path, (self.nx, self.nz), np.float32
                ):
                    continue
                for source_x in map(int, self.config.data.sx):
                    wavefield_path = model_dir / f"shot_x{source_x}.npy"
                    if self._array_matches(
                        wavefield_path, (self.nt, self.nx, self.nz), np.float32
                    ):
                        samples.append(
                            (str(velocity_path), source_x, str(wavefield_path))
                        )
                    elif wavefield_path.is_file():
                        incompatible += 1
        print(f"OpenFWI samples: {len(samples)}")
        if incompatible:
            print(f"Ignored incompatible OpenFWI wavefields: {incompatible}")
        return samples

    @staticmethod
    def _array_matches(path: Path, shape: tuple[int, ...], dtype) -> bool:
        if not path.is_file():
            return False
        try:
            if path.stat().st_size < int(np.prod(shape)) * np.dtype(dtype).itemsize:
                return False
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            return array.shape == shape and array.dtype == np.dtype(dtype)
        except (OSError, ValueError):
            return False

    def group_key(self, sample) -> str:
        return sample[0]

    def fit_normalization(self, train_indices) -> tuple[float, float]:
        stats = fit_normalization(
            self.samples,
            train_indices,
            self._load_wavefield,
            str(self.config.data.stats_path),
            "OpenFWI training stats",
        )
        self.set_normalization(stats)
        return stats

    def set_normalization(self, normalization) -> None:
        self.w_mean, self.w_std = map(float, normalization)
        self.normalizer = Normalizer(self.w_mean, self.w_std)

    def _load_velocity(self, path: str) -> np.ndarray:
        velocity = np.load(path, allow_pickle=False)
        if velocity.shape != (self.nx, self.nz):
            raise ValueError(
                f"{path}: got velocity {velocity.shape}, expected {(self.nx, self.nz)}"
            )
        return (velocity / float(self.config.data.velocity_scale)).astype(np.float32)

    def _load_wavefield(self, path: str) -> np.ndarray:
        wavefield = np.load(path, mmap_mode="r", allow_pickle=False)
        layout = str(self.config.data.get("wavefield_layout", "nt_nx_nz"))
        if layout == "nt_nx_nz":
            expected = (self.nt, self.nx, self.nz)
            if wavefield.shape != expected:
                raise ValueError(
                    f"{path}: got wavefield {wavefield.shape}, expected {expected}"
                )
            return np.asarray(wavefield.transpose(1, 2, 0), dtype=np.float32)
        expected = (self.nx, self.nz, self.nt)
        if layout != "nx_nz_nt" or wavefield.shape != expected:
            raise ValueError(
                f"{path}: got wavefield {wavefield.shape}, expected {expected}"
            )
        return np.asarray(wavefield, dtype=np.float32)

    def __len__(self) -> int:
        return len(self.samples)

    def _load_sample_tensors(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        velocity_path, source_x, wavefield_path = self.samples[index]
        velocity = self._load_velocity(velocity_path)
        wavefield = np.asarray(
            self.normalizer.transform(self._load_wavefield(wavefield_path)),
            dtype=np.float32,
        )
        if self.autoregressive:
            inputs = np.concatenate(
                (velocity[..., None], wavefield[..., : self.history_steps]), axis=-1
            )
            labels = wavefield[..., self.history_steps :]
        else:
            source_z = int(self.config.data.source_z)
            source = np.zeros((self.nx, self.nz), dtype=np.float32)
            source[source_x, source_z] = 1.0
            inputs = np.stack((velocity, source), axis=-1)
            labels = wavefield
        return (
            torch.from_numpy(np.ascontiguousarray(inputs, dtype=np.float32)),
            torch.from_numpy(np.ascontiguousarray(labels, dtype=np.float32)),
        )

    def _preload_cache(self) -> None:
        print(f"Preloading {len(self.samples)} OpenFWI samples into RAM...", flush=True)
        self._cache = [self._load_sample_tensors(i) for i in range(len(self.samples))]
        print("RAM preload complete.", flush=True)

    def __getitem__(self, index: int):
        if self._cache is not None:
            inputs, labels = self._cache[index]
        else:
            inputs, labels = self._load_sample_tensors(index)
        return {
            "input": inputs,
            "label": labels,
            "label_mean": np.float32(self.w_mean),
            "label_std": np.float32(self.w_std),
        }


class OverthrustDataset(Dataset):
    """Directly simulated 100^3 Overthrust full sequences."""

    WINDOW_PATTERN = re.compile(r"^x(\d+)_y(\d+)$")

    def __init__(self, config, autoregressive: bool, samples=None, normalization=None):
        self.config = config
        self.autoregressive = autoregressive
        self.shape = tuple(int(config.data[name]) for name in ("nz", "ny", "nx"))
        self.nt = int(config.data.nt)
        self.history_steps = int(config.data.get("history_steps", 0))
        self.samples = list(samples) if samples is not None else self._collect_samples()
        if normalization is not None:
            self.set_normalization(normalization)

    @classmethod
    def _window_key(cls, path: str) -> tuple[int, int]:
        match = cls.WINDOW_PATTERN.match(os.path.basename(path))
        if match is None:
            raise ValueError(f"Invalid Overthrust window name: {path}")
        return int(match.group(1)), int(match.group(2))

    def _collect_samples(self) -> list[tuple[str, str, str]]:
        base = Path(str(self.config.data.base_path))
        if not base.is_dir():
            raise FileNotFoundError(f"Overthrust base_path does not exist: {base}")
        samples = []
        window_dirs = sorted(
            (
                path
                for path in base.iterdir()
                if path.is_dir() and self.WINDOW_PATTERN.match(path.name)
            ),
            key=lambda path: self._window_key(str(path)),
        )
        for window_dir in window_dirs:
            velocity_path = window_dir / f"{window_dir.name}.npy"
            wavefield_path = window_dir / str(self.config.data.wavefield_filename)
            complete_path = window_dir / str(self.config.data.complete_filename)
            if (
                complete_path.is_file()
                and self._array_matches(velocity_path, self.shape, np.float32)
                and self._array_matches(
                    wavefield_path, (*self.shape, self.nt), np.float16
                )
            ):
                samples.append(
                    (str(window_dir), str(velocity_path), str(wavefield_path))
                )
        print(f"Overthrust windows: {len(samples)}")
        return samples

    @staticmethod
    def _array_matches(path: Path, shape: tuple[int, ...], dtype) -> bool:
        if not path.is_file():
            return False
        try:
            if path.stat().st_size < int(np.prod(shape)) * np.dtype(dtype).itemsize:
                return False
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            return array.shape == shape and array.dtype == np.dtype(dtype)
        except (OSError, ValueError):
            return False

    def group_key(self, sample) -> str:
        return sample[0]

    def fit_normalization(self, train_indices) -> tuple[float, float]:
        stats = fit_normalization(
            self.samples,
            train_indices,
            self._load_wavefield,
            str(self.config.data.stats_path),
            "Overthrust training stats",
        )
        self.set_normalization(stats)
        return stats

    def set_normalization(self, normalization) -> None:
        self.w_mean, self.w_std = map(float, normalization)
        self.normalizer = Normalizer(self.w_mean, self.w_std)

    def _load_velocity(self, path: str) -> np.ndarray:
        velocity = np.load(path, mmap_mode="r", allow_pickle=False)
        expected = tuple(map(int, self.config.data.velocity_shape))
        if velocity.shape != expected or expected != self.shape:
            raise ValueError(
                f"{path}: got velocity {velocity.shape}, expected {self.shape}"
            )
        v_min = float(self.config.data.velocity_min)
        v_max = float(self.config.data.velocity_max)
        return (
            (np.asarray(velocity, dtype=np.float32) - v_min) / (v_max - v_min)
        ).astype(np.float32)

    def _load_wavefield(self, path: str) -> np.ndarray:
        wavefield = np.load(path, mmap_mode="r", allow_pickle=False)
        expected = (*self.shape, self.nt)
        if wavefield.shape != expected:
            raise ValueError(
                f"{path}: got wavefield {wavefield.shape}, expected {expected}"
            )
        return wavefield

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        _window_dir, velocity_path, wavefield_path = self.samples[index]
        velocity = self._load_velocity(velocity_path)
        wavefield = np.asarray(
            self.normalizer.transform(self._load_wavefield(wavefield_path)),
            dtype=np.float32,
        )
        if self.autoregressive:
            inputs = np.concatenate(
                (velocity[..., None], wavefield[..., : self.history_steps]), axis=-1
            )
            labels = wavefield[..., self.history_steps :]
        else:
            inputs = velocity[..., None]
            labels = wavefield
        return {
            "input": torch.from_numpy(inputs),
            "label": torch.from_numpy(np.asarray(labels, dtype=np.float32)),
            "label_mean": np.float32(self.w_mean),
            "label_std": np.float32(self.w_std),
        }
