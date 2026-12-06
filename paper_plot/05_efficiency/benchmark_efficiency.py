"""Benchmark full 0.5-s, single-source wavefield simulation."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import statistics
import sys
from time import perf_counter
from typing import Callable

import deepwave
import numpy as np
import torch
import torch.nn.functional as F


OUTPUT_DIR = Path(__file__).resolve().parent
ROOT = OUTPUT_DIR.parents[1]
TEST_DIR = ROOT / "dataset/test"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.get_config import get_config  # noqa: E402
from models import build_model  # noqa: E402


FNO_CONFIG = ROOT / "configs/openfwi/FNO.yaml"
PAFNO_CONFIG = ROOT / "configs/openfwi/PAFNO.yaml"

GRID_SPACING = 10.0
INTERNAL_DT = 0.001
FRAME_INTERVAL_STEPS = 10
FRAME_COUNT = 50
INTERNAL_STEPS = FRAME_COUNT * FRAME_INTERVAL_STEPS
HISTORY_STEPS = 5
ROLLOUT_STEPS = FRAME_COUNT - HISTORY_STEPS
SOURCE_FREQUENCY = 20.0
SOURCE_PEAK_TIME = 0.04
PML_WIDTH = 20
ACCURACY = 4
RESOLUTIONS = (100, 200, 300, 400)

METHODS = ("FNO", "PAFNO", "Deepwave GPU", "Deepwave CPU")

BENCHMARK_DATASET_NAME = "CurveVel-B"
BENCHMARK_FILENAME = "CurveVel-B.npy"
BENCHMARK_SOURCE_XS = (31,)
BENCHMARK_SOURCE_Z = 2


@dataclass(frozen=True)
class VelocityCase:
    name: str
    suite: str
    path: Path
    sample_index: int | None
    source_xs: tuple[int, ...]
    source_z: int


@dataclass
class PreparedCase:
    spec: VelocityCase
    resolution: int
    source_xs: tuple[int, ...]
    source_z: int
    velocity: np.ndarray
    neural_velocity: torch.Tensor
    source_mask: torch.Tensor
    deepwave_velocity_cpu: torch.Tensor
    deepwave_velocity_gpu: torch.Tensor
    source_amplitudes_cpu: torch.Tensor
    source_amplitudes_gpu: torch.Tensor
    source_locations_cpu: torch.Tensor
    source_locations_gpu: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Compare FNO, zero-history PAFNO, and Deepwave CPU/GPU latency at "
            "70x70, 140x140, 210x210, and 280x280 resolution."
        )
    )
    parser.add_argument(
        "--model-count",
        type=int,
        default=10,
        help="Number of consecutive velocity models read from CurveVel-B.npy.",
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--resolutions",
        type=int,
        nargs="+",
        default=list(RESOLUTIONS),
        choices=RESOLUTIONS,
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        default=None,
        help="Limit the selected cases for a smoke test.",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    parser.add_argument(
        "--append",
        action="store_true",
        help=(
            "Preserve rows already present in efficiency_raw.csv and append "
            "the requested resolutions. Existing resolution rows are rejected."
        ),
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="Print selected cases without loading models or running simulations.",
    )
    args = parser.parse_args()
    if args.model_count < 1:
        parser.error("--model-count must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    return args


def select_cases(model_count: int) -> list[VelocityCase]:
    path = TEST_DIR / BENCHMARK_FILENAME
    array = np.load(path, mmap_mode="r", allow_pickle=False)
    if array.ndim != 4 or array.shape[1:] != (1, 70, 70):
        raise ValueError(f"Unexpected OpenFWI array shape: {path} {array.shape}")
    if model_count > array.shape[0]:
        raise ValueError(
            f"Requested {model_count} models, but {path.name} contains {array.shape[0]}"
        )
    return [
        VelocityCase(
            name=f"{BENCHMARK_DATASET_NAME}-{sample_index:03d}",
            suite=BENCHMARK_DATASET_NAME,
            path=path,
            sample_index=sample_index,
            source_xs=BENCHMARK_SOURCE_XS,
            source_z=BENCHMARK_SOURCE_Z,
        )
        for sample_index in range(model_count)
    ]


def load_velocity(spec: VelocityCase) -> np.ndarray:
    array = np.load(spec.path, mmap_mode="r", allow_pickle=False)
    if spec.sample_index is None:
        velocity = np.asarray(array, dtype=np.float32).copy()
    else:
        # OpenFWI test arrays are stored as (sample, channel, z, x).
        velocity = np.asarray(array[spec.sample_index, 0].T, dtype=np.float32).copy()
    if velocity.shape != (70, 70):
        raise ValueError(f"Unexpected velocity shape for {spec.name}: {velocity.shape}")
    if not np.isfinite(velocity).all() or np.any(velocity <= 0):
        raise ValueError(f"Velocity must be finite and positive: {spec.name}")
    return velocity


def build_random_model(
    config_path: Path, device: torch.device
) -> tuple[torch.nn.Module, object]:
    config = get_config(config_path)
    model = build_model(config).to(device)
    return model.eval(), config


def prepare_case(
    spec: VelocityCase,
    resolution: int,
    neural_device: torch.device,
    velocity_scale: float,
) -> PreparedCase:
    velocity = load_velocity(spec)
    if resolution != 70:
        velocity_tensor = torch.from_numpy(velocity)[None, None]
        velocity = (
            F.interpolate(
                velocity_tensor,
                size=(resolution, resolution),
                mode="bilinear",
                align_corners=True,
            )[0, 0]
            .numpy()
            .astype(np.float32, copy=False)
        )
    velocity = np.ascontiguousarray(velocity, dtype=np.float32)
    scale = resolution / 70.0
    source_xs = tuple(
        min(resolution - 1, int(round(source_x * scale)))
        for source_x in spec.source_xs
    )
    source_z = min(resolution - 1, int(round(spec.source_z * scale)))
    source_count = len(source_xs)
    neural_velocity = torch.from_numpy(velocity / velocity_scale).to(neural_device)
    neural_velocity = neural_velocity[None, ..., None, None].expand(
        1, resolution, resolution, source_count, 1
    ).contiguous()
    source_mask = torch.zeros_like(neural_velocity)
    for source_index, source_x in enumerate(source_xs):
        source_mask[0, source_x, source_z, source_index, 0] = 1.0

    source_cpu = deepwave.wavelets.ricker(
        SOURCE_FREQUENCY,
        INTERNAL_STEPS,
        INTERNAL_DT,
        SOURCE_PEAK_TIME,
    ).reshape(1, 1, INTERNAL_STEPS).expand(source_count, 1, INTERNAL_STEPS).contiguous()
    locations_cpu = torch.tensor(
        [[[source_z, source_x]] for source_x in source_xs], dtype=torch.long
    )
    velocity_cpu = torch.from_numpy(velocity.T.copy()).expand(
        source_count, -1, -1
    ).contiguous()
    return PreparedCase(
        spec=spec,
        resolution=resolution,
        source_xs=source_xs,
        source_z=source_z,
        velocity=velocity,
        neural_velocity=neural_velocity,
        source_mask=source_mask,
        deepwave_velocity_cpu=velocity_cpu,
        deepwave_velocity_gpu=velocity_cpu.to(neural_device),
        source_amplitudes_cpu=source_cpu,
        source_amplitudes_gpu=source_cpu.to(neural_device),
        source_locations_cpu=locations_cpu,
        source_locations_gpu=locations_cpu.to(neural_device),
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_call(
    function: Callable[[], torch.Tensor],
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    synchronize(device)
    started = perf_counter()
    result = function()
    synchronize(device)
    return result, (perf_counter() - started) * 1000.0


@torch.inference_mode()
def simulate_deepwave(
    velocity_zx: torch.Tensor,
    source_amplitudes: torch.Tensor,
    source_locations: torch.Tensor,
    frame_count: int,
) -> torch.Tensor:
    internal_steps = frame_count * FRAME_INTERVAL_STEPS
    snapshots: list[torch.Tensor] = []

    def capture(state: deepwave.common.CallbackState) -> None:
        if state.step > 0:
            snapshots.append(state.get_wavefield("wavefield_0").detach().clone())

    result = deepwave.scalar(
        velocity_zx,
        GRID_SPACING,
        INTERNAL_DT,
        source_amplitudes=source_amplitudes[..., :internal_steps],
        source_locations=source_locations,
        accuracy=ACCURACY,
        pml_width=PML_WIDTH,
        pml_freq=SOURCE_FREQUENCY,
        forward_callback=capture,
        callback_frequency=FRAME_INTERVAL_STEPS,
        storage_mode="none",
    )
    snapshots.append(
        result[0][
            :, PML_WIDTH:-PML_WIDTH, PML_WIDTH:-PML_WIDTH
        ].detach().clone()
    )
    wavefield = torch.stack(snapshots).permute(1, 3, 2, 0).contiguous()
    expected_shape = (
        int(velocity_zx.shape[0]),
        int(velocity_zx.shape[2]),
        int(velocity_zx.shape[1]),
        frame_count,
    )
    if tuple(wavefield.shape) != expected_shape:
        raise RuntimeError(
            f"Unexpected Deepwave output: {tuple(wavefield.shape)} != {expected_shape}"
        )
    return wavefield


@torch.inference_mode()
def run_fno(
    model: torch.nn.Module,
    prepared: PreparedCase,
) -> torch.Tensor:
    return model(torch.cat((prepared.neural_velocity, prepared.source_mask), dim=-1))


@torch.inference_mode()
def run_pafno_rollout(
    model: torch.nn.Module,
    prepared: PreparedCase,
) -> torch.Tensor:
    history = torch.zeros(
        (
            1,
            prepared.resolution,
            prepared.resolution,
            len(prepared.source_xs),
            HISTORY_STEPS,
        ),
        dtype=prepared.neural_velocity.dtype,
        device=prepared.neural_velocity.device,
    )
    predictions = []
    for _ in range(ROLLOUT_STEPS):
        prediction = model(torch.cat((prepared.neural_velocity, history), dim=-1))
        predictions.append(prediction)
        history = torch.cat((history[..., 1:], prediction), dim=-1)
    return torch.cat(predictions, dim=-1)


def benchmark_pafno(
    model: torch.nn.Module,
    prepared: PreparedCase,
    device: torch.device,
) -> float:
    prediction, latency_ms = timed_call(
        lambda: run_pafno_rollout(model, prepared), device
    )
    del prediction
    return latency_ms


def benchmark_once(
    method: str,
    fno_model: torch.nn.Module,
    pafno_model: torch.nn.Module,
    prepared: PreparedCase,
    neural_device: torch.device,
) -> dict[str, float]:
    if method == "FNO":
        result, latency_ms = timed_call(
            lambda: run_fno(fno_model, prepared), neural_device
        )
        del result
        return {"latency_ms": latency_ms}
    if method == "PAFNO":
        latency_ms = benchmark_pafno(pafno_model, prepared, neural_device)
        return {"latency_ms": latency_ms}
    if method == "Deepwave GPU":
        result, latency_ms = timed_call(
            lambda: simulate_deepwave(
                prepared.deepwave_velocity_gpu,
                prepared.source_amplitudes_gpu,
                prepared.source_locations_gpu,
                FRAME_COUNT,
            ),
            neural_device,
        )
        del result
        return {"latency_ms": latency_ms}
    if method == "Deepwave CPU":
        cpu_device = torch.device("cpu")
        result, latency_ms = timed_call(
            lambda: simulate_deepwave(
                prepared.deepwave_velocity_cpu,
                prepared.source_amplitudes_cpu,
                prepared.source_locations_cpu,
                FRAME_COUNT,
            ),
            cpu_device,
        )
        del result
        return {"latency_ms": latency_ms}
    raise ValueError(f"Unknown method: {method}")


def write_raw_csv(rows: list[dict], path: Path) -> None:
    columns = (
        "case",
        "suite",
        "data_path",
        "sample_index",
        "resolution",
        "interpolation",
        "grid_spacing_m",
        "source_xs",
        "source_count",
        "source_z",
        "repeat",
        "method",
        "device",
        "latency_ms",
    )
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_raw_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summarize_resolution(rows: list[dict]) -> dict[str, dict]:
    summary: dict[str, dict] = {}
    method_medians: dict[str, float] = {}
    for method in METHODS:
        values = [float(row["latency_ms"]) for row in rows if row["method"] == method]
        method_medians[method] = statistics.median(values)
        method_summary = {
            "count": len(values),
            "mean_ms": statistics.fmean(values),
            "median_ms": method_medians[method],
            "std_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
            "q25_ms": percentile(values, 25.0),
            "q75_ms": percentile(values, 75.0),
            "min_ms": min(values),
            "max_ms": max(values),
            "throughput_models_per_s": 1000.0 / method_medians[method],
        }
        summary[method] = method_summary

    baseline = method_medians["Deepwave CPU"]
    for method in METHODS:
        summary[method]["speedup_vs_deepwave_cpu"] = baseline / method_medians[method]
    return summary


def summarize(rows: list[dict]) -> dict[str, dict]:
    return {
        f"{resolution}x{resolution}": summarize_resolution(
            [row for row in rows if int(row["resolution"]) == resolution]
        )
        for resolution in sorted({int(row["resolution"]) for row in rows})
    }


def per_case_summary_for_resolution(rows: list[dict]) -> dict[str, dict]:
    cases = sorted({str(row["case"]) for row in rows})
    result: dict[str, dict] = {}
    for case in cases:
        medians = {
            method: statistics.median(
                [
                    float(row["latency_ms"])
                    for row in rows
                    if row["case"] == case and row["method"] == method
                ]
            )
            for method in METHODS
        }
        baseline = medians["Deepwave CPU"]
        result[case] = {
            "median_ms": medians,
            "speedup_vs_deepwave_cpu": {
                method: baseline / value for method, value in medians.items()
            },
        }
    return result


def per_case_summary(rows: list[dict]) -> dict[str, dict]:
    return {
        f"{resolution}x{resolution}": per_case_summary_for_resolution(
            [row for row in rows if int(row["resolution"]) == resolution]
        )
        for resolution in sorted({int(row["resolution"]) for row in rows})
    }


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "unknown"


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def system_metadata(
    args: argparse.Namespace,
    neural_device: torch.device,
    fno_model: torch.nn.Module,
    pafno_model: torch.nn.Module,
    resolutions: list[int],
) -> dict:
    gpu = torch.cuda.get_device_properties(neural_device)
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "deepwave": package_version("deepwave"),
        "neuraloperator": package_version("neuraloperator"),
        "cpu": cpu_name(),
        "cpu_threads": torch.get_num_threads(),
        "gpu": gpu.name,
        "gpu_memory_bytes": gpu.total_memory,
        "cuda_runtime": torch.version.cuda,
        "benchmark_dataset": BENCHMARK_FILENAME,
        "model_count": args.model_count,
        "sample_index_range": [0, args.model_count - 1],
        "repeats": args.repeats,
        "warmup": args.warmup,
        "seed": args.seed,
        "model_weights": "random_initialization",
        "neural_input_layout": "(batch, nx, nz, ns, channels)",
        "pafno_input_layout": "(batch, nx, nz, ns, 6)",
        "pafno_output_layout": "(batch, nx, nz, ns, 1)",
        "fno_parameters": sum(parameter.numel() for parameter in fno_model.parameters()),
        "pafno_parameters": sum(
            parameter.numel() for parameter in pafno_model.parameters()
        ),
        "timing_scope": {
            "disk_io": "excluded",
            "model_loading": "excluded",
            "host_to_device_transfer": "excluded",
            "fno": "one GPU forward pass producing 50 snapshots for all sources",
            "pafno": (
                "45 GPU autoregressive operator calls for all sources, initialized "
                "from five zero matrices; no numerical-solver initialization"
            ),
            "deepwave": (
                "500 internal 1-ms steps with every tenth wavefield retained "
                "on the execution device"
            ),
        },
        "simulation": {
            "resolutions": [[size, size] for size in resolutions],
            "interpolation": (
                "none at 70x70; bilinear with align_corners=True at larger "
                "resolutions"
            ),
            "grid_spacing_m": GRID_SPACING,
            "internal_dt_s": INTERNAL_DT,
            "internal_steps": INTERNAL_STEPS,
            "saved_snapshots": FRAME_COUNT,
            "source_frequency_hz": SOURCE_FREQUENCY,
            "source_peak_time_s": SOURCE_PEAK_TIME,
            "pml_width": PML_WIDTH,
            "spatial_accuracy": ACCURACY,
            "pafno_zero_history_steps": HISTORY_STEPS,
            "pafno_rollout_steps": ROLLOUT_STEPS,
            "source_xs": list(BENCHMARK_SOURCE_XS),
            "source_count": len(BENCHMARK_SOURCE_XS),
        },
    }


def main() -> None:
    args = parse_args()
    cases = select_cases(args.model_count)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    print(f"selected {len(cases)} velocity models from {TEST_DIR}")
    for case in cases:
        index = "-" if case.sample_index is None else str(case.sample_index)
        print(
            f"  {case.suite:7s} {case.name:20s} "
            f"sample={index:>3s} sources={case.source_xs} z={case.source_z}"
        )
    if args.list_cases:
        return
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for FNO, PAFNO, and Deepwave GPU")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    neural_device = torch.device("cuda:0")

    fno_model, fno_config = build_random_model(FNO_CONFIG, neural_device)
    pafno_model, pafno_config = build_random_model(PAFNO_CONFIG, neural_device)
    if int(pafno_config.data.history_steps) != HISTORY_STEPS:
        raise ValueError("PAFNO history length differs from the benchmark definition")
    if int(pafno_config.data.prediction_steps) != ROLLOUT_STEPS:
        raise ValueError("PAFNO rollout length differs from the benchmark definition")
    velocity_scale = float(fno_config.data.velocity_scale)
    if velocity_scale != float(pafno_config.data.velocity_scale):
        raise ValueError("FNO and PAFNO velocity scales differ")

    raw_path = args.output_dir / "efficiency_raw.csv"
    rows: list[dict] = []
    if args.append and raw_path.exists():
        rows = read_raw_csv(raw_path)
        existing_resolutions = {int(row["resolution"]) for row in rows}
        overlap = existing_resolutions.intersection(args.resolutions)
        if overlap:
            raise ValueError(
                "Cannot append resolutions already present in the CSV: "
                f"{sorted(overlap)}"
            )
        print(
            f"preserving {len(rows)} existing measurements at resolutions "
            f"{sorted(existing_resolutions)}",
            flush=True,
        )
    rng = random.Random(args.seed)
    for resolution in args.resolutions:
        print(f"benchmarking resolution {resolution}x{resolution}", flush=True)
        for case_number, spec in enumerate(cases, start=1):
            prepared = prepare_case(
                spec, resolution, neural_device, velocity_scale
            )
            print(
                f"warming up {resolution}x{resolution} case "
                f"{case_number:03d}/{len(cases):03d}: "
                f"each method {args.warmup} time(s)",
                flush=True,
            )
            for method in METHODS:
                for _ in range(args.warmup):
                    benchmark_once(
                        method,
                        fno_model,
                        pafno_model,
                        prepared,
                        neural_device,
                    )
            for repeat in range(1, args.repeats + 1):
                order = list(METHODS)
                rng.shuffle(order)
                for method in order:
                    result = benchmark_once(
                        method,
                        fno_model,
                        pafno_model,
                        prepared,
                        neural_device,
                    )
                    row = {
                        "case": spec.name,
                        "suite": spec.suite,
                        "data_path": str(spec.path),
                        "sample_index": spec.sample_index,
                        "resolution": resolution,
                        "interpolation": (
                            "none" if resolution == 70 else "bilinear"
                        ),
                        "grid_spacing_m": GRID_SPACING,
                        "source_xs": ",".join(map(str, prepared.source_xs)),
                        "source_count": len(prepared.source_xs),
                        "source_z": prepared.source_z,
                        "repeat": repeat,
                        "method": method,
                        "device": "CPU" if method == "Deepwave CPU" else "GPU",
                        **result,
                    }
                    rows.append(row)
                    print(
                        f"[{resolution:03d}] "
                        f"[{case_number:03d}/{len(cases):03d}] "
                        f"repeat={repeat:02d} {method:13s} "
                        f"{float(result['latency_ms']):9.3f} ms",
                        flush=True,
                    )
            del prepared

    write_raw_csv(rows, raw_path)
    measured_resolutions = sorted({int(row["resolution"]) for row in rows})
    metadata = system_metadata(
        args,
        neural_device,
        fno_model,
        pafno_model,
        measured_resolutions,
    )
    report = {
        "metadata": metadata,
        "cases": [
            {
                "name": case.name,
                "suite": case.suite,
                "data_path": str(case.path),
                "sample_index": case.sample_index,
                "sources": {"x": list(case.source_xs), "z": case.source_z},
            }
            for case in cases
        ],
        "summary": summarize(rows),
        "per_case": per_case_summary(rows),
    }
    report_path = args.output_dir / "efficiency_metrics.json"
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)

    from plot_efficiency import plot_results

    plot_results(raw_path, args.output_dir)
    print(f"saved: {raw_path}")
    print(f"saved: {report_path}")
    for resolution_key, resolution_summary in report["summary"].items():
        print(resolution_key)
        for method in METHODS:
            item = resolution_summary[method]
            print(
                f"  {method:13s}: median={item['median_ms']:.3f} ms, "
                f"speedup={item['speedup_vs_deepwave_cpu']:.2f}x"
            )


if __name__ == "__main__":
    main()
