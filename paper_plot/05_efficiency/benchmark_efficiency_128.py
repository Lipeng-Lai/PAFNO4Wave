"""Benchmark four-source PAFNO and Deepwave at 128x128 for 60 frames."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
import statistics
import sys
from time import perf_counter

import deepwave
import numpy as np
import torch


OUTPUT_DIR = Path(__file__).resolve().parent
ROOT = OUTPUT_DIR.parents[1]
DATA_ROOT = ROOT / "dataset/openfwi_dataset/openfwi_dataset_128"
PAFNO_CONFIG = ROOT / "configs/openfwi/PAFNO.yaml"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from configs.get_config import get_config  # noqa: E402
from models import build_model  # noqa: E402


NX = NZ = 128
GRID_SPACING = 10.0
INTERNAL_DT = 0.001
TOTAL_TIME = 0.72
INTERNAL_STEPS = round(TOTAL_TIME / INTERNAL_DT)
DT_SAVE = 0.012
FRAME_INTERVAL_STEPS = round(DT_SAVE / INTERNAL_DT)
FRAME_COUNT = INTERNAL_STEPS // FRAME_INTERVAL_STEPS
HISTORY_STEPS = 5
ROLLOUT_STEPS = FRAME_COUNT - HISTORY_STEPS
SOURCE_FREQUENCY = 15.0
SOURCE_PEAK_TIME = 0.04
SOURCE_Z = 2
SHOT_X = (21, 31, 41, 51)
VELOCITY_SCALE = 10000.0
PML_WIDTH = 20
ACCURACY = 4
METHODS = ("PAFNO", "Deepwave GPU", "Deepwave CPU")

if INTERNAL_STEPS * INTERNAL_DT != TOTAL_TIME:
    raise ValueError("TOTAL_TIME must be an integer number of time steps")
if FRAME_INTERVAL_STEPS * INTERNAL_DT != DT_SAVE:
    raise ValueError("DT_SAVE must be an integer number of time steps")


@dataclass(frozen=True)
class Case:
    family: str
    model_name: str
    model_dir: Path
    source_xs: tuple[int, ...]
    source_z: int = SOURCE_Z


@dataclass
class PreparedCase:
    case: Case
    neural_velocity: torch.Tensor
    deepwave_velocity_cpu: torch.Tensor
    deepwave_velocity_gpu: torch.Tensor
    source_amplitudes_cpu: torch.Tensor
    source_amplitudes_gpu: torch.Tensor
    source_locations_cpu: torch.Tensor
    source_locations_gpu: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-count", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=min(8, os.cpu_count() or 1),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    args = parser.parse_args()
    if args.model_count < 1:
        parser.error("--model-count must be positive")
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.warmup < 0:
        parser.error("--warmup cannot be negative")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    return args


def model_sort_key(path: Path) -> int:
    return int(path.name.rsplit("_", 1)[1])


def select_cases(model_count: int) -> list[Case]:
    models: list[tuple[str, Path]] = []
    for family in ("CurveVel_A", "FlatFault_B", "Style_A"):
        family_dir = DATA_ROOT / family
        models.extend(
            (family, path)
            for path in sorted(
                (path for path in family_dir.glob(f"{family}_*") if path.is_dir()),
                key=model_sort_key,
            )
        )
    models.sort(key=lambda item: (item[0], model_sort_key(item[1])))
    if len(models) < model_count:
        raise ValueError(f"Requested {model_count} models, found {len(models)}")

    cases = []
    for family, model_dir in models[:model_count]:
        velocity_path = model_dir / "vel.npy"
        velocity = np.load(velocity_path, mmap_mode="r", allow_pickle=False)
        if velocity.shape != (NX, NZ) or velocity.dtype != np.float32:
            raise ValueError(f"Invalid velocity file: {velocity_path} {velocity.shape} {velocity.dtype}")
        for source_x in SHOT_X:
            shot_path = model_dir / f"shot_x{source_x}.npy"
            if not shot_path.is_file():
                raise FileNotFoundError(shot_path)
        cases.append(Case(family, model_dir.name, model_dir, SHOT_X))
    return cases


def build_random_pafno(device: torch.device) -> tuple[torch.nn.Module, object]:
    config = get_config(PAFNO_CONFIG)
    model = build_model(config).to(device)
    return model.eval(), config


def prepare_case(case: Case, neural_device: torch.device) -> PreparedCase:
    velocity = np.load(case.model_dir / "vel.npy", allow_pickle=False)
    velocity = np.ascontiguousarray(velocity, dtype=np.float32)
    velocity_cpu = torch.from_numpy(velocity.T.copy())
    source = deepwave.wavelets.ricker(
        SOURCE_FREQUENCY,
        INTERNAL_STEPS,
        INTERNAL_DT,
        SOURCE_PEAK_TIME,
    ).reshape(1, 1, INTERNAL_STEPS)
    source_count = len(case.source_xs)
    source = source.expand(source_count, 1, INTERNAL_STEPS).contiguous()
    locations = torch.tensor(
        [[[case.source_z, source_x]] for source_x in case.source_xs],
        dtype=torch.long,
    )
    velocity_batch = velocity_cpu.expand(source_count, -1, -1).contiguous()
    neural_velocity = (
        torch.from_numpy(velocity / VELOCITY_SCALE)[None, ..., None, None]
        .expand(1, NX, NZ, source_count, 1)
        .contiguous()
        .to(neural_device)
    )
    return PreparedCase(
        case=case,
        neural_velocity=neural_velocity,
        deepwave_velocity_cpu=velocity_batch,
        deepwave_velocity_gpu=velocity_batch.to(neural_device),
        source_amplitudes_cpu=source,
        source_amplitudes_gpu=source.to(neural_device),
        source_locations_cpu=locations,
        source_locations_gpu=locations.to(neural_device),
    )


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def timed_call(function, device: torch.device) -> tuple[torch.Tensor, float]:
    synchronize(device)
    started = perf_counter()
    result = function()
    synchronize(device)
    return result, (perf_counter() - started) * 1000.0


@torch.inference_mode()
def run_pafno(model: torch.nn.Module, prepared: PreparedCase) -> torch.Tensor:
    history = torch.zeros(
        (1, NX, NZ, len(prepared.case.source_xs), HISTORY_STEPS),
        dtype=prepared.neural_velocity.dtype,
        device=prepared.neural_velocity.device,
    )
    predictions = []
    for _ in range(ROLLOUT_STEPS):
        prediction = model(torch.cat((prepared.neural_velocity, history), dim=-1))
        predictions.append(prediction)
        history = torch.cat((history[..., 1:], prediction), dim=-1)
    output = torch.cat(predictions, dim=-1)
    expected = (1, NX, NZ, len(prepared.case.source_xs), ROLLOUT_STEPS)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"Unexpected PAFNO output: {tuple(output.shape)} != {expected}")
    return output


@torch.inference_mode()
def run_deepwave(
    velocity_zx: torch.Tensor,
    source_amplitudes: torch.Tensor,
    source_locations: torch.Tensor,
) -> torch.Tensor:
    snapshots: list[torch.Tensor] = []

    def capture(state: deepwave.common.CallbackState) -> None:
        if state.step > 0:
            snapshots.append(state.get_wavefield("wavefield_0").detach().clone())

    result = deepwave.scalar(
        velocity_zx,
        GRID_SPACING,
        INTERNAL_DT,
        source_amplitudes=source_amplitudes,
        source_locations=source_locations,
        accuracy=ACCURACY,
        pml_width=PML_WIDTH,
        pml_freq=SOURCE_FREQUENCY,
        forward_callback=capture,
        callback_frequency=FRAME_INTERVAL_STEPS,
        storage_mode="none",
    )
    snapshots.append(
        result[0][:, PML_WIDTH:-PML_WIDTH, PML_WIDTH:-PML_WIDTH].detach().clone()
    )
    output = torch.stack(snapshots).permute(1, 3, 2, 0).contiguous()
    expected = (int(velocity_zx.shape[0]), NX, NZ, FRAME_COUNT)
    if tuple(output.shape) != expected:
        raise RuntimeError(f"Unexpected Deepwave output: {tuple(output.shape)} != {expected}")
    return output


def benchmark_once(
    method: str,
    model: torch.nn.Module,
    prepared: PreparedCase,
    neural_device: torch.device,
) -> float:
    if method == "PAFNO":
        _, elapsed = timed_call(lambda: run_pafno(model, prepared), neural_device)
        return elapsed
    if method == "Deepwave GPU":
        _, elapsed = timed_call(
            lambda: run_deepwave(
                prepared.deepwave_velocity_gpu,
                prepared.source_amplitudes_gpu,
                prepared.source_locations_gpu,
            ),
            neural_device,
        )
        return elapsed
    if method == "Deepwave CPU":
        _, elapsed = timed_call(
            lambda: run_deepwave(
                prepared.deepwave_velocity_cpu,
                prepared.source_amplitudes_cpu,
                prepared.source_locations_cpu,
            ),
            torch.device("cpu"),
        )
        return elapsed
    raise ValueError(method)


def write_csv(rows: list[dict], path: Path) -> None:
    columns = (
        "family", "model", "source_xs", "source_count", "source_z", "resolution", "dt_s",
        "total_time_s", "dt_save_s", "input_frames", "prediction_frames",
        "warmup", "repeat", "method", "device", "latency_ms",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def summarize(rows: list[dict]) -> dict[str, dict[str, float | int]]:
    summary: dict[str, dict[str, float | int]] = {}
    means = {
        method: statistics.fmean(
            float(row["latency_ms"]) for row in rows if row["method"] == method
        )
        for method in METHODS
    }
    cpu_mean = means["Deepwave CPU"]
    for method in METHODS:
        values = [float(row["latency_ms"]) for row in rows if row["method"] == method]
        summary[method] = {
            "count": len(values),
            "mean_ms": means[method],
            "median_ms": statistics.median(values),
            "std_ms": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min_ms": min(values),
            "max_ms": max(values),
            "throughput_models_per_s": 1000.0 / means[method],
            "speedup_vs_deepwave_cpu": cpu_mean / means[method],
        }
    return summary


def cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for PAFNO and Deepwave GPU")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(args.cpu_threads)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    neural_device = torch.device("cuda:0")
    model, config = build_random_pafno(neural_device)
    if int(config.data.history_steps) != HISTORY_STEPS:
        raise ValueError("PAFNO checkpoint/config history length is not 5")

    cases = select_cases(args.model_count)
    print(
        f"models={args.model_count}, cases={len(cases)}, grid={NX}x{NZ}, "
        f"dt={INTERNAL_DT}s, total={TOTAL_TIME}s, dt_save={DT_SAVE}s, "
        f"frames={FRAME_COUNT}, PAFNO={HISTORY_STEPS}+{ROLLOUT_STEPS}, "
        f"sources={SHOT_X}, f0={SOURCE_FREQUENCY}Hz, cpu_threads={args.cpu_threads}, gpu={torch.cuda.get_device_name(0)}",
        flush=True,
    )

    rows: list[dict] = []
    for index, case in enumerate(cases, start=1):
        prepared = prepare_case(case, neural_device)
        print(
            f"[{index:03d}/{len(cases):03d}] {case.family}/{case.model_name} "
            f"sources={case.source_xs}",
            flush=True,
        )
        for method in METHODS:
            for _ in range(args.warmup):
                benchmark_once(method, model, prepared, neural_device)
            for repeat in range(1, args.repeats + 1):
                latency = benchmark_once(method, model, prepared, neural_device)
                rows.append(
                    {
                        "family": case.family,
                        "model": case.model_name,
                        "source_xs": ",".join(map(str, case.source_xs)),
                        "source_count": len(case.source_xs),
                        "source_z": case.source_z,
                        "resolution": NX,
                        "dt_s": INTERNAL_DT,
                        "total_time_s": TOTAL_TIME,
                        "dt_save_s": DT_SAVE,
                        "input_frames": HISTORY_STEPS,
                        "prediction_frames": ROLLOUT_STEPS,
                        "warmup": args.warmup,
                        "repeat": repeat,
                        "method": method,
                        "device": "CPU" if method == "Deepwave CPU" else "GPU",
                        "latency_ms": latency,
                    }
                )
                print(f"  {method:13s} repeat={repeat}: {latency:9.3f} ms", flush=True)
        del prepared

    raw_path = args.output_dir / "efficiency_128_raw.csv"
    write_csv(rows, raw_path)
    report = {
        "metadata": {
            "data_root": str(DATA_ROOT),
            "model_count": args.model_count,
            "case_count": len(cases),
            "source_xs": list(SHOT_X),
            "source_count": len(SHOT_X),
            "resolution": [NX, NZ],
            "grid_spacing_m": GRID_SPACING,
            "internal_dt_s": INTERNAL_DT,
            "total_time_s": TOTAL_TIME,
            "dt_save_s": DT_SAVE,
            "internal_steps": INTERNAL_STEPS,
            "saved_frames": FRAME_COUNT,
            "history_frames": HISTORY_STEPS,
            "prediction_frames": ROLLOUT_STEPS,
            "source_frequency_hz": SOURCE_FREQUENCY,
            "source_peak_time_s": SOURCE_PEAK_TIME,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "model_weights": "random_initialization",
            "neural_input_layout": "(batch, nx, nz, ns, channels)",
            "pafno_input_layout": "(batch, nx, nz, ns, 6)",
            "pafno_output_layout": "(batch, nx, nz, ns, 1)",
            "cpu_threads": args.cpu_threads,
            "cpu": cpu_name(),
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "summary": summarize(rows),
    }
    report_path = args.output_dir / "efficiency_128_metrics.json"
    temporary = report_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(report_path)

    from plot_efficiency_128 import plot_results

    plot_results(raw_path, args.output_dir)
    print(f"saved: {raw_path}")
    print(f"saved: {report_path}")
    for method, item in report["summary"].items():
        print(
            f"{method}: mean={item['mean_ms']:.3f} ms, "
            f"speedup={item['speedup_vs_deepwave_cpu']:.3f}x"
        )


if __name__ == "__main__":
    main()
