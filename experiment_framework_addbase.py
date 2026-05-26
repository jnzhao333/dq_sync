"""
Shared utilities for real and synthetic synchronization experiments.
"""

import csv
import io
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Mapping, Optional, Sequence

import numpy as np
from scipy.io import loadmat, savemat
from scipy.linalg import norm
from scipy.stats import trim_mean

import dq_sync_addbase as dqs


@dataclass(frozen=True)
class MeasurementBundle:
    dq_block_matrix: Optional[np.ndarray] = None
    se3_block_matrix: Optional[np.ndarray] = None


@dataclass(frozen=True)
class BaselineResult:
    runtime: float
    rotation_error: float
    translation_error: float


@dataclass(frozen=True)
class GPMConfig:
    max_iterations: int
    tolerance: float
    stop_mode: str = "step"
    stop_metric: str = "translation"

    def validate(self) -> None:
        if self.max_iterations <= 0:
            raise ValueError("max_iterations must be positive.")
        if self.tolerance < 0:
            raise ValueError("tolerance must be non-negative.")
        if self.stop_mode not in {"step", "delta"}:
            raise ValueError("stop_mode must be one of: step, delta.")
        if self.stop_metric not in {"translation", "rotation", "both"}:
            raise ValueError("stop_metric must be one of: translation, rotation, both.")


@dataclass(frozen=True)
class HybridConfig:
    hadi_warmup_iterations: int = 20

    def validate(self) -> None:
        if self.hadi_warmup_iterations < 0:
            raise ValueError("hadi_warmup_iterations must be non-negative.")


MEAN_ONLY_REDUCERS: Dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda values: float(np.mean(values)),
}


SYNTHETIC_REDUCERS: Dict[str, Callable[[np.ndarray], float]] = {
    "mean": lambda values: float(np.mean(values)),
    "std": lambda values: float(np.std(values)),
    "median": lambda values: float(np.median(values)),
    "trim10": lambda values: float(trim_mean(values, proportiontocut=0.10)),
    "trim15": lambda values: float(trim_mean(values, proportiontocut=0.15)),
}


def resolve_output_dir(repo_root: Path, output_dir: str) -> Path:
    output_path = Path(output_dir)
    if not output_path.is_absolute():
        output_path = repo_root / output_path
    output_path.mkdir(parents=True, exist_ok=True)
    return output_path


def build_measurement_bundle_from_dq_blocks(dq_blocks: np.ndarray) -> MeasurementBundle:
    dq_block_matrix = dqs.mb2bm(dq_blocks)
    se3_block_matrix = dqs.mb2bm(dqs.rt2mat(*dqs.dq2rt(dqs.dqmat2dq(dq_blocks))))
    return MeasurementBundle(
        dq_block_matrix=dq_block_matrix,
        se3_block_matrix=se3_block_matrix,
    )


def normalize_dq_block_vector(vector: np.ndarray) -> np.ndarray:
    return dqs.normalize(dqs.bm2mb(vector))


def convert_arrigoni_estimate_to_dq(estimate: np.ndarray) -> np.ndarray:
    return dqs.dq2dqmat(dqs.rt2dq(*dqs.mat2rt(dqs.bm2mb(estimate))))


def _calculate_mean_errors(estimate: np.ndarray, origin: np.ndarray) -> tuple:
    rotation_errors, translation_errors = dqs.calculateError(estimate, origin)
    return float(np.mean(rotation_errors)), float(np.mean(translation_errors))


def convert_matrix_estimate_to_dq(estimate: np.ndarray) -> np.ndarray:
    return convert_arrigoni_estimate_to_dq(estimate)


def _initialize_gpm_vector(node_count: int) -> np.ndarray:
    initial_guess = dqs.mb2bm(
        dqs.dq2dqmat(dqs.rt2dq(*dqs.randomUniformGaussian((node_count, 1))))
    )
    return initial_guess


def _align_estimate_to_reference(
    estimate: np.ndarray,
    reference: np.ndarray,
) -> np.ndarray:
    aligner = dqs.calculateBestAligner(estimate, reference)
    return estimate @ aligner


def _compute_translation_change(
    current_estimate: np.ndarray,
    previous_estimate: np.ndarray,
) -> float:
    aligned_current = _align_estimate_to_reference(current_estimate, previous_estimate)
    _, current_translation = dqs.dq2rt(dqs.dqmat2dq(aligned_current))
    _, previous_translation = dqs.dq2rt(dqs.dqmat2dq(previous_estimate))
    return float(norm(previous_translation - current_translation))


def _compute_rotation_change(
    current_estimate: np.ndarray,
    previous_estimate: np.ndarray,
) -> float:
    aligned_current = _align_estimate_to_reference(current_estimate, previous_estimate)
    current_rotation, _ = dqs.dq2rt(dqs.dqmat2dq(aligned_current))
    previous_rotation, _ = dqs.dq2rt(dqs.dqmat2dq(previous_estimate))
    current_rotation /= norm(current_rotation, axis=-1, keepdims=True)
    previous_rotation /= norm(previous_rotation, axis=-1, keepdims=True)

    cosine = 2 * np.sum(current_rotation * previous_rotation, axis=-1) ** 2 - 1
    cosine = np.clip(cosine, -1.0, 1.0)
    angular_change = 2 * np.arccos(cosine)
    return float(np.mean(angular_change))


def _compute_dual_quaternion_change(
    current_estimate: np.ndarray,
    previous_estimate: np.ndarray,
) -> float:
    aligned_current = _align_estimate_to_reference(current_estimate, previous_estimate)
    current_dq = dqs.dqmat2dq(aligned_current)
    previous_dq = dqs.dqmat2dq(previous_estimate)
    return float(np.mean(norm(current_dq - previous_dq, axis=-1)))


def _compute_stop_value(
    current_estimate: np.ndarray,
    previous_estimate: np.ndarray,
    stop_metric: str,
) -> float:
    if stop_metric == "translation":
        return _compute_translation_change(current_estimate, previous_estimate)
    if stop_metric == "rotation":
        return _compute_rotation_change(current_estimate, previous_estimate)
    if stop_metric == "both":
        return _compute_dual_quaternion_change(current_estimate, previous_estimate)
    raise ValueError("Unknown stop_metric: {}.".format(stop_metric))


def _should_stop_gpm(
    stop_value: float,
    previous_stop_value: Optional[float],
    config: GPMConfig,
) -> bool:
    if config.stop_mode == "step":
        return stop_value < config.tolerance
    if previous_stop_value is None:
        return False
    return abs(stop_value - previous_stop_value) < config.tolerance


def _normalize_iteration_vector(vector: np.ndarray, mode: str) -> np.ndarray:
    if mode == "per_block":
        return dqs.mb2bm(dqs.normalize(dqs.bm2mb(vector)))
    if mode == "whole_vector":
        return dqs._normalizeVector(vector)
    raise ValueError("Unknown normalization mode: {}.".format(mode))


def _power_iteration_step(
    measurements: MeasurementBundle,
    out: np.ndarray,
    normalization_mode: str,
) -> tuple:
    start = time.perf_counter()
    out = measurements.dq_block_matrix @ out
    out = _normalize_iteration_vector(out, normalization_mode)
    runtime = time.perf_counter() - start
    return out, runtime


def _run_power_iteration_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
    config: GPMConfig,
    normalization_mode: str,
) -> BaselineResult:
    config.validate()
    if measurements.dq_block_matrix is None:
        raise ValueError("Power-iteration baselines require dq_block_matrix measurements.")

    out = _initialize_gpm_vector(measurements.dq_block_matrix.shape[0] // 4)
    runtime = 0.0
    previous_stop_value = None

    for _ in range(config.max_iterations):
        previous_estimate = normalize_dq_block_vector(out)

        out, step_runtime = _power_iteration_step(
            measurements,
            out,
            normalization_mode,
        )
        runtime += step_runtime

        current_estimate = normalize_dq_block_vector(out)
        stop_value = _compute_stop_value(
            current_estimate,
            previous_estimate,
            config.stop_metric,
        )
        if _should_stop_gpm(stop_value, previous_stop_value, config):
            out = dqs.mb2bm(current_estimate)
            break
        previous_stop_value = stop_value

    estimate = normalize_dq_block_vector(out)
    rotation_error, translation_error = _calculate_mean_errors(estimate, origin)
    return BaselineResult(runtime, rotation_error, translation_error)


def run_gpm_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
    config: GPMConfig,
) -> BaselineResult:
    return _run_power_iteration_baseline(
        measurements,
        origin,
        config,
        normalization_mode="per_block",
    )


def run_hadi_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
    config: GPMConfig,
) -> BaselineResult:
    return _run_power_iteration_baseline(
        measurements,
        origin,
        config,
        normalization_mode="whole_vector",
    )


def run_hybrid_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
    config: GPMConfig,
    hybrid_config: HybridConfig,
) -> BaselineResult:
    config.validate()
    hybrid_config.validate()
    if measurements.dq_block_matrix is None:
        raise ValueError("Hybrid baseline requires dq_block_matrix measurements.")

    out = _initialize_gpm_vector(measurements.dq_block_matrix.shape[0] // 4)
    runtime = 0.0

    warmup_iterations = min(hybrid_config.hadi_warmup_iterations, config.max_iterations)
    for _ in range(warmup_iterations):
        out, step_runtime = _power_iteration_step(
            measurements,
            out,
            normalization_mode="whole_vector",
        )
        runtime += step_runtime

    previous_stop_value = None
    remaining_iterations = config.max_iterations - warmup_iterations
    for _ in range(remaining_iterations):
        previous_estimate = normalize_dq_block_vector(out)

        out, step_runtime = _power_iteration_step(
            measurements,
            out,
            normalization_mode="per_block",
        )
        runtime += step_runtime

        current_estimate = normalize_dq_block_vector(out)
        stop_value = _compute_stop_value(
            current_estimate,
            previous_estimate,
            config.stop_metric,
        )
        if _should_stop_gpm(stop_value, previous_stop_value, config):
            out = dqs.mb2bm(current_estimate)
            break
        previous_stop_value = stop_value

    estimate = normalize_dq_block_vector(out)
    rotation_error, translation_error = _calculate_mean_errors(estimate, origin)
    return BaselineResult(runtime, rotation_error, translation_error)


def run_arrigoni_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
) -> BaselineResult:
    if measurements.se3_block_matrix is None:
        raise ValueError("Arrigoni baseline requires se3_block_matrix measurements.")

    start = time.perf_counter()
    estimate = dqs.arrigoni(measurements.se3_block_matrix)
    runtime = time.perf_counter() - start

    estimate = convert_arrigoni_estimate_to_dq(estimate)
    rotation_error, translation_error = _calculate_mean_errors(estimate, origin)
    return BaselineResult(runtime, rotation_error, translation_error)


def run_doherty_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
) -> BaselineResult:
    if measurements.se3_block_matrix is None:
        raise ValueError("Doherty baseline requires se3_block_matrix measurements.")

    start = time.perf_counter()
    estimate = dqs.doherty(measurements.se3_block_matrix)
    runtime = time.perf_counter() - start

    estimate = convert_matrix_estimate_to_dq(estimate)
    rotation_error, translation_error = _calculate_mean_errors(estimate, origin)
    return BaselineResult(runtime, rotation_error, translation_error)



def run_rosen_baseline(
    measurements: MeasurementBundle,
    origin: np.ndarray,
    repo_root: Path,
) -> BaselineResult:
    if measurements.se3_block_matrix is None:
        raise ValueError("Rosen baseline requires se3_block_matrix measurements.")

    try:
        import matlab.engine
    except ImportError as exc:
        raise ImportError(
            "matlab.engine is required when the rosen baseline is enabled."
        ) from exc

    examples_dir = repo_root / "sdr_rosen" / "examples"
    savemat(str(examples_dir / "C_rosen.mat"), {"C_rosen": measurements.se3_block_matrix})

    engine = matlab.engine.start_matlab()
    try:
        engine.cd(str(repo_root / "sdr_rosen"), nargout=0)
        capture = io.StringIO()
        engine.dealpath(nargout=0, stdout=capture)
        runtime = float(engine.pointset_rosen(nargout=1, stdout=capture))
    finally:
        engine.quit()

    rotation_data = loadmat(str(examples_dir / "r_rosen.mat"))
    translation_data = loadmat(str(examples_dir / "t_rosen.mat"))
    node_count = origin.shape[0]
    rotation = rotation_data["r_rosen"].reshape(node_count, 1, 4)
    translation = translation_data["t_rosen"].reshape(node_count, 1, 3)
    estimate = dqs.dq2dqmat(dqs.rt2dq(rotation, translation))

    rotation_error, translation_error = _calculate_mean_errors(estimate, origin)
    return BaselineResult(runtime, rotation_error, translation_error)


def build_baseline_registry(
    repo_root: Path,
    gpm_config: GPMConfig,
    hadi_config: GPMConfig,
    hybrid_config: HybridConfig,
) -> Dict[str, Callable[[MeasurementBundle, np.ndarray], BaselineResult]]:
    return {
        "gpm": lambda measurements, origin: run_gpm_baseline(
            measurements,
            origin,
            gpm_config,
        ),
        "hadi": lambda measurements, origin: run_hadi_baseline(
            measurements,
            origin,
            hadi_config,
        ),
        "hybrid": lambda measurements, origin: run_hybrid_baseline(
            measurements,
            origin,
            gpm_config,
            hybrid_config,
        ),
        "arrigoni": lambda measurements, origin: run_arrigoni_baseline(
            measurements,
            origin,
        ),
        "doherty": lambda measurements, origin: run_doherty_baseline(
            measurements,
            origin,
        ),
        "rosen": lambda measurements, origin: run_rosen_baseline(
            measurements,
            origin,
            repo_root,
        ),
    }


def resolve_requested_baselines(
    requested: Sequence[str],
    baseline_registry: Mapping[str, Callable],
) -> list:
    normalized = []
    for name in requested:
        normalized_name = name.lower()
        if normalized_name not in normalized:
            normalized.append(normalized_name)

    if not normalized:
        raise ValueError("At least one baseline must be enabled.")

    unknown = sorted(set(normalized) - set(baseline_registry))
    if unknown:
        raise ValueError(
            "Unknown baselines: {}. Available baselines: {}.".format(
                ", ".join(unknown),
                ", ".join(sorted(baseline_registry)),
            )
        )
    return normalized


def execute_baselines(
    baseline_names: Sequence[str],
    baseline_registry: Mapping[str, Callable],
    measurements: MeasurementBundle,
    origin: np.ndarray,
) -> Dict[str, BaselineResult]:
    results = {}
    for baseline_name in baseline_names:
        results[baseline_name] = baseline_registry[baseline_name](measurements, origin)
    return results


def metric_columns(baseline_names: Sequence[str]) -> list:
    columns = []
    metric_prefixes = ("time", "rerrors", "terrors")
    for metric_prefix in metric_prefixes:
        for baseline_name in baseline_names:
            columns.append(f"{metric_prefix}_{baseline_name}")
    return columns


def summary_columns(
    baseline_names: Sequence[str],
    reducers: Mapping[str, Callable[[np.ndarray], float]],
) -> list:
    columns = []
    for reducer_name in reducers:
        for metric_name in metric_columns(baseline_names):
            columns.append(f"{reducer_name}_{metric_name}")
    return columns


def make_trial_row(
    params: Mapping[str, float],
    trial_index: int,
    baseline_results: Mapping[str, BaselineResult],
) -> Dict[str, float]:
    row = dict(params)
    row["trial"] = trial_index
    for baseline_name, result in baseline_results.items():
        row[f"time_{baseline_name}"] = result.runtime
        row[f"rerrors_{baseline_name}"] = result.rotation_error
        row[f"terrors_{baseline_name}"] = result.translation_error
    return row


def make_summary_row(
    params: Mapping[str, float],
    trial_rows: Sequence[Mapping[str, float]],
    baseline_names: Sequence[str],
    reducers: Mapping[str, Callable[[np.ndarray], float]],
) -> Dict[str, float]:
    summary_row = dict(params)
    for reducer_name, reducer in reducers.items():
        for column_name in metric_columns(baseline_names):
            values = np.asarray([row[column_name] for row in trial_rows], dtype=float)
            summary_row[f"{reducer_name}_{column_name}"] = reducer(values)
    return summary_row


def open_csv_writer(path: Path, fieldnames: Sequence[str]) -> tuple:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = path.open("w", newline="")
    writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
    writer.writeheader()
    handle.flush()
    return handle, writer


def flush_row(handle, writer, row: Mapping[str, float]) -> None:
    writer.writerow(row)
    handle.flush()


def baseline_tag(baseline_names: Sequence[str]) -> str:
    return "-".join(baseline_names)
