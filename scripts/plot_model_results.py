#!/usr/bin/env python3
"""Plot measured Qwen3 model results and bootstrap paired trial ratios."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


BACKEND_ORDER = ["eager", "adaptive", "fused", "sdpa"]
COLORS = {
    "eager": "#333333",
    "adaptive": "#0066cc",
    "fused": "#d47615",
    "sdpa": "#1b9e77",
}
PAIR_KEYS = ["batch_size", "input_length", "output_length", "trial"]
RATIO_METRICS = {
    "ttft_wall_ms": "baseline_over_candidate",
    "ttft_gpu_ms": "baseline_over_candidate",
    "tpot_wall_ms": "baseline_over_candidate",
    "tpot_gpu_ms": "baseline_over_candidate",
    "e2e_wall_ms": "baseline_over_candidate",
    "e2e_gpu_ms": "baseline_over_candidate",
    "throughput_tokens_s": "candidate_over_baseline",
    "decode_throughput_tokens_s": "candidate_over_baseline",
    "peak_allocated_bytes": "baseline_over_candidate",
    "peak_reserved_bytes": "baseline_over_candidate",
}


def _finite_positive(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return values.notna() & np.isfinite(values) & (values > 0)


def _native(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _json_safe_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for row in frame.to_dict("records"):
        cleaned: dict[str, Any] = {}
        for key, value in row.items():
            value = _native(value)
            if value is None or (isinstance(value, float) and not math.isfinite(value)):
                cleaned[key] = None
            else:
                cleaned[key] = value
        records.append(cleaned)
    return records


def _ratio_summary(ratios: np.ndarray, rng: np.random.Generator,
                   bootstrap_samples: int) -> dict[str, Any]:
    logs = np.log(ratios)
    if len(logs) == 1:
        lower = upper = float(ratios[0])
    else:
        sampled = rng.choice(logs, size=(bootstrap_samples, len(logs)), replace=True)
        bootstrap_geomeans = np.exp(sampled.mean(axis=1))
        lower, upper = np.quantile(bootstrap_geomeans, [0.025, 0.975]).tolist()
    return {
        "n_pairs": int(len(ratios)),
        "geometric_mean": float(np.exp(logs.mean())),
        "median": float(np.median(ratios)),
        "arithmetic_mean": float(np.mean(ratios)),
        "min": float(np.min(ratios)),
        "max": float(np.max(ratios)),
        "bootstrap_95_ci_geometric_mean": [float(lower), float(upper)],
    }


def _paired_ratios(details: pd.DataFrame, bootstrap_samples: int,
                   seed: int) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]]]:
    measured = details[(details["phase"] == "measure") & (details["status"] == "ok")].copy()
    eager = measured[measured["backend"] == "eager"]
    candidates = sorted(set(measured["backend"]) - {"eager"},
                        key=lambda item: BACKEND_ORDER.index(item) if item in BACKEND_ORDER else 99)
    rng = np.random.default_rng(seed)
    trial_rows: list[dict[str, Any]] = []

    for backend in candidates:
        candidate = measured[measured["backend"] == backend]
        for metric, direction in RATIO_METRICS.items():
            if metric not in measured.columns:
                continue
            left = eager[PAIR_KEYS + [metric]].rename(columns={metric: "baseline_value"})
            right = candidate[PAIR_KEYS + [metric]].rename(columns={metric: "candidate_value"})
            paired = left.merge(right, on=PAIR_KEYS, how="inner", validate="one_to_one")
            valid = _finite_positive(paired["baseline_value"]) & _finite_positive(paired["candidate_value"])
            paired = paired[valid].copy()
            if direction == "baseline_over_candidate":
                paired["ratio"] = paired["baseline_value"] / paired["candidate_value"]
            else:
                paired["ratio"] = paired["candidate_value"] / paired["baseline_value"]
            for record in paired.to_dict("records"):
                trial_rows.append({
                    "backend": backend,
                    "metric": metric,
                    "ratio_direction": direction,
                    **{key: _native(record[key]) for key in PAIR_KEYS},
                    "baseline_value": _native(record["baseline_value"]),
                    "candidate_value": _native(record["candidate_value"]),
                    "paired_ratio": _native(record["ratio"]),
                })

    trial_frame = pd.DataFrame(trial_rows)
    overall: dict[str, Any] = {}
    by_case: list[dict[str, Any]] = []
    if trial_frame.empty:
        return trial_rows, overall, by_case

    for (backend, metric), group in trial_frame.groupby(["backend", "metric"], sort=True):
        ratios = group["paired_ratio"].to_numpy(dtype=float)
        overall.setdefault(backend, {})[metric] = {
            "ratio_direction": group["ratio_direction"].iloc[0],
            **_ratio_summary(ratios, rng, bootstrap_samples),
        }
    case_keys = ["backend", "metric", "batch_size", "input_length", "output_length"]
    for group_key, group in trial_frame.groupby(case_keys, sort=True):
        backend, metric, batch_size, input_length, output_length = group_key
        ratios = group["paired_ratio"].to_numpy(dtype=float)
        by_case.append({
            "backend": backend,
            "metric": metric,
            "ratio_direction": group["ratio_direction"].iloc[0],
            "batch_size": _native(batch_size),
            "input_length": _native(input_length),
            "output_length": _native(output_length),
            **_ratio_summary(ratios, rng, bootstrap_samples),
        })
    return trial_rows, overall, by_case


def _sweeps(aggregate: pd.DataFrame) -> list[tuple[str, str, pd.DataFrame]]:
    successful = aggregate[(aggregate["status"] == "ok") & (aggregate["successful_repeats"] > 0)].copy()
    if successful.empty:
        return []
    base_batch = int(successful["batch_size"].min())
    base_output = int(successful["output_length"].min())
    input_values = sorted(successful["input_length"].unique())
    base_input = 512 if 512 in input_values else int(input_values[0])
    candidates = [
        ("Input length", "input_length",
         successful[(successful["batch_size"] == base_batch)
                    & (successful["output_length"] == base_output)]),
        ("Batch size", "batch_size",
         successful[(successful["input_length"] == base_input)
                    & (successful["output_length"] == base_output)]),
        ("Output length", "output_length",
         successful[(successful["input_length"] == base_input)
                    & (successful["batch_size"] == base_batch)]),
    ]
    varying = [candidate for candidate in candidates if candidate[2][candidate[1]].nunique() > 1]
    return varying or [candidates[0]]


def _ordered_backends(frame: pd.DataFrame) -> list[str]:
    present = set(frame["backend"])
    ordered = [backend for backend in BACKEND_ORDER if backend in present]
    return ordered + sorted(present - set(ordered))


def _plot_metric(aggregate: pd.DataFrame, sweeps: list[tuple[str, str, pd.DataFrame]],
                 metric: str, ylabel: str, output_path: Path,
                 transform: Callable[[pd.Series], pd.Series] | None = None) -> None:
    if metric not in aggregate.columns or not sweeps:
        return
    fig, axes = plt.subplots(1, len(sweeps), figsize=(5.2 * len(sweeps), 4.2), squeeze=False)
    for axis, (title, x_column, frame) in zip(axes[0], sweeps):
        for backend in _ordered_backends(frame):
            group = frame[frame["backend"] == backend].sort_values(x_column)
            if group.empty:
                continue
            values = group[metric]
            if transform is not None:
                values = transform(values)
            axis.plot(group[x_column], values, marker="o", linewidth=1.8,
                      label=backend, color=COLORS.get(backend))
        if frame[x_column].nunique() > 1 and all(float(value) > 0 for value in frame[x_column].unique()):
            axis.set_xscale("log", base=2)
        axis.set_title(title)
        axis.set_xlabel(x_column.replace("_", " ").title())
        axis.set_ylabel(ylabel)
        axis.grid(alpha=0.22)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    if handles:
        axes[0][-1].legend(handles, labels, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def _plot_memory(aggregate: pd.DataFrame, sweeps: list[tuple[str, str, pd.DataFrame]],
                 output_path: Path) -> None:
    metrics = [
        ("peak_allocated_bytes_median", "Peak allocated (GiB)"),
        ("peak_reserved_bytes_median", "Peak reserved (GiB)"),
    ]
    metrics = [item for item in metrics if item[0] in aggregate.columns]
    if not metrics or not sweeps:
        return
    fig, axes = plt.subplots(len(metrics), len(sweeps),
                             figsize=(5.2 * len(sweeps), 3.8 * len(metrics)), squeeze=False)
    for row_index, (metric, ylabel) in enumerate(metrics):
        for column_index, (title, x_column, frame) in enumerate(sweeps):
            axis = axes[row_index][column_index]
            for backend in _ordered_backends(frame):
                group = frame[frame["backend"] == backend].sort_values(x_column)
                if group.empty:
                    continue
                axis.plot(group[x_column], group[metric] / (1024.0 ** 3), marker="o",
                          linewidth=1.8, label=backend, color=COLORS.get(backend))
            if frame[x_column].nunique() > 1:
                axis.set_xscale("log", base=2)
            axis.set_title(title)
            axis.set_xlabel(x_column.replace("_", " ").title())
            axis.set_ylabel(ylabel)
            axis.grid(alpha=0.22)
    handles, labels = axes[0][-1].get_legend_handles_labels()
    if handles:
        axes[0][-1].legend(handles, labels, fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def run(args: argparse.Namespace) -> int:
    aggregate_path = Path(args.aggregate)
    details_path = Path(args.details)
    if not aggregate_path.is_file() or not details_path.is_file():
        raise FileNotFoundError(f"required inputs are missing: {aggregate_path}, {details_path}")
    if args.bootstrap_samples <= 0:
        raise ValueError("bootstrap_samples must be positive")
    aggregate = pd.read_csv(aggregate_path)
    details = pd.read_csv(details_path)
    required_aggregate = {"backend", "batch_size", "input_length", "output_length",
                          "status", "successful_repeats"}
    required_details = required_aggregate - {"successful_repeats"} | {"phase", "trial"}
    if missing := required_aggregate - set(aggregate.columns):
        raise ValueError(f"aggregate CSV lacks required columns: {sorted(missing)}")
    if missing := required_details - set(details.columns):
        raise ValueError(f"details CSV lacks required columns: {sorted(missing)}")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.dpi": 180,
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })
    sweeps = _sweeps(aggregate)
    plot_paths = {
        "ttft": output_dir / "model_ttft.png",
        "tpot": output_dir / "model_tpot.png",
        "throughput": output_dir / "model_throughput.png",
        "memory": output_dir / "model_memory.png",
    }
    _plot_metric(aggregate, sweeps, "ttft_wall_ms_median", "Wall TTFT (ms)", plot_paths["ttft"])
    _plot_metric(aggregate, sweeps, "tpot_wall_ms_median", "Wall TPOT (ms/token)", plot_paths["tpot"])
    _plot_metric(aggregate, sweeps, "throughput_tokens_s_median", "Throughput (tokens/s)",
                 plot_paths["throughput"])
    _plot_memory(aggregate, sweeps, plot_paths["memory"])

    trial_ratios, paired_overall, paired_by_case = _paired_ratios(
        details, args.bootstrap_samples, args.seed
    )
    oom_mask = aggregate["oom"].fillna(False).astype(bool) if "oom" in aggregate.columns else False
    bad_cases = aggregate[(aggregate["status"] != "ok") | oom_mask]
    summary = {
        "aggregate_csv": str(aggregate_path),
        "details_csv": str(details_path),
        "ratio_interpretation": "all paired ratios are oriented so values above 1 favor the candidate backend",
        "pair_keys": PAIR_KEYS,
        "bootstrap": {
            "method": "paired nonparametric bootstrap of per-trial log ratios",
            "samples": args.bootstrap_samples,
            "seed": args.seed,
            "confidence_interval": 0.95,
            "center": "geometric mean",
        },
        "paired_ratio_summary": paired_overall,
        "paired_ratio_summary_by_case": paired_by_case,
        "paired_trial_ratios": trial_ratios,
        "failed_or_oom_cases": _json_safe_records(bad_cases),
        "plots": {name: str(path) for name, path in plot_paths.items() if path.exists()},
    }
    summary_path = Path(args.summary)
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({
        "summary": str(summary_path),
        "plots": summary["plots"],
        "paired_trial_count": len(trial_ratios),
    }, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aggregate", default="results/model_aggregate.csv")
    parser.add_argument("--details", default="results/model_details.csv")
    parser.add_argument("--output-dir", default="results/figures")
    parser.add_argument("--summary", default="results/model_summary.json")
    parser.add_argument("--bootstrap-samples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261205)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
