#!/usr/bin/env python3
"""Profile real Qwen3-8B attention backends and quantify softmax share.

The softmax percentage uses ``self_cuda_time_total`` only for key-averaged
events whose device type is CUDA.  CPU aten attribution and physical CUDA
events coexist in the profiler output, so including both would double count.
The reported Amdahl value is the theoretical maximum end-to-end speedup if all
separately attributable softmax CUDA time vanished.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
from torch.autograd import DeviceType
from torch.profiler import ProfilerActivity, profile

from models.qwen3 import (
    BACKEND_METADATA,
    DEFAULT_MODEL_PATH,
    QWEN3_BACKENDS,
    fixed_token_batch,
    last_logits_kwargs,
    load_dispatch_table,
    load_qwen3,
    qwen3_attention_backend,
)


def _parse_backends(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values or any(value not in QWEN3_BACKENDS for value in values):
        raise argparse.ArgumentTypeError(f"choose a comma-separated subset of {QWEN3_BACKENDS}")
    return list(dict.fromkeys(values))


def _event_time(event: Any, preferred: str, fallback: str) -> float:
    value = getattr(event, preferred, None)
    if value is None:
        value = getattr(event, fallback, 0.0)
    return float(value or 0.0)


def _operator_rows(profiler: Any) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for event in profiler.key_averages(group_by_input_shape=True):
        device_type = getattr(event, "device_type", None)
        device_type_name = getattr(device_type, "name", str(device_type))
        rows.append({
            "operator": event.key,
            "device_type": device_type_name,
            "is_cuda_physical_event": device_type == DeviceType.CUDA,
            "count": event.count,
            "self_cpu_time_total_us": float(event.self_cpu_time_total),
            "cpu_time_total_us": float(event.cpu_time_total),
            "self_cuda_time_total_us": _event_time(event, "self_cuda_time_total", "self_device_time_total"),
            "cuda_time_total_us": _event_time(event, "cuda_time_total", "device_time_total"),
            "self_device_time_total_us": float(getattr(event, "self_device_time_total", 0.0) or 0.0),
            "device_time_total_us": float(getattr(event, "device_time_total", 0.0) or 0.0),
            "cpu_memory_usage_bytes": int(getattr(event, "cpu_memory_usage", 0) or 0),
            "cuda_memory_usage_bytes": int(
                getattr(event, "cuda_memory_usage", getattr(event, "device_memory_usage", 0)) or 0
            ),
            "input_shapes": str(getattr(event, "input_shapes", "")),
        })
    rows.sort(key=lambda row: row["self_cuda_time_total_us"], reverse=True)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def _workload(model: Any, input_ids: torch.Tensor, attention_mask: torch.Tensor,
              phase: str, decode_tokens: int) -> None:
    kwargs = last_logits_kwargs(model, True)
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=phase == "decode",
        return_dict=True,
        **kwargs,
    )
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    if phase == "prefill":
        return
    past_key_values = outputs.past_key_values
    for _ in range(decode_tokens - 1):
        attention_mask = torch.cat(
            (attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype,
                                        device=attention_mask.device)),
            dim=1,
        )
        outputs = model(
            input_ids=next_token,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
            **kwargs,
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values


def _summarize(backend: str, rows: list[dict[str, Any]], trace_path: Path,
               operators_path: Path, active_implementation: str) -> dict[str, Any]:
    # key_averages contains both CPU aten attribution and the physical CUDA
    # kernel/memcpy events.  Summing both double counts GPU time.  Only leaf
    # events whose device_type is CUDA enter the Amdahl numerator/denominator;
    # CPU aten rows remain useful solely as dispatch-route evidence.
    physical_cuda_rows = [row for row in rows if row["is_cuda_physical_event"]]
    total_self_cuda = sum(max(0.0, row["self_cuda_time_total_us"])
                          for row in physical_cuda_rows)
    softmax_rows = [row for row in physical_cuda_rows if "softmax" in row["operator"].lower()]
    softmax_self_cuda = sum(max(0.0, row["self_cuda_time_total_us"]) for row in softmax_rows)
    fraction = softmax_self_cuda / total_self_cuda if total_self_cuda else 0.0
    sdpa_markers = sorted({row["operator"] for row in rows
                           if "scaled_dot_product" in row["operator"].lower()})
    sdpa_backend_patterns = {
        "flash": ("flash_attention", "flash_fwd", "fmha_fwd"),
        "efficient": ("efficient_attention", "memory_efficient", "mem_efficient"),
        "math": ("scaled_dot_product_attention_math", "_safe_softmax"),
    }
    sdpa_backend_markers = {
        kind: sorted({row["operator"] for row in rows
                      if any(pattern in row["operator"].lower() for pattern in patterns)})
        for kind, patterns in sdpa_backend_patterns.items()
    }
    detected_sdpa_backends = [kind for kind, markers in sdpa_backend_markers.items() if markers]
    custom_patterns = {
        "adaptive": ("naive_softmax_kernel", "block_softmax_kernel", "warp_softmax_kernel",
                     "vectorized_softmax_kernel", "online_softmax_kernel"),
        "fused": ("fused_softmax_kernel",),
    }
    expected_custom_patterns = custom_patterns.get(backend, ())
    custom_kernel_markers = sorted({
        row["operator"] for row in physical_cuda_rows
        if any(pattern in row["operator"].lower() for pattern in expected_custom_patterns)
    })
    custom_kernel_verified = backend not in custom_patterns or bool(custom_kernel_markers)
    sdpa_route_verified = (
        backend != "sdpa" or (bool(sdpa_markers) and bool(detected_sdpa_backends))
    )
    cuda_timing_verified = math.isfinite(total_self_cuda) and total_self_cuda > 0.0
    return {
        "backend": backend,
        "status": "ok",
        "cast_fused": BACKEND_METADATA[backend]["cast_fused"],
        "total_self_cuda_time_us": total_self_cuda,
        "softmax_self_cuda_time_us": softmax_self_cuda,
        "softmax_self_cuda_fraction": fraction,
        "amdahl_max_speedup_if_softmax_free": 1.0 / (1.0 - fraction) if fraction < 1.0 else math.inf,
        "softmax_operator_count": len(softmax_rows),
        "softmax_operators": [row["operator"] for row in softmax_rows],
        "cuda_physical_event_count": len(physical_cuda_rows),
        "cuda_timing_verified": cuda_timing_verified,
        "sdpa_operator_markers": sdpa_markers,
        "sdpa_backend_markers": sdpa_backend_markers,
        "detected_sdpa_backends": detected_sdpa_backends,
        "custom_kernel_markers": custom_kernel_markers,
        "custom_kernel_verified": custom_kernel_verified,
        "configured_attn_implementation": active_implementation,
        "backend_route_verified": (
            active_implementation == ("sdpa" if backend == "sdpa" else "eager")
            and sdpa_route_verified
            and custom_kernel_verified
            and cuda_timing_verified
        ),
        "gqa_route": (
            "Transformers Qwen3Attention.forward -> ALL_ATTENTION_FUNCTIONS['sdpa']; "
            "the Transformers SDPA interface owns repeat_kv"
            if backend == "sdpa" else
            "Qwen3 eager-compatible function calls repeat_kv before score matmul"
        ),
        "attribution": (
            "denominator is CUDA-device physical events only; numerator is CUDA-device events with "
            "'softmax' in the kernel name; CPU aten attribution rows are excluded to avoid double counting"
        ),
        "trace_json": str(trace_path),
        "operators_csv": str(operators_path),
    }


def run(args: argparse.Namespace) -> int:
    warmup = 1 if args.quick and args.warmup is None else (3 if args.warmup is None else args.warmup)
    repeats = 1 if args.quick and args.repeats is None else (3 if args.repeats is None else args.repeats)
    input_length = 128 if args.quick and args.input_length is None else (1024 if args.input_length is None else args.input_length)
    decode_tokens = 4 if args.quick and args.decode_tokens is None else (16 if args.decode_tokens is None else args.decode_tokens)
    if warmup < 0 or repeats <= 0 or input_length <= 0 or decode_tokens <= 0:
        raise ValueError("warmup must be non-negative; repeats, input length, and decode tokens must be positive")

    load_dispatch_table(args.dispatch_table)
    model, tokenizer = load_qwen3(args.model_path)
    input_ids, attention_mask = fixed_token_batch(tokenizer, args.batch_size, input_length)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(args.output_dir) if args.output_dir else ROOT / "results" / f"profile_qwen3_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries: list[dict[str, Any]] = []
    failed = False

    for backend in args.backends:
        trace_path = output_dir / f"{backend}_{args.phase}_trace.json"
        operators_path = output_dir / f"{backend}_{args.phase}_operators.csv"
        try:
            with qwen3_attention_backend(model, backend, block_size=args.block_size):
                active_implementation = model.config._attn_implementation
                for _ in range(warmup):
                    _workload(model, input_ids, attention_mask, args.phase, decode_tokens)
                torch.cuda.synchronize()
                with profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=True,
                    profile_memory=True,
                    with_stack=args.with_stack,
                ) as profiler:
                    for _ in range(repeats):
                        _workload(model, input_ids, attention_mask, args.phase, decode_tokens)
                        profiler.step()
                torch.cuda.synchronize()
            profiler.export_chrome_trace(str(trace_path))
            rows = _operator_rows(profiler)
            _write_csv(operators_path, rows)
            summary = _summarize(
                backend, rows, trace_path, operators_path, active_implementation
            )
            if not summary["backend_route_verified"]:
                summary["status"] = "verification_failed"
                summary["error"] = (
                    "active attention config or profiler operator marker did not verify the requested backend"
                )
                failed = True
            summaries.append(summary)
        except Exception as exc:
            is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()
            summaries.append({
                "backend": backend,
                "status": "oom" if is_oom else "error",
                "error": repr(exc),
            })
            failed = failed or not is_oom
            torch.cuda.empty_cache()

    _write_csv(output_dir / "summary.csv", summaries)
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "dtype": "bfloat16",
        "phase": args.phase,
        "batch_size": args.batch_size,
        "input_length": input_length,
        "decode_tokens": decode_tokens if args.phase == "decode" else None,
        "warmup": warmup,
        "repeats": repeats,
        "block_size": args.block_size,
        "num_attention_heads": getattr(model.config, "num_attention_heads", None),
        "num_key_value_heads": getattr(model.config, "num_key_value_heads", None),
        "num_key_value_groups": (
            getattr(model.config, "num_attention_heads", 0)
            // getattr(model.config, "num_key_value_heads", 1)
        ),
        "self_cuda_sum_is_non_nested": True,
        "cuda_physical_events_only": True,
        "summaries": summaries,
    }
    (output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"output_dir": str(output_dir), "summaries": summaries}, ensure_ascii=False, indent=2))
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dispatch-table")
    parser.add_argument("--backends", type=_parse_backends, default=list(QWEN3_BACKENDS))
    parser.add_argument("--phase", choices=("prefill", "decode"), default="prefill")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--input-length", type=int)
    parser.add_argument("--decode-tokens", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--output-dir")
    parser.add_argument("--with-stack", action="store_true")
    parser.add_argument("--quick", action="store_true")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
