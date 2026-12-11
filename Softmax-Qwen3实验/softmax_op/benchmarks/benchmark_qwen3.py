#!/usr/bin/env python3
"""End-to-end Qwen3-8B BF16 attention benchmark.

The default matrix varies input length while holding batch/output length at
their first values.  ``--matrix axes`` also varies requested batch and output
values one axis at a time; use ``--matrix cartesian`` only when the full product
is intentional.  Generation is a manual fixed-length greedy loop and ignores
EOS so every measured run performs the same number of decode steps.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import platform
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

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

DEFAULT_INPUT_LENGTHS = [128, 256, 512, 1024, 2048, 4096]
DEFAULT_BATCH_SIZES = [1]
DEFAULT_OUTPUT_LENGTHS = [32]


def _parse_int_list(value: str) -> list[int]:
    try:
        values = [int(item.strip()) for item in value.split(",") if item.strip()]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    if not values or any(value <= 0 for value in values):
        raise argparse.ArgumentTypeError("expected a comma-separated list of positive integers")
    return values


def _parse_backends(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in values if item not in QWEN3_BACKENDS]
    if not values or invalid:
        raise argparse.ArgumentTypeError(f"invalid backends {invalid}; choose from {QWEN3_BACKENDS}")
    return list(dict.fromkeys(values))


def _conditions(inputs: list[int], batches: list[int], outputs: list[int], matrix: str) -> list[tuple[int, int, int]]:
    if matrix == "cartesian":
        return [(batch, input_length, output_length)
                for batch in batches for input_length in inputs for output_length in outputs]
    base_batch, base_input, base_output = batches[0], inputs[0], outputs[0]
    if 512 in inputs:
        base_input = 512
    cases = [(base_batch, input_length, base_output) for input_length in inputs]
    cases.extend((batch, base_input, base_output) for batch in batches)
    cases.extend((base_batch, base_input, output_length) for output_length in outputs)
    return list(dict.fromkeys(cases))


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


@torch.inference_mode()
def _generate_once(
    model: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    output_length: int,
    *,
    last_logits_only: bool,
) -> dict[str, Any]:
    """Measure one fresh-cache, fixed-length greedy generation."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base_allocated = torch.cuda.memory_allocated()
    base_reserved = torch.cuda.memory_reserved()
    logits_kwargs = last_logits_kwargs(model, last_logits_only)

    prefill_start_event = torch.cuda.Event(enable_timing=True)
    prefill_end_event = torch.cuda.Event(enable_timing=True)
    decode_start_event = torch.cuda.Event(enable_timing=True)
    decode_end_event = torch.cuda.Event(enable_timing=True)

    e2e_wall_start = time.perf_counter()
    prefill_start_event.record()
    outputs = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        use_cache=True,
        return_dict=True,
        **logits_kwargs,
    )
    next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    # Keep the device scalar alive, but defer .item() until after both timing
    # intervals so token reporting cannot introduce an extra TTFT sync.
    first_generated_token_device = next_token[0, 0].detach()
    past_key_values = outputs.past_key_values
    prefill_end_event.record()
    prefill_end_event.synchronize()
    ttft_wall_ms = (time.perf_counter() - e2e_wall_start) * 1000.0
    ttft_gpu_ms = prefill_start_event.elapsed_time(prefill_end_event)
    del outputs

    decode_wall_start = time.perf_counter()
    decode_start_event.record()
    for _ in range(output_length - 1):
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
            **logits_kwargs,
        )
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        past_key_values = outputs.past_key_values
        del outputs
    decode_end_event.record()
    decode_end_event.synchronize()
    decode_wall_ms = (time.perf_counter() - decode_wall_start) * 1000.0
    decode_gpu_ms = decode_start_event.elapsed_time(decode_end_event)
    e2e_wall_ms = (time.perf_counter() - e2e_wall_start) * 1000.0

    decode_steps = max(0, output_length - 1)
    batch_size = input_ids.shape[0]
    peak_allocated = torch.cuda.max_memory_allocated()
    peak_reserved = torch.cuda.max_memory_reserved()
    result = {
        "ttft_wall_ms": ttft_wall_ms,
        "ttft_gpu_ms": ttft_gpu_ms,
        "decode_wall_ms": decode_wall_ms,
        "decode_gpu_ms": decode_gpu_ms,
        "e2e_wall_ms": e2e_wall_ms,
        "e2e_gpu_ms": ttft_gpu_ms + decode_gpu_ms,
        "tpot_wall_ms": decode_wall_ms / decode_steps if decode_steps else 0.0,
        "tpot_gpu_ms": decode_gpu_ms / decode_steps if decode_steps else 0.0,
        "throughput_tokens_s": batch_size * output_length / (e2e_wall_ms / 1000.0),
        "decode_throughput_tokens_s": (
            batch_size * decode_steps / (decode_wall_ms / 1000.0) if decode_steps else math.nan
        ),
        "peak_allocated_bytes": peak_allocated,
        "peak_reserved_bytes": peak_reserved,
        "peak_incremental_allocated_bytes": max(0, peak_allocated - base_allocated),
        "peak_incremental_reserved_bytes": max(0, peak_reserved - base_reserved),
        "first_generated_token": int(first_generated_token_device.item()),
    }
    del past_key_values, next_token, first_generated_token_device
    return result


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


def _aggregate(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    keys = ("backend", "batch_size", "input_length", "output_length")
    for row in rows:
        if row.get("phase") == "measure" or row.get("status") != "ok":
            groups[tuple(row.get(key) for key in keys)].append(row)

    metrics = [
        "ttft_wall_ms", "ttft_gpu_ms", "tpot_wall_ms", "tpot_gpu_ms",
        "e2e_wall_ms", "e2e_gpu_ms", "throughput_tokens_s",
        "decode_throughput_tokens_s", "peak_allocated_bytes", "peak_reserved_bytes",
        "peak_incremental_allocated_bytes", "peak_incremental_reserved_bytes",
    ]
    aggregated: list[dict[str, Any]] = []
    for group_key, group_rows in groups.items():
        successful = [row for row in group_rows if row.get("status") == "ok"]
        result = dict(zip(keys, group_key))
        result.update({
            "status": "ok" if successful else group_rows[0].get("status", "error"),
            "successful_repeats": len(successful),
            "oom": any(row.get("status") == "oom" for row in group_rows),
            "error": next((row.get("error", "") for row in group_rows if row.get("error")), ""),
        })
        for metric in metrics:
            values = [float(row[metric]) for row in successful
                      if metric in row and not math.isnan(float(row[metric]))]
            if values:
                result[f"{metric}_median"] = statistics.median(values)
                result[f"{metric}_min"] = min(values)
                result[f"{metric}_max"] = max(values)
        aggregated.append(result)
    return aggregated


def _environment() -> dict[str, Any]:
    import transformers
    import triton

    properties = torch.cuda.get_device_properties(0)
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "triton": triton.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": properties.name,
        "gpu_total_memory": properties.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability()),
    }


def run(args: argparse.Namespace) -> int:
    if args.quick:
        inputs = args.input_lengths or [128, 512]
        batches = args.batch_sizes or [1]
        outputs = args.output_lengths or [8]
        warmup = 1 if args.warmup is None else args.warmup
        repeats = 2 if args.repeats is None else args.repeats
    else:
        inputs = args.input_lengths or DEFAULT_INPUT_LENGTHS
        batches = args.batch_sizes or DEFAULT_BATCH_SIZES
        outputs = args.output_lengths or DEFAULT_OUTPUT_LENGTHS
        warmup = 3 if args.warmup is None else args.warmup
        repeats = 10 if args.repeats is None else args.repeats
    if warmup < 0 or repeats <= 0:
        raise ValueError("warmup must be non-negative and repeats must be positive")

    load_dispatch_table(args.dispatch_table)
    model, tokenizer = load_qwen3(args.model_path)
    cases = _conditions(inputs, batches, outputs, args.matrix)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = Path(args.output_prefix) if args.output_prefix else ROOT / "results" / f"qwen3_{timestamp}"
    prefix.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = Path(f"{prefix}_details.jsonl")

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "dtype": "bfloat16",
        "num_attention_heads": getattr(model.config, "num_attention_heads", None),
        "num_key_value_heads": getattr(model.config, "num_key_value_heads", None),
        "backends": args.backends,
        "backend_metadata": {backend: BACKEND_METADATA[backend] for backend in args.backends},
        "B1_cast_fusion_note": (
            "adaptive replaces eager FP32 softmax plus the materialized BF16->FP32->BF16 casts; "
            "fastsoftmax accumulates in FP32 internally and returns BF16"
        ),
        "block_size": args.block_size,
        "warmup": warmup,
        "repeats": repeats,
        "matrix": args.matrix,
        "cases": [{"batch_size": b, "input_length": i, "output_length": o} for b, i, o in cases],
        "fixed_length_generation": True,
        "eos_ignored": True,
        "last_logits_only": not args.full_logits,
        "kv_cache_rebuilt_each_run": True,
        "timing": "synchronized wall clock and CUDA events reported separately",
        "environment": _environment(),
        "command": sys.argv,
    }
    Path(f"{prefix}_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    rows: list[dict[str, Any]] = []
    failed = False
    with jsonl_path.open("w", encoding="utf-8") as jsonl:
        for case_index, (batch_size, input_length, output_length) in enumerate(cases):
            input_ids, attention_mask = fixed_token_batch(tokenizer, batch_size, input_length)
            unavailable: set[str] = set()
            for round_index in range(warmup + repeats):
                phase = "warmup" if round_index < warmup else "measure"
                trial = round_index - warmup if phase == "measure" else round_index
                rotation = (case_index * (warmup + repeats) + round_index) % len(args.backends)
                backend_order = args.backends[rotation:] + args.backends[:rotation]
                for backend in backend_order:
                    if backend in unavailable:
                        continue
                    base = {
                        "phase": phase,
                        "trial": trial,
                        "backend": backend,
                        "backend_order": ",".join(backend_order),
                        "batch_size": batch_size,
                        "input_length": input_length,
                        "output_length": output_length,
                        "block_size": args.block_size,
                        "cast_fused": BACKEND_METADATA[backend]["cast_fused"],
                    }
                    try:
                        with qwen3_attention_backend(model, backend, block_size=args.block_size):
                            measured = _generate_once(
                                model, input_ids, attention_mask, output_length,
                                last_logits_only=not args.full_logits,
                            )
                        row = {**base, "status": "ok", **measured}
                    except Exception as exc:
                        oom = _is_oom(exc)
                        row = {**base, "status": "oom" if oom else "error", "error": repr(exc)}
                        unavailable.add(backend)
                        failed = failed or not oom
                        gc.collect()
                        torch.cuda.empty_cache()
                    if phase == "measure" or row["status"] != "ok":
                        rows.append(row)
                        jsonl.write(json.dumps(row, ensure_ascii=False) + "\n")
                        jsonl.flush()
            del input_ids, attention_mask
            gc.collect()
            torch.cuda.empty_cache()

    _write_csv(Path(f"{prefix}_details.csv"), rows)
    aggregate_rows = _aggregate(rows)
    _write_csv(Path(f"{prefix}_aggregate.csv"), aggregate_rows)
    print(json.dumps({
        "details_jsonl": str(jsonl_path),
        "details_csv": f"{prefix}_details.csv",
        "aggregate_csv": f"{prefix}_aggregate.csv",
        "metadata_json": f"{prefix}_metadata.json",
        "rows": len(rows),
        "aggregates": len(aggregate_rows),
    }, indent=2))
    return 1 if failed else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dispatch-table")
    parser.add_argument("--backends", type=_parse_backends, default=list(QWEN3_BACKENDS),
                        help="comma-separated: eager,adaptive,fused,sdpa")
    parser.add_argument("--input-lengths", type=_parse_int_list)
    parser.add_argument("--batch-sizes", type=_parse_int_list,
                        help="e.g. 1,2,4,8; axes mode avoids a full Cartesian product")
    parser.add_argument("--output-lengths", type=_parse_int_list,
                        help="e.g. 32,64,128,256; generation ignores EOS")
    parser.add_argument("--matrix", choices=("axes", "cartesian"), default="axes")
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--full-logits", action="store_true",
                        help="materialize all prefill logits (default keeps only the last position)")
    parser.add_argument("--output-prefix",
                        help="path prefix; default is results/qwen3_<UTC timestamp>")
    parser.add_argument("--quick", action="store_true",
                        help="smoke run: lengths 128/512, output 8, warmup 1, repeats 2")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
