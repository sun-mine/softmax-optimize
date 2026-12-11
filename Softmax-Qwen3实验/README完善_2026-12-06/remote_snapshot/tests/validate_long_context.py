#!/usr/bin/env python3
"""Validate fast Qwen3 attention on long prefill and cache/padding paths."""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

from models.qwen3 import (
    DEFAULT_MODEL_PATH,
    fixed_token_batch,
    last_logits_kwargs,
    load_dispatch_table,
    load_qwen3,
    qwen3_attention_backend,
)
from test_model_output import THRESHOLDS  # Reuse the frozen thresholds verbatim.

PREFILL_LENGTHS = [128, 512, 2048, 4096]
CUSTOM_BACKENDS = ["adaptive", "fused"]


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


@contextmanager
def _count_custom_calls(backend: str) -> Iterator[dict[str, int]]:
    counter = {"calls": 0}
    if backend not in CUSTOM_BACKENDS:
        yield counter
        return
    import fastsoftmax

    attribute = "softmax" if backend == "adaptive" else "fused_softmax"
    original = getattr(fastsoftmax, attribute)

    def counted(*args: Any, **kwargs: Any) -> Any:
        counter["calls"] += 1
        return original(*args, **kwargs)

    setattr(fastsoftmax, attribute, counted)
    try:
        yield counter
    finally:
        setattr(fastsoftmax, attribute, original)


def _compare(reference: torch.Tensor, candidate: torch.Tensor,
             threshold: dict[str, float]) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        return {
            "passed": False,
            "shape_match": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
        }
    reference_nonfinite = int((~torch.isfinite(reference)).sum().item())
    candidate_nonfinite = int((~torch.isfinite(candidate)).sum().item())
    if reference_nonfinite or candidate_nonfinite:
        return {
            "passed": False,
            "shape_match": True,
            "reference_nonfinite": reference_nonfinite,
            "candidate_nonfinite": candidate_nonfinite,
            "max_abs": None,
            "mean_abs": None,
        }
    delta = (reference.float() - candidate.float()).abs()
    max_abs = float(delta.max().item())
    mean_abs = float(delta.mean().item())
    passed = (
        math.isfinite(max_abs)
        and math.isfinite(mean_abs)
        and max_abs <= threshold["max_abs"]
        and mean_abs <= threshold["mean_abs"]
    )
    return {
        "passed": passed,
        "shape_match": True,
        "reference_nonfinite": 0,
        "candidate_nonfinite": 0,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
    }


@torch.inference_mode()
def _prefill_last_logits(model: Any, backend: str, input_ids: torch.Tensor,
                         attention_mask: torch.Tensor, block_size: int) -> tuple[torch.Tensor, int]:
    with _count_custom_calls(backend) as counter:
        with qwen3_attention_backend(model, backend, block_size=block_size):
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
                return_dict=True,
                **last_logits_kwargs(model, True),
            )
    logits = outputs.logits[:, -1, :].detach().cpu()
    del outputs
    return logits, counter["calls"]


@torch.inference_mode()
def _cache_trace(model: Any, backend: str, input_ids: torch.Tensor,
                 attention_mask: torch.Tensor, steps: int, block_size: int,
                 forced_tokens: list[torch.Tensor] | None = None
                 ) -> tuple[list[torch.Tensor], list[torch.Tensor], int]:
    logits_trace: list[torch.Tensor] = []
    token_trace: list[torch.Tensor] = []
    current_ids = input_ids
    growing_mask = attention_mask
    past_key_values = None
    kwargs = last_logits_kwargs(model, True)
    with _count_custom_calls(backend) as counter:
        with qwen3_attention_backend(model, backend, block_size=block_size):
            for step in range(steps):
                outputs = model(
                    input_ids=current_ids,
                    attention_mask=growing_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                    **kwargs,
                )
                logits = outputs.logits[:, -1, :]
                predicted = logits.argmax(dim=-1, keepdim=True)
                logits_trace.append(logits.detach().cpu())
                token_trace.append(predicted.detach().cpu())
                past_key_values = outputs.past_key_values
                current_ids = (
                    forced_tokens[step].to(input_ids.device)
                    if forced_tokens is not None else predicted
                )
                growing_mask = torch.cat(
                    (growing_mask, torch.ones((growing_mask.shape[0], 1),
                                              dtype=growing_mask.dtype,
                                              device=growing_mask.device)),
                    dim=1,
                )
                del outputs
    del past_key_values
    return logits_trace, token_trace, counter["calls"]


def _trace_result(reference_logits: list[torch.Tensor], reference_tokens: list[torch.Tensor],
                  candidate_logits: list[torch.Tensor], candidate_tokens: list[torch.Tensor],
                  backend: str, custom_calls: int, decode_steps: int) -> dict[str, Any]:
    threshold = THRESHOLDS[backend]
    comparisons = [
        _compare(reference, candidate, threshold)
        for reference, candidate in zip(reference_logits, candidate_logits)
    ]
    token_matches = [
        bool(torch.equal(reference, candidate))
        for reference, candidate in zip(reference_tokens, candidate_tokens)
    ]
    complete = (
        len(reference_logits) == len(candidate_logits)
        and len(reference_tokens) == len(candidate_tokens)
    )
    return {
        "status": "ok",
        "passed": complete and custom_calls > 0 and all(item["passed"] for item in comparisons)
                  and all(token_matches),
        "complete_trace": complete,
        "trace_includes_prefill": True,
        "decode_steps_after_prefill": decode_steps,
        "custom_calls": custom_calls,
        "threshold": threshold,
        "logits_by_step": comparisons,
        "greedy_token_matches_by_step": token_matches,
    }


def _left_padded_batch(tokenizer: Any, *, short_length: int = 64,
                       long_length: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    short_ids, _ = fixed_token_batch(tokenizer, 1, short_length)
    long_ids, _ = fixed_token_batch(tokenizer, 1, long_length)
    padding = torch.full(
        (1, long_length - short_length),
        int(tokenizer.pad_token_id),
        dtype=torch.long,
        device=short_ids.device,
    )
    input_ids = torch.cat((torch.cat((padding, short_ids), dim=1), long_ids), dim=0)
    short_mask = torch.cat((torch.zeros_like(padding), torch.ones_like(short_ids)), dim=1)
    attention_mask = torch.cat((short_mask, torch.ones_like(long_ids)), dim=0)
    return input_ids, attention_mask


def run(args: argparse.Namespace) -> int:
    load_dispatch_table(args.dispatch_table)
    model, tokenizer = load_qwen3(args.model_path)
    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": args.model_path,
        "dtype": "bfloat16",
        "last_logits_to_keep": 1,
        "B1_definition": (
            "adaptive/fused replace eager FP32 softmax and its materialized casts while preserving "
            "Qwen3 eager attention structure"
        ),
        "thresholds_frozen_from_test_model_output": {
            backend: THRESHOLDS[backend] for backend in CUSTOM_BACKENDS
        },
        "prefill_lengths": PREFILL_LENGTHS,
        "prefill": [],
        "cache_128_forced_16": {},
        "B2_left_padding_cache_8": {},
    }
    all_passed = True

    for sequence_length in PREFILL_LENGTHS:
        case: dict[str, Any] = {"input_length": sequence_length, "backends": {}}
        input_ids, attention_mask = fixed_token_batch(tokenizer, 1, sequence_length)
        try:
            eager_logits, _ = _prefill_last_logits(
                model, "eager", input_ids, attention_mask, args.block_size
            )
            eager_nonfinite = int((~torch.isfinite(eager_logits)).sum().item())
            case["eager"] = {"status": "ok", "nonfinite": eager_nonfinite}
            if eager_nonfinite:
                all_passed = False
            for backend in CUSTOM_BACKENDS:
                try:
                    candidate_logits, custom_calls = _prefill_last_logits(
                        model, backend, input_ids, attention_mask, args.block_size
                    )
                    comparison = _compare(eager_logits, candidate_logits, THRESHOLDS[backend])
                    case["backends"][backend] = {
                        "status": "ok",
                        "passed": comparison["passed"] and custom_calls > 0,
                        "custom_calls": custom_calls,
                        "threshold": THRESHOLDS[backend],
                        "logits": comparison,
                    }
                except Exception as exc:
                    case["backends"][backend] = {
                        "status": "oom" if _is_oom(exc) else "error",
                        "passed": False,
                        "error": repr(exc),
                    }
                    gc.collect()
                    torch.cuda.empty_cache()
                all_passed = all_passed and bool(case["backends"][backend].get("passed", False))
        except Exception as exc:
            case["eager"] = {
                "status": "oom" if _is_oom(exc) else "error",
                "passed": False,
                "error": repr(exc),
            }
            all_passed = False
            gc.collect()
            torch.cuda.empty_cache()
        report["prefill"].append(case)
        del input_ids, attention_mask
        gc.collect()
        torch.cuda.empty_cache()

    input_ids, attention_mask = fixed_token_batch(tokenizer, 1, 128)
    try:
        reference_logits, reference_tokens, _ = _cache_trace(
            model, "eager", input_ids, attention_mask, 17, args.block_size
        )
        for backend in CUSTOM_BACKENDS:
            try:
                candidate_logits, candidate_tokens, custom_calls = _cache_trace(
                    model, backend, input_ids, attention_mask, 17, args.block_size,
                    forced_tokens=reference_tokens,
                )
                result = _trace_result(
                    reference_logits, reference_tokens, candidate_logits, candidate_tokens,
                    backend, custom_calls, 16,
                )
            except Exception as exc:
                result = {"status": "oom" if _is_oom(exc) else "error",
                          "passed": False, "error": repr(exc)}
                gc.collect()
                torch.cuda.empty_cache()
            report["cache_128_forced_16"][backend] = result
            all_passed = all_passed and bool(result.get("passed", False))
    except Exception as exc:
        report["cache_128_forced_16"]["eager"] = {
            "status": "oom" if _is_oom(exc) else "error", "passed": False, "error": repr(exc)
        }
        all_passed = False
    del input_ids, attention_mask
    gc.collect()
    torch.cuda.empty_cache()

    input_ids, attention_mask = _left_padded_batch(tokenizer)
    try:
        reference_logits, reference_tokens, _ = _cache_trace(
            model, "eager", input_ids, attention_mask, 9, args.block_size
        )
        for backend in CUSTOM_BACKENDS:
            try:
                candidate_logits, candidate_tokens, custom_calls = _cache_trace(
                    model, backend, input_ids, attention_mask, 9, args.block_size,
                    forced_tokens=reference_tokens,
                )
                result = _trace_result(
                    reference_logits, reference_tokens, candidate_logits, candidate_tokens,
                    backend, custom_calls, 8,
                )
            except Exception as exc:
                result = {"status": "oom" if _is_oom(exc) else "error",
                          "passed": False, "error": repr(exc)}
                gc.collect()
                torch.cuda.empty_cache()
            report["B2_left_padding_cache_8"][backend] = result
            all_passed = all_passed and bool(result.get("passed", False))
    except Exception as exc:
        report["B2_left_padding_cache_8"]["eager"] = {
            "status": "oom" if _is_oom(exc) else "error", "passed": False, "error": repr(exc)
        }
        all_passed = False

    report["passed"] = all_passed
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"passed": all_passed, "output": str(output_path)}, indent=2))
    return 0 if all_passed else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dispatch-table")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--output", default="results/model_long_context.json")
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
