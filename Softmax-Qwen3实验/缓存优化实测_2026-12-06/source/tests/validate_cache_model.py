#!/usr/bin/env python3
"""Validate Qwen3-8B cache softmax variants against eager attention.

The fixed, locally constructed token stream is only a regression input.  Its
teacher-forcing NLL/PPL and token accuracy are not a general model-quality or
question-answering benchmark.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from collections import Counter
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F

from models.qwen3 import (
    DEFAULT_MODEL_PATH,
    fixed_token_batch,
    load_dispatch_table,
    load_qwen3,
    qwen3_attention_backend,
    supports_logits_to_keep,
)


CACHE_BACKENDS = (
    "adaptive_smem",
    "adaptive_smem_exp",
    "fused_smem",
    "fused_smem_exp",
)
PREFILL_LENGTHS = (128, 512, 2048, 4096)
LONG_LENGTHS = (2048, 4096)
DECODE_START_LENGTHS = (2047, 4095)
DECODE_FORWARD_CALLS = 4
TEACHER_LOGITS = 64
TEACHER_TOKENS = TEACHER_LOGITS - 1
DIRECT_PROBE_LENGTHS = (128, 2048, 2049, 4096, 4097)
DEFAULT_ROUTE_PROBE = "results/cache_optimization_20261206/route_probe.json"

# Frozen before any experiment.  This experiment is specifically testing that
# the cache changes reuse values without changing the BF16 model result.
FROZEN_THRESHOLDS = {
    "logits_max_abs": 0.0,
    "logits_mean_abs": 0.0,
    "teacher_nll_abs": 0.0,
    "teacher_ppl_abs": 0.0,
    "greedy_token_mismatches": 0,
}


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def _exception_result(exc: BaseException) -> dict[str, Any]:
    return {
        "status": "oom" if _is_oom(exc) else "error",
        "passed": False,
        "exception_type": type(exc).__name__,
        "error": str(exc),
        "finite": False,
        "route_counts": [],
    }


def _clear_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _write_report(report: dict[str, Any], output_path: Path) -> None:
    report["updated_at_utc"] = _utc_now()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _expected_variant(backend: str) -> str:
    return "compatible_smem_exp" if backend.endswith("_smem_exp") else "compatible_smem"


@contextmanager
def _capture_routes(backend: str) -> Iterator[list[tuple[str, str, int]]]:
    """Record the requested Python API variant and score width for every call."""
    records: list[tuple[str, str, int]] = []
    if backend not in CACHE_BACKENDS:
        yield records
        return

    import fastsoftmax

    attribute = "fused_softmax" if backend.startswith("fused") else "softmax"
    original = getattr(fastsoftmax, attribute)
    extension_original = getattr(fastsoftmax._C, attribute)

    def recorded(*args: Any, **kwargs: Any) -> Any:
        scores = args[0] if args else kwargs.get("scores", kwargs.get("input"))
        default_variant = "compatible" if attribute == "fused_softmax" else "adaptive"
        variant = str(kwargs.get("variant", default_variant))
        key_length = int(scores.shape[-1]) if isinstance(scores, torch.Tensor) else -1
        records.append((attribute, variant, key_length))
        return original(*args, **kwargs)

    def extension_recorded(*args: Any, **kwargs: Any) -> Any:
        scores = args[0] if args else kwargs.get("scores", kwargs.get("input"))
        if attribute == "fused_softmax":
            mode = int(args[4] if len(args) > 4 else kwargs.get("cache_mode", 0))
            actual_variant = {0: "compatible", 1: "compatible_smem", 2: "compatible_smem_exp"}.get(mode, f"invalid:{mode}")
        else:
            mode = int(args[1] if len(args) > 1 else kwargs.get("variant", -1))
            actual_variant = {5: "compatible", 6: "compatible_smem", 7: "compatible_smem_exp"}.get(mode, f"other:{mode}")
        records.append(("extension." + attribute, actual_variant, int(scores.shape[-1])))
        return extension_original(*args, **kwargs)

    setattr(fastsoftmax, attribute, recorded)
    setattr(fastsoftmax._C, attribute, extension_recorded)
    try:
        yield records
    finally:
        setattr(fastsoftmax, attribute, original)
        setattr(fastsoftmax._C, attribute, extension_original)


def _summarize_routes(
    backend: str,
    records: list[tuple[str, str, int]],
    required_key_lengths: tuple[int, ...] | list[int] = (),
) -> dict[str, Any]:
    expected = _expected_variant(backend)
    counts = Counter(records)
    rows = [
        {
            "operator": operator,
            "variant": variant,
            "key_length": key_length,
            "calls": calls,
        }
        for (operator, variant, key_length), calls in sorted(counts.items())
    ]
    unexpected = sum(calls for (operator, variant, key_length), calls in counts.items()
                     if variant != expected)
    calls_by_length = Counter()
    request_count = sum(n for (op, _, _), n in counts.items() if not op.startswith("extension."))
    extension_count = sum(n for (op, _, _), n in counts.items() if op.startswith("extension."))
    for (operator, variant, key_length), calls in counts.items():
        if variant == expected and operator.startswith("extension."):
            calls_by_length[key_length] += calls
    missing = [length for length in required_key_lengths if calls_by_length[length] == 0]
    return {
        "expected_variant": expected,
        "total_calls": len(records),
        "python_requests": request_count,
        "extension_calls": extension_count,
        "no_python_reference_fallback": request_count == extension_count and extension_count > 0,
        "expected_variant_calls": sum(calls_by_length.values()),
        "unexpected_variant_calls": unexpected,
        "required_key_lengths": list(required_key_lengths),
        "missing_required_key_lengths": missing,
        "counts": rows,
        "passed": bool(records) and unexpected == 0 and not missing
                  and request_count == extension_count and extension_count > 0,
    }


def _collect_profile_names(profiler: Any) -> list[str]:
    names: set[str] = set()
    sources: list[Any] = []
    try:
        sources.extend(profiler.events())
    except Exception:
        pass
    try:
        sources.extend(profiler.key_averages())
    except Exception:
        pass
    for event in sources:
        for attribute in ("name", "key"):
            value = getattr(event, attribute, None)
            if value:
                names.add(str(value))
        for kernel in getattr(event, "kernels", ()):
            value = getattr(kernel, "name", None)
            if value:
                names.add(str(value))
    return sorted(name for name in names if "compatible" in name.lower())


def _compare_logits(reference: torch.Tensor, candidate: torch.Tensor) -> dict[str, Any]:
    if reference.shape != candidate.shape:
        return {
            "passed": False,
            "shape_match": False,
            "reference_shape": list(reference.shape),
            "candidate_shape": list(candidate.shape),
            "finite": False,
            "exact_equal": False,
            "max_abs": None,
            "mean_abs": None,
            "greedy_token_match": False,
        }
    reference_nonfinite = int((~torch.isfinite(reference)).sum().item())
    candidate_nonfinite = int((~torch.isfinite(candidate)).sum().item())
    finite = reference_nonfinite == 0 and candidate_nonfinite == 0
    if finite:
        delta = (reference.float() - candidate.float()).abs()
        max_abs = float(delta.max().item())
        mean_abs = float(delta.mean().item())
        exact_equal = bool(torch.equal(reference, candidate))
        reference_top1 = reference.argmax(dim=-1)
        candidate_top1 = candidate.argmax(dim=-1)
        top1_matches = reference_top1.eq(candidate_top1)
        greedy_match = bool(top1_matches.all().item())
        greedy_mismatches = int((~top1_matches).sum().item())
    else:
        max_abs = None
        mean_abs = None
        exact_equal = False
        greedy_match = False
        greedy_mismatches = int(reference.shape[:-1].numel())
    passed = (
        finite
        and exact_equal
        and max_abs == FROZEN_THRESHOLDS["logits_max_abs"]
        and mean_abs == FROZEN_THRESHOLDS["logits_mean_abs"]
        and greedy_mismatches == FROZEN_THRESHOLDS["greedy_token_mismatches"]
    )
    return {
        "passed": passed,
        "shape_match": True,
        "reference_shape": list(reference.shape),
        "candidate_shape": list(candidate.shape),
        "finite": finite,
        "reference_nonfinite": reference_nonfinite,
        "candidate_nonfinite": candidate_nonfinite,
        "exact_equal": exact_equal,
        "max_abs": max_abs,
        "mean_abs": mean_abs,
        "greedy_token_match": greedy_match,
        "greedy_token_mismatches": greedy_mismatches,
    }


def _teacher_stats(logits: torch.Tensor, input_ids: torch.Tensor) -> dict[str, Any]:
    if logits.ndim != 3 or logits.shape[1] != TEACHER_LOGITS:
        raise ValueError(
            f"teacher forcing requires [B, {TEACHER_LOGITS}, V] logits, got {tuple(logits.shape)}"
        )
    # Logit at absolute position N-64 predicts the token at N-63.  The last
    # logit predicts a token outside this fixed input, so exactly 63 pairs are used.
    shifted_logits = logits[:, :-1, :].float()
    labels = input_ids.detach().cpu()[:, -TEACHER_TOKENS:]
    losses = F.cross_entropy(
        shifted_logits.reshape(-1, shifted_logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    )
    nll = float(losses.mean().item())
    ppl = math.exp(nll) if math.isfinite(nll) and nll < 700.0 else None
    top1 = shifted_logits.argmax(dim=-1)
    correct = top1.eq(labels)
    finite = bool(torch.isfinite(losses).all().item()) and ppl is not None and math.isfinite(ppl)
    return {
        "finite": finite,
        "token_count": int(labels.numel()),
        "nll": nll if math.isfinite(nll) else None,
        "ppl": float(ppl) if ppl is not None else None,
        "top1_correct": int(correct.sum().item()),
        "top1_accuracy": float(correct.float().mean().item()),
        "top1_tokens": top1.reshape(-1).tolist(),
    }


def _compare_teacher(reference: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    reference_top1 = torch.tensor(reference["top1_tokens"], dtype=torch.long)
    candidate_top1 = torch.tensor(candidate["top1_tokens"], dtype=torch.long)
    top1_match = reference_top1.eq(candidate_top1)
    nll_abs = (
        abs(float(candidate["nll"]) - float(reference["nll"]))
        if candidate["nll"] is not None and reference["nll"] is not None else None
    )
    ppl_abs = (
        abs(float(candidate["ppl"]) - float(reference["ppl"]))
        if candidate["ppl"] is not None and reference["ppl"] is not None else None
    )
    top1_mismatches = int((~top1_match).sum().item())
    passed = (
        bool(reference["finite"])
        and bool(candidate["finite"])
        and reference["token_count"] == candidate["token_count"] == TEACHER_TOKENS
        and nll_abs == FROZEN_THRESHOLDS["teacher_nll_abs"]
        and ppl_abs == FROZEN_THRESHOLDS["teacher_ppl_abs"]
        and top1_mismatches == 0
    )
    return {
        "passed": passed,
        "token_count": candidate["token_count"],
        "nll": candidate["nll"],
        "ppl": candidate["ppl"],
        "nll_abs_vs_eager": nll_abs,
        "ppl_abs_vs_eager": ppl_abs,
        "top1_correct": candidate["top1_correct"],
        "top1_accuracy": candidate["top1_accuracy"],
        "top1_matches_eager": int(top1_match.sum().item()),
        "top1_mismatches_eager": top1_mismatches,
    }


@torch.inference_mode()
def _forward_logits(
    model: Any,
    backend: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    logits_to_keep: int,
    block_size: int,
    profile_physical_kernel: bool,
) -> tuple[torch.Tensor, dict[str, Any], dict[str, Any] | None]:
    profiler = None
    with _capture_routes(backend) as records:
        with qwen3_attention_backend(model, backend, block_size=block_size):
            if profile_physical_kernel:
                torch.cuda.synchronize()
                with torch.profiler.profile(
                    activities=[
                        torch.profiler.ProfilerActivity.CPU,
                        torch.profiler.ProfilerActivity.CUDA,
                    ],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                ) as profiler:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        return_dict=True,
                        logits_to_keep=logits_to_keep,
                    )
                    torch.cuda.synchronize()
            else:
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    return_dict=True,
                    logits_to_keep=logits_to_keep,
                )
    logits = outputs.logits.detach().cpu()
    del outputs
    route = _summarize_routes(backend, records, [int(input_ids.shape[1])]) \
        if backend in CACHE_BACKENDS else {"counts": [], "total_calls": 0, "passed": True}
    profile_result = None
    if profiler is not None:
        names = _collect_profile_names(profiler)
        profile_result = {
            "scope": "full_qwen3_prefill",
            "input_length": int(input_ids.shape[1]),
            "kernel_names_containing_compatible": names,
            "expected_kernel_substring": "compatible_smem_kernel",
            "physical_kernel_found": any("compatible_smem_kernel" in name for name in names),
        }
        profile_result["passed"] = profile_result["physical_kernel_found"]
    return logits, route, profile_result


@torch.inference_mode()
def _cache_trace(
    model: Any,
    backend: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    *,
    steps: int,
    block_size: int,
    forced_tokens: list[torch.Tensor] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, Any], list[int]]:
    logits_trace: list[torch.Tensor] = []
    token_trace: list[torch.Tensor] = []
    key_lengths: list[int] = []
    current_ids = input_ids
    growing_mask = attention_mask
    past_key_values = None
    with _capture_routes(backend) as records:
        with qwen3_attention_backend(model, backend, block_size=block_size):
            for step in range(steps):
                key_lengths.append(int(growing_mask.shape[1]))
                outputs = model(
                    input_ids=current_ids,
                    attention_mask=growing_mask,
                    past_key_values=past_key_values,
                    use_cache=True,
                    return_dict=True,
                    logits_to_keep=1,
                )
                step_logits = outputs.logits[:, -1, :]
                predicted = step_logits.argmax(dim=-1, keepdim=True)
                logits_trace.append(step_logits.detach().cpu())
                token_trace.append(predicted.detach().cpu())
                past_key_values = outputs.past_key_values
                current_ids = (
                    forced_tokens[step].to(input_ids.device)
                    if forced_tokens is not None else predicted
                )
                growing_mask = torch.cat(
                    (
                        growing_mask,
                        torch.ones(
                            (growing_mask.shape[0], 1),
                            dtype=growing_mask.dtype,
                            device=growing_mask.device,
                        ),
                    ),
                    dim=1,
                )
                del outputs
    del past_key_values
    route = _summarize_routes(backend, records, key_lengths) \
        if backend in CACHE_BACKENDS else {"counts": [], "total_calls": 0, "passed": True}
    return logits_trace, token_trace, route, key_lengths


def _compare_trace(
    reference_logits: list[torch.Tensor],
    reference_tokens: list[torch.Tensor],
    candidate_logits: list[torch.Tensor],
    candidate_tokens: list[torch.Tensor],
    key_lengths: list[int],
) -> dict[str, Any]:
    complete = (
        len(reference_logits) == len(candidate_logits)
        and len(reference_tokens) == len(candidate_tokens)
        and len(candidate_logits) == len(key_lengths)
    )
    steps = []
    for index, (reference, candidate) in enumerate(zip(reference_logits, candidate_logits)):
        comparison = _compare_logits(reference, candidate)
        comparison.update({
            "step": index,
            "key_length": key_lengths[index],
            "greedy_token_match_from_trace": bool(
                torch.equal(reference_tokens[index], candidate_tokens[index])
            ),
        })
        comparison["passed"] = (
            comparison["passed"] and comparison["greedy_token_match_from_trace"]
        )
        steps.append(comparison)
    return {
        "complete_trace": complete,
        "steps": steps,
        "finite": complete and all(step["finite"] for step in steps),
        "passed": complete and all(step["passed"] for step in steps),
    }


def _expected_direct_kernel(length: int) -> str:
    if length in LONG_LENGTHS:
        return "compatible_smem_kernel"
    if length <= 1024:
        return "compatible_warp_kernel"
    return "compatible_block_kernel"


@torch.inference_mode()
def _direct_route_probe(backend: str, length: int, block_size: int) -> dict[str, Any]:
    """Profile the actual CUDA kernel and independently check the BF16 contract."""
    import fastsoftmax

    values = ((torch.arange(length, device="cuda", dtype=torch.float32) % 97) - 48.0) / 13.0
    if backend.startswith("fused"):
        scores = values.to(torch.bfloat16).reshape(1, 1, 1, length).contiguous()
        mask = torch.zeros_like(scores)
        transformed = scores * 1.0
        transformed = transformed + mask
        reference = torch.softmax(transformed, dim=-1, dtype=torch.float32).to(torch.bfloat16)
    else:
        scores = values.to(torch.bfloat16).reshape(1, length).contiguous()
        mask = None
        # The experiment's reference contract is FP32 softmax followed by BF16.
        reference = torch.softmax(scores, dim=-1, dtype=torch.float32).to(torch.bfloat16)

    variant = _expected_variant(backend)
    torch.cuda.synchronize()
    with _capture_routes(backend) as records:
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ],
            record_shapes=False,
            profile_memory=False,
            with_stack=False,
        ) as profiler:
            if backend.startswith("fused"):
                actual = fastsoftmax.fused_softmax(scores, mask, 1.0, variant=variant)
            else:
                actual = fastsoftmax.softmax(scores, variant=variant, block_size=block_size)
            torch.cuda.synchronize()

    kernel_names = _collect_profile_names(profiler)
    expected_kernel = _expected_direct_kernel(length)
    route = _summarize_routes(backend, records, [length])
    comparison = _compare_logits(reference, actual)
    physical_hit = any(expected_kernel in name for name in kernel_names)
    smem_seen = any("compatible_smem_kernel" in name for name in kernel_names)
    cache_length = length in LONG_LENGTHS
    fallback_correct = smem_seen == cache_length
    result = {
        "status": "ok",
        "backend": backend,
        "key_length": length,
        "reference_contract": "torch.softmax(BF16 input, dtype=FP32).to(BF16)",
        "expected_physical_kernel_substring": expected_kernel,
        "kernel_names_containing_compatible": kernel_names,
        "physical_kernel_found": physical_hit,
        "cache_kernel_seen": smem_seen,
        "expected_cache_length": cache_length,
        "cache_only_at_2048_4096": fallback_correct,
        "route": route,
        "output": comparison,
    }
    result["finite"] = comparison["finite"]
    result["passed"] = physical_hit and fallback_correct and route["passed"] and comparison["passed"]
    del scores, mask, reference, actual, values
    return result


def _left_padded_batch(
    tokenizer: Any,
    *,
    short_length: int = 1024,
    long_length: int = 2048,
) -> tuple[torch.Tensor, torch.Tensor]:
    short_ids, _ = fixed_token_batch(tokenizer, 1, short_length)
    long_ids, _ = fixed_token_batch(tokenizer, 1, long_length)
    left_padding = torch.full(
        (1, long_length - short_length),
        int(tokenizer.pad_token_id),
        dtype=torch.long,
        device=short_ids.device,
    )
    short_row = torch.cat((left_padding, short_ids), dim=1)
    short_mask = torch.cat((torch.zeros_like(left_padding), torch.ones_like(short_ids)), dim=1)
    input_ids = torch.cat((short_row, long_ids), dim=0)
    attention_mask = torch.cat((short_mask, torch.ones_like(long_ids)), dim=0)
    return input_ids, attention_mask


def _environment() -> dict[str, Any]:
    import transformers

    properties = torch.cuda.get_device_properties(0)
    return {
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "cuda_runtime": torch.version.cuda,
        "gpu": properties.name,
        "gpu_total_memory": properties.total_memory,
        "compute_capability": list(torch.cuda.get_device_capability()),
    }


def _parse_backends(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    invalid = [item for item in values if item not in CACHE_BACKENDS]
    if not values or invalid:
        raise argparse.ArgumentTypeError(
            f"choose a comma-separated subset of {CACHE_BACKENDS}; invalid={invalid}"
        )
    return list(dict.fromkeys(values))


def _validate_external_route_probe(path: str | Path, backends: list[str]) -> dict[str, Any]:
    probe_path = Path(path)
    payload = json.loads(probe_path.read_text(encoding="utf-8"))
    from benchmarks.benchmark_cache import evidence_identity
    current_identity = evidence_identity()
    identity_matches = payload.get("identity") == current_identity
    cases = payload.get("cases", [])
    requirements = []
    for backend in backends:
        fused = backend.startswith("fused")
        variant = _expected_variant(backend)
        for length in (2048, 4096, 2049, 4097):
            expected_kernel = (
                "compatible_smem_kernel" if length in LONG_LENGTHS
                else "compatible_block_kernel"
            )
            matches = [
                case for case in cases
                if case.get("N") == length
                and case.get("fused") is fused
                and case.get("variant") == variant
            ]
            evidence_ok = any(
                case.get("route_passed") is True
                and case.get("exact") is True
                and case.get("expected_kernel") == expected_kernel
                and any(expected_kernel in str(name) for name in case.get("kernel_names", []))
                for case in matches
            )
            requirements.append({
                "backend": backend,
                "fused": fused,
                "variant": variant,
                "N": length,
                "expected_kernel": expected_kernel,
                "matching_cases": len(matches),
                "passed": evidence_ok,
            })
    return {
        "path": str(probe_path),
        "source_report_passed": payload.get("passed") is True,
        "identity_matches": identity_matches,
        "current_identity": current_identity,
        "source_created_at_utc": payload.get("created_at_utc"),
        "source_case_count": len(cases),
        "requirements": requirements,
        "passed": payload.get("passed") is True and identity_matches and all(item["passed"] for item in requirements),
    }


def run(args: argparse.Namespace) -> int:
    output_path = Path(args.output)
    report: dict[str, Any] = {
        "created_at_utc": _utc_now(),
        "model_path": args.model_path,
        "backends": args.backends,
        "dtype": "bfloat16",
        "model_load_count_target": 1,
        "model_load_count": 0,
        "completed": False,
        "fixed_thresholds": FROZEN_THRESHOLDS,
        "reference_contract": "eager Qwen3 FP32 softmax followed by BF16",
        "data_scope": (
            "locally constructed repeated Chinese health text; regression smoke only; "
            "not external data, general QA accuracy, or standard perplexity"
        ),
        "teacher_forcing_shift": (
            "last 64 logits; logits[0:63] predict input_ids[-63:] for 63 tokens"
        ),
        "route_probe_external": True,
        "route_probe_scope": (
            "physical CUDA kernel evidence is read from the independently profiled route-probe "
            "report bound to current binary/source/environment; model forwards record both requested and actual extension variant/key length"
        ),
        "route_probe_path": args.route_probe,
        "prefill": [],
        "forced_decode": [],
        "left_padding": [],
        "failures": [],
        "passed": False,
        "output": str(output_path),
    }
    _write_report(report, output_path)

    try:
        if not torch.cuda.is_available():
            raise RuntimeError("validate_cache_model.py requires CUDA")
        load_dispatch_table(args.dispatch_table)
        model, tokenizer = load_qwen3(args.model_path)
        report["model_load_count"] = 1
        report["environment"] = _environment()
        if not supports_logits_to_keep(model):
            raise RuntimeError("installed Qwen3 forward does not support logits_to_keep")
        _write_report(report, output_path)

        try:
            external_probe = _validate_external_route_probe(args.route_probe, args.backends)
        except Exception as exc:
            external_probe = _exception_result(exc)
            external_probe["path"] = args.route_probe
        report["external_route_probe"] = external_probe
        if not external_probe.get("passed", False):
            report["failures"].append("external_route_probe")
        _write_report(report, output_path)

        for length in PREFILL_LENGTHS:
            case: dict[str, Any] = {
                "case": "prefill",
                "input_length": length,
                "logits_to_keep": TEACHER_LOGITS if length in LONG_LENGTHS else 1,
                "backends": {},
                "passed": False,
            }
            input_ids, attention_mask = fixed_token_batch(tokenizer, 1, length)
            keep = case["logits_to_keep"]
            eager_logits: torch.Tensor | None = None
            eager_teacher: dict[str, Any] | None = None
            _clear_cuda()
            try:
                eager_logits, _, _ = _forward_logits(
                    model,
                    "eager",
                    input_ids,
                    attention_mask,
                    logits_to_keep=keep,
                    block_size=args.block_size,
                    profile_physical_kernel=False,
                )
                eager_finite = int((~torch.isfinite(eager_logits)).sum().item()) == 0
                case["eager"] = {
                    "status": "ok",
                    "finite": eager_finite,
                    "nonfinite": int((~torch.isfinite(eager_logits)).sum().item()),
                    "logits_shape": list(eager_logits.shape),
                }
                if length in LONG_LENGTHS:
                    eager_teacher = _teacher_stats(eager_logits, input_ids)
                    case["eager"]["teacher_forcing"] = {
                        key: value for key, value in eager_teacher.items() if key != "top1_tokens"
                    }
            except Exception as exc:
                case["eager"] = _exception_result(exc)

            if eager_logits is not None and case["eager"].get("finite", False):
                for backend in args.backends:
                    _clear_cuda()
                    try:
                        candidate_logits, route, physical_profile = _forward_logits(
                            model,
                            backend,
                            input_ids,
                            attention_mask,
                            logits_to_keep=keep,
                            block_size=args.block_size,
                            profile_physical_kernel=False,
                        )
                        comparison = _compare_logits(eager_logits, candidate_logits)
                        result: dict[str, Any] = {
                            "status": "ok",
                            "finite": comparison["finite"],
                            "output": comparison,
                            "route": route,
                            "physical_profile": physical_profile,
                        }
                        teacher_passed = True
                        if length in LONG_LENGTHS:
                            assert eager_teacher is not None
                            candidate_teacher = _teacher_stats(candidate_logits, input_ids)
                            result["teacher_forcing"] = _compare_teacher(
                                eager_teacher, candidate_teacher
                            )
                            teacher_passed = result["teacher_forcing"]["passed"]
                        profile_passed = (
                            physical_profile is None or physical_profile.get("passed", False)
                        )
                        result["passed"] = (
                            comparison["passed"]
                            and route["passed"]
                            and teacher_passed
                            and profile_passed
                        )
                        del candidate_logits
                    except Exception as exc:
                        result = _exception_result(exc)
                    case["backends"][backend] = result
                    _write_report(report, output_path)
                    _clear_cuda()
            else:
                for backend in args.backends:
                    case["backends"][backend] = {
                        "status": "skipped_eager_failure",
                        "passed": False,
                        "finite": False,
                        "route_counts": [],
                    }
            case["passed"] = (
                bool(case["eager"].get("finite", False))
                and all(case["backends"][backend].get("passed", False)
                        for backend in args.backends)
            )
            report["prefill"].append(case)
            if not case["passed"]:
                report["failures"].append(f"prefill:N={length}")
            _write_report(report, output_path)
            del input_ids, attention_mask, eager_logits, eager_teacher
            _clear_cuda()

        for start_length in DECODE_START_LENGTHS:
            case = {
                "case": "forced_decode_boundary",
                "start_length": start_length,
                "forward_calls": DECODE_FORWARD_CALLS,
                "expected_key_lengths": [
                    start_length + offset for offset in range(DECODE_FORWARD_CALLS)
                ],
                "backends": {},
                "passed": False,
            }
            input_ids, attention_mask = fixed_token_batch(tokenizer, 1, start_length)
            eager_logits_trace: list[torch.Tensor] | None = None
            eager_tokens: list[torch.Tensor] | None = None
            _clear_cuda()
            try:
                eager_logits_trace, eager_tokens, _, key_lengths = _cache_trace(
                    model,
                    "eager",
                    input_ids,
                    attention_mask,
                    steps=DECODE_FORWARD_CALLS,
                    block_size=args.block_size,
                )
                eager_finite = all(torch.isfinite(item).all().item() for item in eager_logits_trace)
                case["eager"] = {
                    "status": "ok",
                    "finite": bool(eager_finite),
                    "key_lengths": key_lengths,
                }
            except Exception as exc:
                case["eager"] = _exception_result(exc)

            if eager_logits_trace is not None and eager_tokens is not None \
                    and case["eager"].get("finite", False):
                for backend in args.backends:
                    _clear_cuda()
                    try:
                        candidate_logits, candidate_tokens, route, key_lengths = _cache_trace(
                            model,
                            backend,
                            input_ids,
                            attention_mask,
                            steps=DECODE_FORWARD_CALLS,
                            block_size=args.block_size,
                            forced_tokens=eager_tokens,
                        )
                        comparison = _compare_trace(
                            eager_logits_trace,
                            eager_tokens,
                            candidate_logits,
                            candidate_tokens,
                            key_lengths,
                        )
                        target_length = start_length + 1
                        post_target_length = start_length + 2
                        route_lengths = {
                            row["key_length"]: row["calls"]
                            for row in route["counts"]
                            if row["variant"] == route["expected_variant"] and row["operator"].startswith("extension.")
                        }
                        boundary_route_ok = (
                            route_lengths.get(target_length, 0) > 0
                            and route_lengths.get(post_target_length, 0) > 0
                        )
                        result = {
                            "status": "ok",
                            "finite": comparison["finite"],
                            "comparison": comparison,
                            "route": route,
                            "target_cache_length": target_length,
                            "post_target_fallback_length": post_target_length,
                            "target_and_post_target_requested": boundary_route_ok,
                            "passed": comparison["passed"] and route["passed"] and boundary_route_ok,
                        }
                        del candidate_logits, candidate_tokens
                    except Exception as exc:
                        result = _exception_result(exc)
                    case["backends"][backend] = result
                    _write_report(report, output_path)
                    _clear_cuda()
            else:
                for backend in args.backends:
                    case["backends"][backend] = {
                        "status": "skipped_eager_failure",
                        "passed": False,
                        "finite": False,
                        "route_counts": [],
                    }
            case["passed"] = (
                bool(case["eager"].get("finite", False))
                and all(case["backends"][backend].get("passed", False)
                        for backend in args.backends)
            )
            report["forced_decode"].append(case)
            if not case["passed"]:
                report["failures"].append(f"forced_decode:start={start_length}")
            _write_report(report, output_path)
            del input_ids, attention_mask, eager_logits_trace, eager_tokens
            _clear_cuda()

        padding_case: dict[str, Any] = {
            "case": "left_padding_two_rows_cache",
            "batch_size": 2,
            "short_valid_length": 1024,
            "max_length": 2048,
            "forward_calls": 2,
            "expected_key_lengths": [2048, 2049],
            "backends": {},
            "passed": False,
        }
        input_ids, attention_mask = _left_padded_batch(tokenizer)
        eager_logits_trace = None
        eager_tokens = None
        _clear_cuda()
        try:
            eager_logits_trace, eager_tokens, _, key_lengths = _cache_trace(
                model,
                "eager",
                input_ids,
                attention_mask,
                steps=2,
                block_size=args.block_size,
            )
            eager_finite = all(torch.isfinite(item).all().item() for item in eager_logits_trace)
            padding_case["eager"] = {
                "status": "ok",
                "finite": bool(eager_finite),
                "key_lengths": key_lengths,
            }
        except Exception as exc:
            padding_case["eager"] = _exception_result(exc)

        if eager_logits_trace is not None and eager_tokens is not None \
                and padding_case["eager"].get("finite", False):
            for backend in args.backends:
                _clear_cuda()
                try:
                    candidate_logits, candidate_tokens, route, key_lengths = _cache_trace(
                        model,
                        backend,
                        input_ids,
                        attention_mask,
                        steps=2,
                        block_size=args.block_size,
                        forced_tokens=eager_tokens,
                    )
                    comparison = _compare_trace(
                        eager_logits_trace,
                        eager_tokens,
                        candidate_logits,
                        candidate_tokens,
                        key_lengths,
                    )
                    target_calls = sum(
                        row["calls"] for row in route["counts"]
                        if row["variant"] == route["expected_variant"] and row["operator"].startswith("extension.")
                        and row["key_length"] == 2048
                    )
                    result = {
                        "status": "ok",
                        "finite": comparison["finite"],
                        "comparison": comparison,
                        "route": route,
                        "target_cache_calls_at_2048": target_calls,
                        "target_hit": target_calls > 0,
                        "passed": comparison["passed"] and route["passed"] and target_calls > 0,
                    }
                    del candidate_logits, candidate_tokens
                except Exception as exc:
                    result = _exception_result(exc)
                padding_case["backends"][backend] = result
                _write_report(report, output_path)
                _clear_cuda()
        else:
            for backend in args.backends:
                padding_case["backends"][backend] = {
                    "status": "skipped_eager_failure",
                    "passed": False,
                    "finite": False,
                    "route_counts": [],
                }
        padding_case["passed"] = (
            bool(padding_case["eager"].get("finite", False))
            and all(padding_case["backends"][backend].get("passed", False)
                    for backend in args.backends)
        )
        report["left_padding"].append(padding_case)
        if not padding_case["passed"]:
            report["failures"].append("left_padding:max=2048")
        del input_ids, attention_mask, eager_logits_trace, eager_tokens
        _clear_cuda()
        report["completed"] = True

    except Exception as exc:
        report["fatal_error"] = _exception_result(exc)
        report["failures"].append("fatal_error")
    finally:
        report["case_counts_complete"] = (
            len(report["prefill"]) == len(PREFILL_LENGTHS)
            and len(report["forced_decode"]) == len(DECODE_START_LENGTHS)
            and len(report["left_padding"]) == 1
        )
        report["passed"] = report["completed"] and report["case_counts_complete"] and not report["failures"]
        _write_report(report, output_path)

    print(json.dumps({
        "passed": report["passed"],
        "output": str(output_path),
        "failure_count": len(report["failures"]),
    }, ensure_ascii=False, indent=2))
    return 0 if report["passed"] else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="results/cache_model_validation.json")
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--backends", type=_parse_backends, default=list(CACHE_BACKENDS))
    parser.add_argument("--dispatch-table")
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--route-probe", default=DEFAULT_ROUTE_PROBE)
    return parser


if __name__ == "__main__":
    raise SystemExit(run(build_parser().parse_args()))
