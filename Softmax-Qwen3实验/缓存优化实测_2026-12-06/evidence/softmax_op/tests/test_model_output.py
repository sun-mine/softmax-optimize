#!/usr/bin/env python3
"""Real-checkpoint Qwen3 attention regression checks.

This intentionally uses a tiny, fixed Chinese corpus.  Its teacher-forcing
NLL/PPL is a regression smoke signal, not a standard perplexity evaluation and
must not be reported as model quality.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
import torch.nn.functional as F

from models.qwen3 import (
    DEFAULT_MODEL_PATH,
    QWEN3_BACKENDS,
    last_logits_kwargs,
    load_dispatch_table,
    load_qwen3,
    qwen3_attention_backend,
)

# Fixed before any experiment is run.  They deliberately combine distribution
# checks with exact greedy-token agreement; thresholds must not be tuned from a
# produced result.
THRESHOLDS = {
    "adaptive": {"max_abs": 0.25, "mean_abs": 0.015, "nll_abs": 0.020, "ppl_rel": 0.030},
    "fused": {"max_abs": 0.25, "mean_abs": 0.015, "nll_abs": 0.020, "ppl_rel": 0.030},
    "sdpa": {"max_abs": 0.50, "mean_abs": 0.025, "nll_abs": 0.040, "ppl_rel": 0.050},
}

SMOKE_CORPUS = [
    "规律睡眠有助于维持白天的注意力和情绪稳定。",
    "如果胸痛持续或伴随呼吸困难，应当及时寻求医疗帮助。",
    "健康建议需要结合长期心率趋势、活动量和个人病史综合判断。",
    "每天适量运动，逐步形成可以长期坚持的生活习惯。",
]


def _to_cuda(batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.to("cuda") for key, value in batch.items()}


@torch.inference_mode()
def _full_logits(model: Any, batch: dict[str, torch.Tensor], backend: str,
                 block_size: int) -> torch.Tensor:
    with qwen3_attention_backend(model, backend, block_size=block_size):
        outputs = model(**batch, use_cache=False, return_dict=True)
    return outputs.logits.detach().cpu()


@torch.inference_mode()
def _cache_trace(model: Any, batch: dict[str, torch.Tensor], backend: str,
                 block_size: int, steps: int,
                 forced_tokens: list[torch.Tensor] | None = None) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    logits_trace: list[torch.Tensor] = []
    predicted_tokens: list[torch.Tensor] = []
    attention_mask = batch["attention_mask"]
    current_ids = batch["input_ids"]
    past_key_values = None
    kwargs = last_logits_kwargs(model, True)
    with qwen3_attention_backend(model, backend, block_size=block_size):
        for step in range(steps):
            outputs = model(
                input_ids=current_ids,
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
                return_dict=True,
                **kwargs,
            )
            step_logits = outputs.logits[:, -1, :]
            predicted = step_logits.argmax(dim=-1, keepdim=True)
            logits_trace.append(step_logits.detach().cpu())
            predicted_tokens.append(predicted.detach().cpu())
            past_key_values = outputs.past_key_values
            next_ids = forced_tokens[step].to(current_ids.device) if forced_tokens is not None else predicted
            current_ids = next_ids
            attention_mask = torch.cat(
                (attention_mask, torch.ones((attention_mask.shape[0], 1), dtype=attention_mask.dtype,
                                            device=attention_mask.device)),
                dim=1,
            )
    return logits_trace, predicted_tokens


@torch.inference_mode()
def _teacher_forcing_nll(model: Any, batch: dict[str, torch.Tensor], backend: str,
                         block_size: int) -> tuple[float, float, int]:
    with qwen3_attention_backend(model, backend, block_size=block_size):
        outputs = model(**batch, use_cache=False, return_dict=True)
    logits = outputs.logits[:, :-1, :].float()
    labels = batch["input_ids"][:, 1:]
    valid = batch["attention_mask"][:, 1:].bool()
    token_losses = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        reduction="none",
    ).reshape_as(labels)
    token_count = int(valid.sum().item())
    if token_count == 0:
        return math.nan, math.nan, 0
    nll = token_losses[valid].mean().item()
    ppl = math.exp(nll) if math.isfinite(nll) and nll < 700.0 else math.inf
    return nll, ppl, token_count


def _difference(reference: torch.Tensor, candidate: torch.Tensor,
                position_mask: torch.Tensor | None = None) -> dict[str, float]:
    if reference.shape != candidate.shape:
        raise AssertionError(f"logit shape mismatch: {reference.shape} != {candidate.shape}")
    if position_mask is not None:
        reference = reference[position_mask.bool()]
        candidate = candidate[position_mask.bool()]
    reference_finite = torch.isfinite(reference)
    candidate_finite = torch.isfinite(candidate)
    reference_nonfinite = int((~reference_finite).sum().item())
    candidate_nonfinite = int((~candidate_finite).sum().item())
    if reference_nonfinite or candidate_nonfinite:
        return {
            "max_abs": math.inf,
            "mean_abs": math.inf,
            "reference_nonfinite": reference_nonfinite,
            "candidate_nonfinite": candidate_nonfinite,
        }
    delta = (reference.float() - candidate.float()).abs()
    return {
        "max_abs": delta.max().item(),
        "mean_abs": delta.mean().item(),
        "reference_nonfinite": 0,
        "candidate_nonfinite": 0,
    }


def _check_difference(label: str, metrics: dict[str, float], threshold: dict[str, float],
                      failures: list[str]) -> None:
    for key in ("max_abs", "mean_abs"):
        if not math.isfinite(metrics[key]):
            failures.append(f"{label} {key} is non-finite")
        elif metrics[key] > threshold[key]:
            failures.append(f"{label} {key}={metrics[key]:.6g} exceeds {threshold[key]:.6g}")


def run_correctness(
    model_path: str = DEFAULT_MODEL_PATH,
    *,
    dispatch_table: str | None = None,
    backends: list[str] | None = None,
    block_size: int = 256,
    decode_steps: int = 16,
    report_path: str | Path | None = None,
    fail_on_threshold: bool = True,
) -> dict[str, Any]:
    if decode_steps <= 0:
        raise ValueError("decode_steps must be positive")
    load_dispatch_table(dispatch_table)
    model, tokenizer = load_qwen3(model_path)
    candidates = backends or ["adaptive", "fused", "sdpa"]
    if any(backend == "eager" or backend not in THRESHOLDS for backend in candidates):
        raise ValueError(f"candidate backends must be a subset of {tuple(THRESHOLDS)}")

    old_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    prefill_batch = _to_cuda(tokenizer(SMOKE_CORPUS[:2], padding=True, return_tensors="pt"))
    teacher_batch = _to_cuda(tokenizer(SMOKE_CORPUS, padding=True, return_tensors="pt"))
    cache_batch = _to_cuda(tokenizer(SMOKE_CORPUS[0], return_tensors="pt"))

    tokenizer.padding_side = "left"
    pad_batch = _to_cuda(tokenizer(
        ["心率趋势需要持续观察。", SMOKE_CORPUS[2]], padding=True, return_tensors="pt"
    ))
    tokenizer.padding_side = old_padding_side

    eager_prefill = _full_logits(model, prefill_batch, "eager", block_size)
    eager_pad = _full_logits(model, pad_batch, "eager", block_size)
    eager_cache_logits, eager_tokens = _cache_trace(
        model, cache_batch, "eager", block_size, decode_steps
    )
    eager_nll, eager_ppl, token_count = _teacher_forcing_nll(
        model, teacher_batch, "eager", block_size
    )

    report: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_path": model_path,
        "dtype": "bfloat16",
        "thresholds_predeclared": THRESHOLDS,
        "corpus": SMOKE_CORPUS,
        "corpus_scope": "fixed regression smoke corpus; not a standard perplexity evaluation",
        "decode_steps": decode_steps,
        "baseline": {"backend": "eager", "teacher_forcing_nll": eager_nll,
                     "teacher_forcing_ppl": eager_ppl, "teacher_forcing_tokens": token_count},
        "backends": {},
    }
    failures: list[str] = []
    if not math.isfinite(eager_nll) or not math.isfinite(eager_ppl) or token_count <= 0:
        failures.append("eager teacher-forcing reference is non-finite or empty")
    prefill_mask = prefill_batch["attention_mask"].cpu().bool()
    pad_mask = pad_batch["attention_mask"].cpu().bool()

    for backend in candidates:
        threshold = THRESHOLDS[backend]
        candidate_prefill = _full_logits(model, prefill_batch, backend, block_size)
        candidate_pad = _full_logits(model, pad_batch, backend, block_size)
        candidate_cache_logits, candidate_tokens = _cache_trace(
            model, cache_batch, backend, block_size, decode_steps, forced_tokens=eager_tokens
        )
        candidate_nll, candidate_ppl, candidate_token_count = _teacher_forcing_nll(
            model, teacher_batch, backend, block_size
        )

        prefill_diff = _difference(eager_prefill, candidate_prefill, prefill_mask)
        padding_diff = _difference(eager_pad, candidate_pad, pad_mask)
        cache_diffs = [
            _difference(reference, candidate)
            for reference, candidate in zip(eager_cache_logits, candidate_cache_logits)
        ]
        greedy_matches = [
            bool(torch.equal(reference, candidate))
            for reference, candidate in zip(eager_tokens, candidate_tokens)
        ]
        nll_abs = abs(candidate_nll - eager_nll)
        ppl_rel = abs(candidate_ppl - eager_ppl) / eager_ppl if eager_ppl > 0 else math.inf

        _check_difference(f"{backend} prefill", prefill_diff, threshold, failures)
        _check_difference(f"{backend} padding", padding_diff, threshold, failures)
        for step, metrics in enumerate(cache_diffs):
            _check_difference(f"{backend} cache step {step}", metrics, threshold, failures)
        if not all(greedy_matches):
            failures.append(f"{backend} greedy token mismatch at steps "
                            f"{[i for i, match in enumerate(greedy_matches) if not match]}")
        if not math.isfinite(candidate_nll) or not math.isfinite(candidate_ppl):
            failures.append(f"{backend} teacher-forcing NLL/PPL is non-finite")
        if not math.isfinite(nll_abs):
            failures.append(f"{backend} NLL delta is non-finite")
        elif nll_abs > threshold["nll_abs"]:
            failures.append(f"{backend} NLL delta={nll_abs:.6g} exceeds {threshold['nll_abs']:.6g}")
        if not math.isfinite(ppl_rel):
            failures.append(f"{backend} PPL relative delta is non-finite")
        elif ppl_rel > threshold["ppl_rel"]:
            failures.append(f"{backend} PPL relative delta={ppl_rel:.6g} exceeds {threshold['ppl_rel']:.6g}")
        if candidate_token_count != token_count:
            failures.append(f"{backend} teacher-forcing token count changed")

        report["backends"][backend] = {
            "prefill_logits": prefill_diff,
            "cache_decode_logits_by_step": cache_diffs,
            "greedy_token_matches_by_step": greedy_matches,
            "padding_mask_logits": padding_diff,
            "teacher_forcing_nll": candidate_nll,
            "teacher_forcing_ppl": candidate_ppl,
            "nll_abs_delta": nll_abs,
            "ppl_relative_delta": ppl_rel,
            "threshold": threshold,
        }

    report["failures"] = failures
    report["passed"] = not failures
    if report_path is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        report_path = ROOT / "results" / f"qwen3_correctness_{stamp}.json"
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    report["report_path"] = str(report_path)
    if failures and fail_on_threshold:
        raise AssertionError("; ".join(failures) + f" (full report: {report_path})")
    return report


def _parse_backends(value: str) -> list[str]:
    values = [item.strip() for item in value.split(",") if item.strip()]
    if not values or any(value not in THRESHOLDS for value in values):
        raise argparse.ArgumentTypeError(f"choose a comma-separated subset of {tuple(THRESHOLDS)}")
    return list(dict.fromkeys(values))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", default=DEFAULT_MODEL_PATH)
    parser.add_argument("--dispatch-table")
    parser.add_argument("--backends", type=_parse_backends, default=list(THRESHOLDS))
    parser.add_argument("--block-size", type=int, default=256)
    parser.add_argument("--decode-steps", type=int, default=16)
    parser.add_argument("--report-path")
    return parser


@pytest.mark.skipif(
    not torch.cuda.is_available() or not Path(os.environ.get("QWEN3_MODEL_PATH", DEFAULT_MODEL_PATH)).exists(),
    reason="requires CUDA and the real local Qwen3-8B checkpoint",
)
def test_real_qwen3_model_outputs() -> None:
    run_correctness(
        os.environ.get("QWEN3_MODEL_PATH", DEFAULT_MODEL_PATH),
        dispatch_table=os.environ.get("FASTSOFTMAX_DISPATCH_TABLE"),
    )


if __name__ == "__main__":
    arguments = build_parser().parse_args()
    result = run_correctness(
        arguments.model_path,
        dispatch_table=arguments.dispatch_table,
        backends=arguments.backends,
        block_size=arguments.block_size,
        decode_steps=arguments.decode_steps,
        report_path=arguments.report_path,
    )
    print(json.dumps({"passed": result["passed"], "report_path": result["report_path"]}, indent=2))
