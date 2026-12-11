"""Reversible Qwen3 attention integration for fastsoftmax experiments.

Transformers 4.52.3 calls ``modeling_qwen3.eager_attention_forward`` when the
configuration selects eager attention.  The context manager below replaces
that function only for the duration of a run.  It never edits site-packages.
SDPA is selected through the model configuration and is restored afterwards.
"""

from __future__ import annotations

import inspect
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import torch

DEFAULT_MODEL_PATH = "/home/shipl/data/llm/Qwen-suggestion/Qwen3-8B"
QWEN3_BACKENDS = ("eager", "adaptive", "fused", "sdpa",
                  "adaptive_smem", "adaptive_smem_exp", "fused_smem", "fused_smem_exp")

# ``adaptive`` and ``fused`` consume BF16 scores directly, accumulate the
# reduction in FP32 inside fastsoftmax, and return BF16.  Thus they also remove
# eager's materialized scores.float() and subsequent .to(BF16) pair.
BACKEND_METADATA = {
    "eager": {"attention": "transformers eager", "cast_fused": False},
    "adaptive": {"attention": "fastsoftmax.softmax(variant=compatible)", "cast_fused": True, "normalization_version": "v2-torch2.6-bf16", "fixed_launch_layout": True},
    "fused": {"attention": "fastsoftmax.fused_softmax(scale+mask+softmax)", "cast_fused": True, "normalization_version": "v2-torch2.6-bf16", "fixed_launch_layout": True},
    "sdpa": {"attention": "torch scaled_dot_product_attention", "cast_fused": True},
}

for _name in ("adaptive_smem", "adaptive_smem_exp", "fused_smem", "fused_smem_exp"):
    _base = "fused" if _name.startswith("fused") else "adaptive"
    BACKEND_METADATA[_name] = {
        **BACKEND_METADATA[_base],
        "attention": f"fastsoftmax {_base} with {_name.split('_', 1)[1]} cache",
        "normalization_version": "v3-cache-experiment-torch2.6-bf16",
        "cache_columns": [2048, 4096],
        "fallback": "v2-compatible for other columns",
    }

_PATCH_LOCK = threading.RLock()


def load_dispatch_table(path: str | Path | None) -> Any:
    """Load a measured fastsoftmax dispatch table, when one was requested."""
    if path is None:
        return None
    import fastsoftmax

    return fastsoftmax.load_dispatch(str(path))


def load_qwen3(
    model_path: str | Path = DEFAULT_MODEL_PATH,
    *,
    device: str | torch.device = "cuda",
) -> tuple[Any, Any]:
    """Load the real Qwen3-8B checkpoint once in BF16 eager mode."""
    if not torch.cuda.is_available():
        raise RuntimeError("Qwen3 experiments require a CUDA GPU")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_path = str(model_path)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        trust_remote_code=False,
    )
    model.to(device)
    model.eval()
    model.requires_grad_(False)
    return model, tokenizer


def _all_model_configs(model: Any) -> list[Any]:
    configs: list[Any] = []
    seen: set[int] = set()
    for candidate in [getattr(model, "config", None), *[getattr(m, "config", None) for m in model.modules()]]:
        if candidate is not None and id(candidate) not in seen and hasattr(candidate, "_attn_implementation"):
            seen.add(id(candidate))
            configs.append(candidate)
    return configs


def _should_fallback(module: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                     attention_mask: torch.Tensor | None) -> bool:
    if module.training or query.device.type != "cuda":
        return True
    # The model-compatible arithmetic layout is validated for BF16 only.
    # Preserve Transformers eager for other model dtypes.
    if query.dtype != torch.bfloat16:
        return True
    if torch.is_grad_enabled() and any(t.requires_grad for t in (query, key, value)):
        return True
    # The optimized fused contract currently expects an additive mask in the
    # score dtype.  Preserve eager semantics for unusual bool/FP32 masks.
    if attention_mask is not None and attention_mask.dtype != query.dtype:
        return True
    return False


def _make_fast_eager_attention(original: Any, backend: str, block_size: int) -> Any:
    import fastsoftmax
    from transformers.models.qwen3.modeling_qwen3 import repeat_kv

    variant = "compatible"
    if backend.endswith("_smem_exp"):
        variant = "compatible_smem_exp"
    elif backend.endswith("_smem"):
        variant = "compatible_smem"

    def fast_eager_attention_forward(
        module: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask: torch.Tensor | None,
        scaling: float,
        dropout: float = 0.0,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if _should_fallback(module, query, key, value, attention_mask):
            return original(module, query, key, value, attention_mask, scaling, dropout=dropout, **kwargs)

        key_states = repeat_kv(key, module.num_key_value_groups)
        value_states = repeat_kv(value, module.num_key_value_groups)
        scores = torch.matmul(query, key_states.transpose(2, 3))
        causal_mask = None
        if attention_mask is not None:
            causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]

        if backend.startswith("fused"):
            attn_weights = fastsoftmax.fused_softmax(scores, causal_mask, scaling, variant=variant)
        else:
            scores = scores * scaling
            if causal_mask is not None:
                # Match the installed Transformers source: mask addition is
                # deliberately out of place.
                scores = scores + causal_mask
            attn_weights = fastsoftmax.softmax(
                scores,
                variant=variant,
                block_size=block_size,
            )

        attn_weights = torch.nn.functional.dropout(attn_weights, p=dropout, training=module.training)
        attn_output = torch.matmul(attn_weights, value_states)
        attn_output = attn_output.transpose(1, 2).contiguous()
        return attn_output, attn_weights

    fast_eager_attention_forward.__name__ = f"fastsoftmax_{backend}_qwen3_attention"
    fast_eager_attention_forward.__doc__ = f"Qwen3 eager-compatible {backend} attention."
    return fast_eager_attention_forward


@contextmanager
def qwen3_attention_backend(model: Any, backend: str, *, block_size: int = 256) -> Iterator[dict[str, Any]]:
    """Temporarily select one Qwen3 attention backend and restore all state.

    The patch is process-global inside Transformers, so the lock is held for
    the complete context.  This is intentional: concurrent model forwards with
    different attention implementations would otherwise race.
    """
    if backend not in QWEN3_BACKENDS:
        raise ValueError(f"unknown backend {backend!r}; expected one of {QWEN3_BACKENDS}")
    if block_size <= 0:
        raise ValueError("block_size must be positive")

    from transformers.models.qwen3 import modeling_qwen3

    with _PATCH_LOCK:
        configs = _all_model_configs(model)
        old_impls = [(config, config._attn_implementation) for config in configs]
        old_eager = modeling_qwen3.eager_attention_forward
        try:
            selected_impl = "sdpa" if backend == "sdpa" else "eager"
            for config in configs:
                config._attn_implementation = selected_impl
            if backend not in ("eager", "sdpa"):
                modeling_qwen3.eager_attention_forward = _make_fast_eager_attention(
                    old_eager, backend, block_size
                )
            yield {"backend": backend, "block_size": block_size, **BACKEND_METADATA[backend]}
        finally:
            modeling_qwen3.eager_attention_forward = old_eager
            for config, implementation in old_impls:
                config._attn_implementation = implementation


def supports_logits_to_keep(model: Any) -> bool:
    """Return whether the installed causal LM can avoid full-sequence logits."""
    return "logits_to_keep" in inspect.signature(model.forward).parameters


def last_logits_kwargs(model: Any, enabled: bool = True) -> dict[str, int]:
    if not enabled:
        return {}
    if not supports_logits_to_keep(model):
        raise RuntimeError(
            "installed Qwen3 forward lacks logits_to_keep; refusing to allocate full prefill logits by default"
        )
    return {"logits_to_keep": 1}


_FIXED_TEXT = (
    "心率、睡眠和日常活动需要结合长期趋势综合判断。"
    "出现持续胸痛或明显呼吸困难时应及时就医。"
    "规律作息、适量运动和均衡饮食有助于保持健康。"
)


def fixed_token_batch(tokenizer: Any, batch_size: int, sequence_length: int,
                      device: str | torch.device = "cuda") -> tuple[torch.Tensor, torch.Tensor]:
    """Build deterministic, valid token IDs of exactly the requested shape."""
    if batch_size <= 0 or sequence_length <= 0:
        raise ValueError("batch_size and sequence_length must be positive")
    pool = tokenizer.encode(_FIXED_TEXT, add_special_tokens=True)
    if not pool:
        raise RuntimeError("tokenizer produced no tokens for the fixed benchmark text")
    rows: list[list[int]] = []
    for batch_index in range(batch_size):
        offset = batch_index % len(pool)
        rotated = pool[offset:] + pool[:offset]
        repeats = (sequence_length + len(rotated) - 1) // len(rotated)
        rows.append((rotated * repeats)[:sequence_length])
    input_ids = torch.tensor(rows, dtype=torch.long, device=device)
    attention_mask = torch.ones_like(input_ids)
    return input_ids, attention_mask
