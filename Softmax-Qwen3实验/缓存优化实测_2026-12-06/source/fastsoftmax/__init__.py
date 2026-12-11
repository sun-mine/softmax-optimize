"""Public API for the CUDA softmax optimization experiments."""

from __future__ import annotations

from typing import Any

import torch

from ._dispatch import clear_dispatch, dispatch_path, load_dispatch
from ._dispatch import choose as _choose

try:
    from . import _C
except ImportError as error:
    _C = None
    _extension_import_error = error
else:
    _extension_import_error = None


__all__ = [
    "softmax",
    "fused_softmax",
    "load_dispatch",
    "clear_dispatch",
    "dispatch_path",
]

_VARIANT_IDS = {
    "naive": 0,
    "block": 1,
    "warp": 2,
    "vectorized": 3,
    "online": 4,
    "compatible": 5,
    "compatible_smem": 6,
    "compatible_smem_exp": 7,
}
_COMPATIBLE_VARIANTS = {"compatible", "compatible_smem", "compatible_smem_exp"}
_SUPPORTED_DTYPES = {torch.float32, torch.float16, torch.bfloat16}
_MAX_COLS = 16384


def _reference_softmax(input: torch.Tensor) -> torch.Tensor:
    if input.dtype not in _SUPPORTED_DTYPES:
        return torch.softmax(input, dim=-1)
    return torch.softmax(input, dim=-1, dtype=torch.float32).to(input.dtype)


def _validate_block_size(block_size: int) -> None:
    if (
        not isinstance(block_size, int)
        or isinstance(block_size, bool)
        or block_size < 32
        or block_size > 1024
        or block_size & (block_size - 1)
    ):
        raise ValueError("block_size must be a power of two in [32, 1024]")


def _unsupported_reason(input: torch.Tensor) -> str | None:
    if input.dim() < 1:
        return "input must have at least one dimension"
    if not input.is_cuda:
        return "input is not a CUDA tensor"
    if input.dtype not in _SUPPORTED_DTYPES:
        return f"dtype {input.dtype} is not supported by the CUDA kernels"
    if not input.is_contiguous():
        return "input is not contiguous"
    if input.requires_grad:
        return "input requires gradients"
    if input.shape[-1] == 0:
        return "the last dimension is empty"
    if input.shape[-1] > _MAX_COLS:
        return f"last dimension {input.shape[-1]} exceeds {_MAX_COLS}"
    return None


def _require_extension() -> Any:
    if _C is None:
        raise RuntimeError(
            "fastsoftmax CUDA extension is not built; run "
            "`python setup.py build_ext --inplace` from the project root"
        ) from _extension_import_error
    return _C


def softmax(
    input: torch.Tensor,
    variant: str = "adaptive",
    block_size: int = 256,
) -> torch.Tensor:
    """Compute FP32-accumulating softmax over the last dimension.

    ``adaptive`` uses only an offline dispatch table or a deterministic
    heuristic; it never benchmarks during an application call. Unsupported
    inference inputs use the equivalent PyTorch model path. A named CUDA
    variant is strict so benchmark mistakes cannot silently become fallbacks.
    ``compatible`` targets BF16 on PyTorch 2.6.0, using a fixed arithmetic
    layout; its launch dimensions are independent of ``block_size``.
    ``compatible_smem`` and ``compatible_smem_exp`` are opt-in BF16 cache
    experiments at N=2048/4096; other lengths use the compatible kernel.
    """

    if not isinstance(input, torch.Tensor):
        raise TypeError("input must be a torch.Tensor")
    if variant != "adaptive" and variant not in _VARIANT_IDS:
        raise ValueError(
            f"unknown variant {variant!r}; expected adaptive or one of "
            f"{sorted(_VARIANT_IDS)}"
        )
    _validate_block_size(block_size)
    if variant in _COMPATIBLE_VARIANTS and input.dtype != torch.bfloat16:
        raise ValueError("compatible targets BF16 model normalization on PyTorch 2.6.0")

    reason = _unsupported_reason(input)
    if reason is not None:
        if variant != "adaptive":
            raise RuntimeError(f"variant {variant!r} requires a supported CUDA input: {reason}")
        return _reference_softmax(input)

    selected_variant = variant
    selected_block_size = block_size
    if variant == "adaptive":
        selected_variant, selected_block_size = _choose(input)
    extension = _require_extension()
    return extension.softmax(
        input,
        _VARIANT_IDS[selected_variant],
        selected_block_size,
    )


def _mask_is_supported(scores: torch.Tensor, mask: torch.Tensor | None) -> bool:
    if mask is None:
        return True
    if (
        not isinstance(mask, torch.Tensor)
        or not mask.is_cuda
        or mask.device != scores.device
        or mask.dtype != scores.dtype
        or not mask.is_contiguous()
        or mask.dim() > 4
        or mask.requires_grad
    ):
        return False
    padded_shape = (1,) * (4 - mask.dim()) + tuple(mask.shape)
    return all(mask_dim in (1, score_dim) for mask_dim, score_dim in zip(padded_shape, scores.shape))


def _reference_fused(
    scores: torch.Tensor,
    mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    transformed = scores * scale
    if mask is not None:
        transformed = transformed + mask
    if not scores.is_floating_point():
        raise TypeError("fused_softmax requires floating-point scores")
    accumulation = torch.float32 if transformed.dtype in _SUPPORTED_DTYPES else transformed.dtype
    return torch.softmax(transformed, dim=-1, dtype=accumulation).to(scores.dtype)


def fused_softmax(
    scores: torch.Tensor,
    mask: torch.Tensor | None,
    scale: float,
    *,
    variant: str = "compatible",
) -> torch.Tensor:
    """Fuse scale, broadcast additive mask, and last-axis softmax.

    CUDA kernels round ``scores * scale`` to the score dtype and then round
    the mask addition to that dtype before the FP32 reduction, matching eager
    low-precision tensor operations. Output always has ``scores.dtype``.
    The optional BF16 cache variants use the same shape guards as softmax.
    """

    if variant not in _COMPATIBLE_VARIANTS:
        raise ValueError(f"unknown fused compatible variant {variant!r}")
    if not isinstance(scores, torch.Tensor):
        raise TypeError("scores must be a torch.Tensor")
    if variant != "compatible" and scores.dtype != torch.bfloat16:
        raise ValueError("cached compatible variants require BF16 scores")
    reason = _unsupported_reason(scores)
    if scores.dim() != 4:
        reason = "scores do not have shape [B, H, Q, K]"
    if not _mask_is_supported(scores, mask):
        reason = "mask is not a supported contiguous additive broadcast mask"
    if reason is not None:
        return _reference_fused(scores, mask, scale)
    extension = _require_extension()
    return extension.fused_softmax(scores, mask, float(scale), 256, _VARIANT_IDS[variant] - 5)
