"""Exact BF16 regressions for the opt-in compatible shared-memory caches.

The cached kernels preserve the PyTorch 2.6 compatible arithmetic layout.
These tests therefore use bit-exact BF16 comparisons, including NaN placement,
rather than tolerances.
"""

from __future__ import annotations

import math

import pytest
import torch

import fastsoftmax as fs


CACHED_VARIANTS = ["compatible_smem", "compatible_smem_exp"]
CACHED_COLS = [2048, 4096]
# Odd boundaries exercise vector_layout=False.  The adjacent multiples of four
# prove that vector_layout=True alone is insufficient to select a cache kernel.
FALLBACK_COLS = [2044, 2047, 2049, 2052, 4092, 4095, 4097, 4100]
BF16 = torch.bfloat16


@pytest.fixture(scope="session", autouse=True)
def require_exact_target() -> None:
    assert torch.cuda.is_available(), "cache regressions require a real CUDA GPU"
    assert torch.__version__.split("+", 1)[0] == "2.6.0", (
        "exact compatible layout targets PyTorch 2.6.0"
    )


def _random_bf16(shape: tuple[int, ...], seed: int, offset: int = 0) -> torch.Tensor:
    generator = torch.Generator(device="cuda").manual_seed(seed)
    storage = torch.randn(
        math.prod(shape) + offset,
        device="cuda",
        dtype=BF16,
        generator=generator,
    )
    result = storage[offset:].view(shape)
    assert result.is_contiguous()
    assert result.storage_offset() == offset
    return result


def _reference(input: torch.Tensor) -> torch.Tensor:
    return input.float().softmax(-1).to(input.dtype)


def _fused_reference(
    scores: torch.Tensor,
    mask: torch.Tensor | None,
    scale: float,
) -> torch.Tensor:
    # The public contract deliberately rounds twice in BF16: once after the
    # scale and once after the additive mask, before FP32 softmax accumulation.
    transformed = scores * scale
    assert transformed.dtype == BF16
    if mask is not None:
        transformed = transformed + mask
        assert transformed.dtype == BF16
    return _reference(transformed)


def _assert_exact(actual: torch.Tensor, expected: torch.Tensor) -> None:
    assert actual.dtype == expected.dtype == BF16
    assert actual.shape == expected.shape
    torch.testing.assert_close(
        actual,
        expected,
        rtol=0,
        atol=0,
        equal_nan=True,
    )


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
@pytest.mark.parametrize("seed", [3, 37, 2026])
@pytest.mark.parametrize("offset", [0, 1, 3])
@pytest.mark.parametrize("rows", [1, 33])
def test_cached_softmax_random_exact(
    variant: str,
    cols: int,
    seed: int,
    offset: int,
    rows: int,
) -> None:
    input = _random_bf16((rows, cols), seed + rows * 101 + cols, offset)
    _assert_exact(fs.softmax(input, variant=variant), _reference(input))


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", FALLBACK_COLS)
@pytest.mark.parametrize("offset", [1, 3])
def test_cached_softmax_boundary_falls_back_to_compatible(
    variant: str,
    cols: int,
    offset: int,
) -> None:
    input = _random_bf16((5, cols), 7000 + cols + offset, offset)
    expected = _reference(input)
    compatible = fs.softmax(input, variant="compatible")
    candidate = fs.softmax(input, variant=variant)
    _assert_exact(compatible, expected)
    _assert_exact(candidate, compatible)


def _special_input(cols: int, kind: str) -> torch.Tensor:
    input = _random_bf16((3, cols), 8100 + cols)
    if kind == "nan":
        input[0, cols // 3] = torch.nan
    elif kind == "positive_inf":
        input[0, cols // 2] = torch.inf
    elif kind == "all_negative_inf":
        input[0].fill_(-torch.inf)
    elif kind == "all_min":
        input[0].fill_(torch.finfo(BF16).min)
    elif kind == "extreme_finite":
        input[0].fill_(-10000.0)
        input[0, 0] = torch.finfo(BF16).max
        input[0, 1] = torch.finfo(BF16).min
        input[0, 2] = 10000.0
        input[0, 3] = -10000.0
        input[0, 4::2] = 0.0
    else:  # pragma: no cover - guards the test data table itself
        raise AssertionError(f"unknown special input {kind}")
    return input


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
@pytest.mark.parametrize(
    "kind",
    ["nan", "positive_inf", "all_negative_inf", "all_min", "extreme_finite"],
)
def test_cached_softmax_special_values_exact(
    variant: str,
    cols: int,
    kind: str,
) -> None:
    input = _special_input(cols, kind)
    _assert_exact(fs.softmax(input, variant=variant), _reference(input))


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
@pytest.mark.parametrize("block_size", [32, 1024])
def test_cached_softmax_preserves_block_size_interface(
    variant: str,
    cols: int,
    block_size: int,
) -> None:
    input = _random_bf16((3, cols), 9000 + cols + block_size)
    _assert_exact(
        fs.softmax(input, variant=variant, block_size=block_size),
        _reference(input),
    )


def _broadcast_mask(
    kind: str,
    scores_shape: tuple[int, int, int, int],
    seed: int,
) -> torch.Tensor | None:
    batches, heads, queries, cols = scores_shape
    shapes = {
        "key": (cols,),
        "singleton_4d": (1, 1, 1, cols),
        "query_key": (1, 1, queries, cols),
        "batch_key": (batches, 1, 1, cols),
        "head_query_key": (1, heads, queries, cols),
        "full": scores_shape,
    }
    if kind == "none":
        return None
    generator = torch.Generator(device="cuda").manual_seed(seed)
    mask = torch.randn(
        shapes[kind],
        device="cuda",
        dtype=BF16,
        generator=generator,
    ) * 0.25
    mask[..., ::257] = -torch.inf
    assert mask.is_contiguous()
    return mask


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
@pytest.mark.parametrize(
    "mask_kind",
    [
        "none",
        "key",
        "singleton_4d",
        "query_key",
        "batch_key",
        "head_query_key",
        "full",
    ],
)
@pytest.mark.parametrize("scale", [0.08838834764831845, 1.3])
def test_cached_fused_broadcast_and_rounding_exact(
    variant: str,
    cols: int,
    mask_kind: str,
    scale: float,
) -> None:
    shape = (2, 3, 5, cols)
    scores = _random_bf16(shape, 10000 + cols)
    mask = _broadcast_mask(mask_kind, shape, 11000 + cols)
    expected = _fused_reference(scores, mask, scale)
    actual = fs.fused_softmax(scores, mask, scale, variant=variant)
    _assert_exact(actual, expected)


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", FALLBACK_COLS)
def test_cached_fused_boundary_falls_back_to_compatible(
    variant: str,
    cols: int,
) -> None:
    shape = (1, 2, 3, cols)
    offset = 1 if cols < 3000 else 3
    scores = _random_bf16(shape, 11500 + cols, offset)
    mask = _broadcast_mask("query_key", shape, 11700 + cols)
    scale = 0.6875
    expected = _fused_reference(scores, mask, scale)
    compatible = fs.fused_softmax(
        scores, mask, scale, variant="compatible"
    )
    candidate = fs.fused_softmax(scores, mask, scale, variant=variant)
    _assert_exact(compatible, expected)
    _assert_exact(candidate, compatible)


def _fused_special_case(cols: int) -> tuple[torch.Tensor, torch.Tensor]:
    scores = _random_bf16((1, 2, 5, cols), 12000 + cols)
    mask = torch.zeros((1, 1, 5, cols), device="cuda", dtype=BF16)

    scores[:, :, 0, cols // 3] = torch.nan
    scores[:, :, 1, cols // 2] = torch.inf
    mask[:, :, 2].fill_(-torch.inf)
    mask[:, :, 3].fill_(torch.finfo(BF16).min)
    scores[:, :, 4].fill_(-10000.0)
    scores[:, :, 4, 0] = torch.finfo(BF16).max
    scores[:, :, 4, 1] = torch.finfo(BF16).min
    scores[:, :, 4, 2] = 10000.0
    scores[:, :, 4, 3] = -10000.0
    scores[:, :, 4, 4::2] = 0.0
    return scores, mask


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
def test_cached_fused_special_values_exact(variant: str, cols: int) -> None:
    scores, mask = _fused_special_case(cols)
    scale = 0.75
    _assert_exact(
        fs.fused_softmax(scores, mask, scale, variant=variant),
        _fused_reference(scores, mask, scale),
    )


@pytest.mark.parametrize("cols", CACHED_COLS)
def test_fused_default_remains_compatible(cols: int) -> None:
    shape = (1, 2, 3, cols)
    scores = _random_bf16(shape, 13000 + cols)
    mask = _broadcast_mask("query_key", shape, 14000 + cols)
    scale = 0.625
    default = fs.fused_softmax(scores, mask, scale)
    explicit = fs.fused_softmax(scores, mask, scale, variant="compatible")
    _assert_exact(default, _fused_reference(scores, mask, scale))
    _assert_exact(default, explicit)


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
def test_cached_variants_are_independent_on_two_nondefault_streams(
    variant: str,
    cols: int,
) -> None:
    shape = (1, 2, 3, cols)
    first = _random_bf16(shape, 15000 + cols)
    second = _random_bf16(shape, 16000 + cols)
    first_mask = _broadcast_mask("query_key", shape, 17000 + cols)
    second_mask = _broadcast_mask("batch_key", shape, 18000 + cols)
    first_softmax_ref = _reference(first)
    second_softmax_ref = _reference(second)
    first_fused_ref = _fused_reference(first, first_mask, 0.5)
    second_fused_ref = _fused_reference(second, second_mask, 1.3)

    first_stream = torch.cuda.Stream()
    second_stream = torch.cuda.Stream()
    ready = torch.cuda.Event()
    ready.record()
    first_stream.wait_event(ready)
    second_stream.wait_event(ready)

    with torch.cuda.stream(first_stream):
        first_softmax = fs.softmax(first, variant=variant)
        first_fused = fs.fused_softmax(
            first, first_mask, 0.5, variant=variant
        )
    with torch.cuda.stream(second_stream):
        second_softmax = fs.softmax(second, variant=variant)
        second_fused = fs.fused_softmax(
            second, second_mask, 1.3, variant=variant
        )

    current = torch.cuda.current_stream()
    current.wait_stream(first_stream)
    current.wait_stream(second_stream)
    _assert_exact(first_softmax, first_softmax_ref)
    _assert_exact(second_softmax, second_softmax_ref)
    _assert_exact(first_fused, first_fused_ref)
    _assert_exact(second_fused, second_fused_ref)


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("cols", CACHED_COLS)
def test_cached_variants_cuda_graph_replay_reads_input_and_rewrites_output(
    variant: str,
    cols: int,
) -> None:
    shape = (1, 2, 3, cols)
    scores = _random_bf16(shape, 19000 + cols)
    mask = _broadcast_mask("query_key", shape, 20000 + cols)

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        fs.softmax(scores, variant=variant)
        fs.fused_softmax(scores, mask, 0.875, variant=variant)
    torch.cuda.current_stream().wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        softmax_output = fs.softmax(scores, variant=variant)
        fused_output = fs.fused_softmax(
            scores, mask, 0.875, variant=variant
        )

    original_softmax = _reference(scores)
    original_fused = _fused_reference(scores, mask, 0.875)
    scores[..., ::7].add_(2.0)
    assert mask is not None
    mask[..., 1::11].sub_(1.0)
    expected_softmax = _reference(scores)
    expected_fused = _fused_reference(scores, mask, 0.875)
    assert not torch.equal(original_softmax, expected_softmax)
    assert not torch.equal(original_fused, expected_fused)

    softmax_output.fill_(torch.nan)
    fused_output.fill_(torch.nan)
    graph.replay()
    torch.cuda.synchronize()
    _assert_exact(softmax_output, expected_softmax)
    _assert_exact(fused_output, expected_fused)


@pytest.mark.parametrize(
    ("api", "variant"),
    [
        pytest.param("softmax", "compatible_smem_typo", id="softmax-typo"),
        pytest.param("softmax", "cached", id="softmax-unregistered"),
        pytest.param("fused", "compatible_smem_typo", id="fused-typo"),
        pytest.param("fused", "adaptive", id="fused-non-compatible"),
    ],
)
def test_invalid_cached_variant_is_rejected(api: str, variant: str) -> None:
    scores = torch.zeros((1, 1, 1, 16), device="cuda", dtype=BF16)
    with pytest.raises(ValueError, match="unknown"):
        if api == "softmax":
            fs.softmax(scores, variant=variant)
        else:
            fs.fused_softmax(scores, None, 1.0, variant=variant)


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cached_softmax_rejects_non_bf16(variant: str, dtype: torch.dtype) -> None:
    input = torch.zeros((2, 2048), device="cuda", dtype=dtype)
    with pytest.raises(ValueError, match="BF16"):
        fs.softmax(input, variant=variant)


@pytest.mark.parametrize("variant", CACHED_VARIANTS)
@pytest.mark.parametrize("dtype", [torch.float16, torch.float32])
def test_cached_fused_rejects_non_bf16(variant: str, dtype: torch.dtype) -> None:
    scores = torch.zeros((1, 1, 2, 2048), device="cuda", dtype=dtype)
    with pytest.raises(ValueError, match="BF16"):
        fs.fused_softmax(scores, None, 0.5, variant=variant)
