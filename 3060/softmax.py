import argparse
import ctypes
from pathlib import Path
from statistics import median

import torch


_DTYPES = {torch.float32: 0, torch.float16: 1, torch.bfloat16: 2}
_VARIANTS = (
    "naive", "block", "warp", "vectorized", "online",
    "compatible", "compatible_smem", "compatible_smem_exp", "fused",
)
_COMPATIBLE = _VARIANTS[5:8]
_CACHED = _COMPATIBLE[1:]
_FP32_VECTOR_BLOCKS = {512: 64, 4096: 512}
_BF16_VECTOR_BLOCKS = {512: 64, 4096: 256}


class _MaskLayout(ctypes.Structure):
    _fields_ = [
        ("strides", ctypes.c_int64 * 4),
        ("heads", ctypes.c_int),
        ("queries", ctypes.c_int),
        ("scale", ctypes.c_float),
    ]


_dll = ctypes.CDLL(str(Path(__file__).resolve().parent / "build" / "softmax3060.dll"))
_launch = _dll.softmax_cuda
_launch.argtypes = [
    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    ctypes.POINTER(_MaskLayout), ctypes.c_void_p,
]
_launch.restype = ctypes.c_int


def _run(x, variant, block_size, mask=None, layout=None):
    if (
        not x.is_cuda or x.dtype not in _DTYPES or x.ndim == 0
        or x.shape[-1] > 16384 or not x.is_contiguous() or x.requires_grad
    ):
        raise ValueError("Use a contiguous CUDA FP32, FP16 or BF16 inference tensor (last dim <= 16384)")
    if not isinstance(block_size, int) or block_size not in (32, 64, 128, 256, 512, 1024):
        raise ValueError("block_size must be a power of two in [32, 1024]")
    output = torch.empty_like(x)
    if x.numel():
        with torch.cuda.device(x.device):
            stream = torch.cuda.current_stream().cuda_stream
            status = _launch(
                x.data_ptr(), None if mask is None else mask.data_ptr(), output.data_ptr(),
                x.numel() // x.shape[-1], x.shape[-1], _DTYPES[x.dtype],
                _VARIANTS.index(variant), block_size, layout, stream,
            )
        if status:
            raise RuntimeError(f"CUDA kernel launch failed with error {status}")
    return output


def softmax(x, variant="vectorized", block_size=None):
    if variant not in _VARIANTS[:-1]:
        raise ValueError(f"Unknown softmax variant: {variant}")
    if variant in _COMPATIBLE and x.dtype != torch.bfloat16:
        raise ValueError("The compatible softmax variants require BF16")
    if block_size is None:
        block_size = 256
        if variant == "vectorized" and x.ndim:
            if x.dtype == torch.float32:
                block_size = _FP32_VECTOR_BLOCKS.get(x.shape[-1], block_size)
            elif x.dtype == torch.bfloat16:
                block_size = _BF16_VECTOR_BLOCKS.get(x.shape[-1], block_size)
    return _run(x, variant, block_size)


def fused_softmax(scores, mask=None, scale=1.0, *, variant="compatible", block_size=256):
    if variant not in (*_COMPATIBLE, "fused"):
        raise ValueError(f"Unknown fused variant: {variant}")
    if scores.ndim != 4:
        raise ValueError("Scores must have shape [B, H, Q, K]")
    if variant in _CACHED and scores.dtype != torch.bfloat16:
        raise ValueError("The cached fused variants require BF16")

    strides = [0] * 4
    if mask is not None:
        if (
            mask.device != scores.device or mask.dtype != scores.dtype
            or mask.ndim > 4 or not mask.is_contiguous() or mask.requires_grad
        ):
            raise ValueError("Use a contiguous additive mask on the scores' device and dtype")
        for axis, (size, stride) in enumerate(zip(mask.shape, mask.stride()), 4 - mask.ndim):
            if size not in (1, scores.shape[axis]):
                raise ValueError("Mask shape is not broadcastable to scores")
            strides[axis] = 0 if size == 1 else stride
    layout = _MaskLayout((ctypes.c_int64 * 4)(*strides), scores.shape[1], scores.shape[2], scale)
    return _run(scores, variant, block_size, mask, layout)


def gpu_time_us(fn):
    for _ in range(100):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(20):
            fn()

    times = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(5):
        start.record()
        for _ in range(10):
            graph.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) * 1000 / 200)
    return median(times)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("variant", nargs="?", choices=_VARIANTS, default="vectorized")
    parser.add_argument("--rows", type=int, default=8192)
    parser.add_argument("--cols", type=int)
    types = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}
    parser.add_argument("--dtype", choices=types)
    parser.add_argument("--fused", action="store_true", help="Run a compatible variant with scale and mask")
    args = parser.parse_args()
    variant = args.variant
    if args.fused and variant not in (*_COMPATIBLE, "fused"):
        parser.error("--fused requires fused or a compatible variant")

    torch.manual_seed(20261206)
    default_cols = {"warp": 1024, "compatible_smem": 2048, "compatible_smem_exp": 2048}
    cols = args.cols if args.cols is not None else default_cols.get(variant, 1025)
    if not 1 <= cols <= 16384:
        parser.error("--cols must be between 1 and 16384")
    if args.rows < 1:
        parser.error("--rows must be positive")
    dtype = types[args.dtype] if args.dtype else (torch.bfloat16 if variant in _COMPATIBLE else torch.float16)
    is_fused = args.fused or variant == "fused"
    shape = (1, 1, args.rows, cols) if is_fused else (args.rows, cols)
    x = torch.randn(shape, device="cuda", dtype=dtype)
    if is_fused:
        mask = torch.randn(cols, device=x.device, dtype=dtype)
        scale = 0.125
        custom = lambda: fused_softmax(x, mask, scale, variant=variant)
        reference = lambda: (x * scale + mask).float().softmax(-1).to(dtype)
    else:
        custom = lambda: softmax(x, variant=variant)
        if variant in _COMPATIBLE:
            reference = lambda: x.softmax(-1, dtype=torch.float32).to(dtype)
        else:
            reference = lambda: x.softmax(-1)

    tolerance = {torch.float32: 1e-5, torch.float16: 5e-4, torch.bfloat16: 4e-3}[dtype]
    torch.testing.assert_close(custom(), reference(), atol=tolerance, rtol=2e-3)
    pytorch_us, custom_us = gpu_time_us(reference), gpu_time_us(custom)
    print(f"{variant}, {dtype}, {shape} | PyTorch {pytorch_us:.2f} us | CUDA {custom_us:.2f} us")
    print(f"speedup: {pytorch_us / custom_us:.3f}x")


if __name__ == "__main__":
    main()
