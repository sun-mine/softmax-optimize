#!/usr/bin/env python3
"""Paired BF16 cache experiments, with exact-reference and routing checks."""
import argparse
import gc
import hashlib
import json
import random
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import fastsoftmax as fs
from benchmarks.common import environment, write_csv

VARIANTS = ("compatible", "compatible_smem", "compatible_smem_exp")


def evidence_identity():
    files = ("csrc/compatible.cuh", "csrc/kernels.cu", "csrc/launchers.h",
             "csrc/bindings.cpp", "fastsoftmax/__init__.py", "models/qwen3.py")
    return dict(
        extension_sha256=hashlib.sha256(Path(fs._C.__file__).read_bytes()).hexdigest(),
        source_sha256={name: hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in files},
        torch=torch.__version__, torch_cuda=torch.version.cuda,
        gpu=torch.cuda.get_device_name(), capability=list(torch.cuda.get_device_capability()))


def functions(x, mask, fused):
    scale = 0.08838834764831845
    if fused:
        result = {v: (lambda v=v: fs.fused_softmax(x, mask, scale, variant=v)) for v in VARIANTS}
        result["torch_fp32_reference"] = lambda: ((x * scale) + mask).float().softmax(-1).to(x.dtype)
    else:
        result = {v: (lambda v=v: fs.softmax(x, variant=v)) for v in VARIANTS}
        result["torch_fp32_reference"] = lambda: x.float().softmax(-1).to(x.dtype)
    return result


@torch.inference_mode()
def route_probe(output):
    rows = []
    for n in (2048, 4096, 2049, 4097):
        for fused in (False, True):
            x = torch.randn((1, 2, 17, n) if fused else (34, n), device="cuda", dtype=torch.bfloat16)
            mask = torch.zeros((1, 1, 17, n), device="cuda", dtype=x.dtype) if fused else None
            fns = functions(x, mask, fused)
            reference = fns["torch_fp32_reference"]()
            kernel_names = {}
            for variant in VARIANTS:
                fn = fns[variant]
                for _ in range(3): fn()
                torch.cuda.synchronize()
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as p:
                    actual = fn()
                    torch.cuda.synchronize()
                names = sorted({e.name for e in p.events() if e.device_type == torch.autograd.DeviceType.CUDA})
                expected = "compatible_smem_kernel" if variant != "compatible" and n in (2048, 4096) else "compatible_block_kernel"
                exact = torch.equal(actual, reference)
                hit = any(expected in name for name in names)
                kernel_names[variant] = names
                rows.append(dict(N=n, fused=fused, variant=variant, kernel_names=names,
                                 expected_kernel=expected, route_passed=hit, exact=exact))
                assert exact and hit, rows[-1]
            if n in (2048, 4096):
                assert kernel_names["compatible_smem"] != kernel_names["compatible_smem_exp"]
    output.write_text(json.dumps({"passed": True, "cases": rows,
        "identity": evidence_identity(), "created_at_utc": datetime.now(timezone.utc).isoformat()}, indent=2))
    print("route probe passed", len(rows), flush=True)


@torch.inference_mode()
def one_sample(fn, reference, inner, iterations):
    for _ in range(10): fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(inner): out = fn()
    out.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(out, reference, rtol=0, atol=0, equal_nan=True)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iterations): graph.replay()
    end.record()
    end.synchronize()
    gpu_us = start.elapsed_time(end) * 1000 / (inner * iterations)
    # Wall time includes Python, dispatch, allocation and the final synchronize.
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(30): value = fn()
    torch.cuda.synchronize()
    api_us = (time.perf_counter() - t) * 1e6 / 30
    del graph, out, value
    return gpu_us, api_us


@torch.inference_mode()
def run(args):
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available()
    assert torch.__version__.split("+")[0] == "2.6.0"
    torch.manual_seed(20261206)
    route_probe(out / "route_probe.json")
    if args.probe_only: return
    shapes = [(32,2048),(512,2048),(4096,2048),(65536,2048),
              (32,4096),(512,4096),(4096,4096),(131072,4096),
              (32,2049),(32,4097),(512,512)]
    if args.quick: shapes = [(32,2048),(4096,2048),(32,4096),(4096,4096)]
    samples, summary = [], []
    order_rng = random.Random(20261206)
    for m,n in shapes:
        for fused in (False, True):
            gc.collect(); torch.cuda.empty_cache()
            x = torch.randn((1,1,m,n) if fused else (m,n), device="cuda", dtype=torch.bfloat16)
            # A broadcast nonzero additive mask exercises the fused input path.
            mask = torch.randn((1,1,1,n),device="cuda",dtype=x.dtype) * 0.25 if fused else None
            fns = functions(x, mask, fused)
            reference = fns["torch_fp32_reference"]()
            for name, fn in fns.items():
                torch.testing.assert_close(fn(), reference, rtol=0, atol=0, equal_nan=True)
            inner = 16 if x.numel() <= 1_048_576 else (4 if x.numel() <= 16_777_216 else 1)
            iterations = 40 if inner > 1 else 10
            case_samples = {name: [] for name in fns}
            for trial in range(args.rounds):
                order = list(fns); order_rng.shuffle(order)
                for name in order:
                    gpu, api = one_sample(fns[name], reference, inner, iterations)
                    row = dict(M=m,N=n,fused=fused,variant=name,trial=trial,
                               graph_gpu_us=gpu,api_us=api,order=order)
                    samples.append(row); case_samples[name].append(row)
            for name, values in case_samples.items():
                summary.append(dict(M=m,N=n,fused=fused,variant=name,
                    graph_gpu_us=statistics.median(v["graph_gpu_us"] for v in values),
                    graph_min_us=min(v["graph_gpu_us"] for v in values),
                    graph_max_us=max(v["graph_gpu_us"] for v in values),
                    api_us=statistics.median(v["api_us"] for v in values),
                    samples=len(values),exact=True,cache_active=n in (2048,4096) and name in VARIANTS[1:]))
            print(json.dumps(summary[-4:]), flush=True)
            (out/"operator_samples.json").write_text(json.dumps(samples,indent=2))
            write_csv(out/"operator_summary.csv", summary)
            del x,mask,reference,fns
    (out/"operator_metadata.json").write_text(json.dumps({
        **environment(),"seed":20261206,"rounds":args.rounds,"shapes":shapes,
        "baseline":"BF16 input -> FP32 softmax -> BF16 output; fused rounds scale and mask in BF16",
        "scope":"Paired randomized rounds; CUDA Graph timing separated from synchronized Python API loop; no profiler during timing"
    },indent=2))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir",default="results/cache_optimization_20261206")
    parser.add_argument("--rounds",type=int,default=5)
    parser.add_argument("--quick",action="store_true")
    parser.add_argument("--probe-only",action="store_true")
    run(parser.parse_args())
