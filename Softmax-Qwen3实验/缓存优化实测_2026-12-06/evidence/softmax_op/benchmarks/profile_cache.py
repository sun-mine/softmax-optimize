#!/usr/bin/env python3
"""Six labeled kernels for Nsight; profiler timings are not benchmark scores."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from benchmarks.benchmark_cache import functions


@torch.inference_mode()
def main():
    torch.manual_seed(20261206)
    x = torch.randn(1,1,4096,4096,device="cuda",dtype=torch.bfloat16)
    mask = torch.randn(1,1,1,4096,device="cuda",dtype=x.dtype)*0.25
    jobs=[]
    for fused in (False,True):
        fns=functions(x,mask,fused)
        reference=fns.pop("torch_fp32_reference")()
        for variant,fn in fns.items():
            for _ in range(5): fn()
            jobs.append((f"{variant}/fused={fused}",fn,reference))
    torch.cuda.synchronize()
    torch.cuda.cudart().cudaProfilerStart()
    outputs=[]
    for label,fn,reference in jobs:
        torch.cuda.nvtx.range_push(label)
        outputs.append((fn(),reference))
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    torch.cuda.cudart().cudaProfilerStop()
    for actual,reference in outputs:
        torch.testing.assert_close(actual,reference,rtol=0,atol=0,equal_nan=True)
    print("6 profiled calls: exact BF16 reference matches")


if __name__ == "__main__":main()
