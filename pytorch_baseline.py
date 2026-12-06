from itertools import product
from statistics import median

import torch

rows = (128, 512, 1024, 4096, 8192)
widths = (32, 64, 128, 256, 512, 768, 1000, 1024, 1025, 1536, 2048, 3072,
          4096, 8192, 16384)
warmup, steps, repeats = 100, 1000, 10
start = torch.cuda.Event(enable_timing=True)
end = torch.cuda.Event(enable_timing=True)

for m, n in product(rows, widths):
    x = torch.randn(m, n, device="cuda", dtype=torch.float32)
    y = torch.empty_like(x)
    for _ in range(warmup):
        torch.softmax(x, dim=-1, out=y)

    times_us = []
    for _ in range(repeats):
        start.record()
        for _ in range(steps):
            torch.softmax(x, dim=-1, out=y)
        end.record()
        end.synchronize()
        times_us.append(start.elapsed_time(end) * 1000 / steps)

    print(f"{m} x {n}: {median(times_us):.3f} us", flush=True)
