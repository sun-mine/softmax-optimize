import time

import torch
import fastsoftmax as fs


x = torch.randn(8192, 4096, device="cuda", dtype=torch.bfloat16)

torch.cuda.synchronize()


start = time.perf_counter()
y2 = torch.softmax(x, dim=-1)
torch.cuda.synchronize()
t2 = time.perf_counter() - start

start = time.perf_counter()
y1 = fs.softmax(x, variant="compatible")
torch.cuda.synchronize()
t1 = time.perf_counter() - start

print("fastsoftmax naive shape:", y1.shape)
print("torch.softmax shape:", y2.shape)
print(f"fastsoftmax naive 耗时: {t1 * 1000:.3f} ms")
print(f"torch.softmax  耗时: {t2 * 1000:.3f} ms")
