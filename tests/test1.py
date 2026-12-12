import time
import torch
import fastsoftmax as fs


x = torch.randn(8192, 1024, device="cuda", dtype=torch.float16)
# 预热
for _ in range(5):
    fs.softmax(x, variant="naive")
    torch.softmax(x, dim=-1)
torch.cuda.synchronize()

def bench(fn, n=20):
    times = []
    for _ in range(n):
        torch.cuda.synchronize()
        s = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - s)
    times.sort()
    return times[n // 2] * 1000   # 中位数, ms
t2 = bench(lambda: torch.softmax(x, dim=-1))
t1 = bench(lambda:fs.softmax(x, variant="vectorized", block_size=256))

print(f"vectorized : {t1:.3f} ms")
print(f"pytorch : {t2:.3f} ms")