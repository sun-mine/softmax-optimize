import torch
import time
device = "cuda" if torch.cuda.is_available() else "cpu"
seq_len = 2048
head_dim = 128
# 提前分配好张量，只分配一次，不放在循环里（非常关键）
Q = torch.rand(seq_len, head_dim, dtype=torch.float32, device=device)
K = torch.rand(seq_len, head_dim, dtype=torch.float32, device=device)
V = torch.rand(seq_len, head_dim, dtype=torch.float32, device=device)
# ---------------- 预热 warmup ----------------
# 跑几次，让cuda编译、缓存kernel
for _ in range(10):
    attn_score = Q @ K.T
    attn_prob = torch.softmax(attn_score, dim=-1)
    out = attn_prob @ V
torch.cuda.synchronize()
# ---------------- 循环推理 1000次 ----------------
iters = 1000
torch.cuda.synchronize()
t_start = time.time()
for _ in range(iters):
    attn_score = Q @ K.T
    attn_prob = torch.softmax(attn_score, dim=-1)
    out = attn_prob @ V
torch.cuda.synchronize()
t_total = time.time() - t_start
avg = t_total / iters
print(f"总迭代 {iters} 次")
print(f"总耗时: {t_total:.4f} s")
print(f"单次Attention推理平均耗时: {avg:.6f} s")
Q_cpu = torch.rand(seq_len, head_dim, dtype=torch.float32)
K_cpu = torch.rand(seq_len, head_dim, dtype=torch.float32)
V_cpu = torch.rand(seq_len, head_dim, dtype=torch.float32)
# CPU预热
for _ in range(10):
    attn_score = Q_cpu @ K_cpu.T
    attn_prob = torch.softmax(attn_score, dim=-1)
    out = attn_prob @ V_cpu
iters = 1000
t_start = time.time()
for _ in range(iters):
    attn_score = Q_cpu @ K_cpu.T
    attn_prob = torch.softmax(attn_score, dim=-1)
    out = attn_prob @ V_cpu
t_total = time.time() - t_start
avg = t_total / iters
print(f"CPU 总迭代 {iters} 次")
print(f"CPU 总耗时: {t_total:.4f} s")
print(f"CPU 单次平均耗时: {avg:.6f} s")
