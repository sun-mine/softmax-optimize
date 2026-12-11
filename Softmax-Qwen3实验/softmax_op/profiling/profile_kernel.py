"""One selected kernel and shape for Nsight Compute (not latency benchmarking)."""
import argparse
import torch
import fastsoftmax
p=argparse.ArgumentParser()
p.add_argument('--variant',default='vectorized')
p.add_argument('--rows',type=int,default=4096)
p.add_argument('--cols',type=int,default=4096)
p.add_argument('--dtype',choices=['float32','float16','bfloat16'],default='float32')
a=p.parse_args()
x=torch.randn(a.rows,a.cols,device='cuda',dtype=getattr(torch,a.dtype))
for _ in range(3):
 if a.variant=='pytorch':torch.softmax(x,dim=-1)
 else:fastsoftmax.softmax(x,variant=a.variant)
torch.cuda.synchronize()
