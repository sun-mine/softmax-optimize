import torch
import triton
import triton.language as tl
@triton.jit
def _kernel(X,Y,N:tl.constexpr,BLOCK:tl.constexpr):
    row=tl.program_id(0);col=tl.arange(0,BLOCK)
    x=tl.load(X+row*N+col,col<N,other=-float('inf')).to(tl.float32)
    e=tl.exp(x-tl.max(x,axis=0));tl.store(Y+row*N+col,e/tl.sum(e,axis=0),col<N)
def softmax(x):
    n=x.shape[-1];y=torch.empty_like(x)
    _kernel[(x.numel()//n,)](x,y,n,triton.next_power_of_2(n),num_warps=4 if n<2048 else 8)
    return y
