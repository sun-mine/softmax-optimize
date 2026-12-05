"""A CUPTI-free Python workload for external Nsight Systems capture."""
import argparse
import torch
from models.qwen3 import load_qwen3,qwen3_attention_backend,fixed_token_batch,load_dispatch_table
from profiling.profile_model import _workload
p=argparse.ArgumentParser();p.add_argument('--input-length',type=int,default=1024);p.add_argument('--decode-tokens',type=int,default=8);p.add_argument('--dispatch-table',default='results/dispatch.json');a=p.parse_args()
load_dispatch_table(a.dispatch_table);model,tok=load_qwen3();ids,mask=fixed_token_batch(tok,1,a.input_length)
with torch.inference_mode():
 for backend in ['eager','adaptive','fused','sdpa']:
  with qwen3_attention_backend(model,backend):_workload(model,ids,mask,'decode',a.decode_tokens)
 torch.cuda.synchronize();torch.cuda.cudart().cudaProfilerStart()
 # Prime profiler collection once outside labeled comparison ranges.
 with qwen3_attention_backend(model,'eager'):_workload(model,ids,mask,'decode',a.decode_tokens)
 torch.cuda.synchronize()
 for backend in ['eager','adaptive','fused','sdpa']:
  with torch.cuda.nvtx.range(backend),qwen3_attention_backend(model,backend):
   _workload(model,ids,mask,'decode',a.decode_tokens);torch.cuda.synchronize()
 torch.cuda.cudart().cudaProfilerStop()
print('Nsight capture completed for all four backends',flush=True)
