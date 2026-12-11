"""Complete attention and scale-mask-softmax comparisons (distinct levels)."""
import argparse
import torch
import torch.nn.functional as F
import fastsoftmax as fs
from benchmarks.common import measure,write_csv

def main():
 p=argparse.ArgumentParser();p.add_argument('--repeats',type=int,default=1000);p.add_argument('--warmup',type=int,default=100);a=p.parse_args()
 rows=[];torch.manual_seed(42)
 for qlen,klen in [(1,128),(1,512),(1,2048),(1,4096),(128,128),(512,512),(1024,1024),(2048,2048)]:
  q=torch.randn(1,32,qlen,128,device='cuda',dtype=torch.bfloat16);k=torch.randn(1,8,klen,128,device='cuda',dtype=torch.bfloat16);v=torch.randn_like(k)
  kr=k.repeat_interleave(4,1);vr=v.repeat_interleave(4,1);mask=torch.zeros(1,1,qlen,klen,device='cuda',dtype=q.dtype)
  blocked=torch.arange(klen,device='cuda')[None,:]>torch.arange(qlen,device='cuda')[:,None]+klen-qlen;mask.masked_fill_(blocked,torch.finfo(q.dtype).min)
  scale=128**-0.5;scores=q@kr.transpose(-2,-1)
  def reference():return ((scores*scale)+mask).softmax(-1,dtype=torch.float32).to(q.dtype)
  def fused():return fs.fused_softmax(scores,mask,scale)
  for name,fn in [('eager_scale_mask_softmax',reference),('fused_scale_mask_softmax',fused)]:
   err=(fn().float()-reference().float()).abs().max().item();torch.testing.assert_close(fn(),reference(),atol=4e-3,rtol=2e-2)
   rows.append({'level':'normalization','Q':qlen,'K':klen,'variant':name,'max_abs_error':err,**measure(fn,a.warmup,a.repeats)})
  def attention(kind):
   kk=k.repeat_interleave(4,1);vv=v.repeat_interleave(4,1)
   if kind=='sdpa':return F.scaled_dot_product_attention(q,kk,vv,attn_mask=mask,dropout_p=0.,scale=scale)
   s=q@kk.transpose(-2,-1)
   if kind=='fused':probs=fs.fused_softmax(s,mask,scale)
   else:
    s=s*scale+mask;probs=fs.softmax(s) if kind=='adaptive' else s.softmax(-1,dtype=torch.float32).to(q.dtype)
   return probs@vv
  ref=attention('eager')
  for name in ['eager','adaptive','fused','sdpa']:
   fn=lambda name=name:attention(name);err=(fn().float()-ref.float()).abs().max().item()
   torch.testing.assert_close(fn(),ref,atol=2e-2,rtol=2e-2)
   rows.append({'level':'attention','Q':qlen,'K':klen,'variant':name,'max_abs_error':err,**measure(fn,a.warmup,a.repeats)})
  print(f'Q={qlen}, K={klen} complete',flush=True)
 write_csv('results/attention_results.csv',rows)
if __name__=='__main__':main()
