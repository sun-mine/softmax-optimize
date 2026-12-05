import torch,fastsoftmax as fs
for dtype in [torch.float32,torch.float16,torch.bfloat16]:
 for n in [31,128,513,4097]:
  x=torch.randn(33*n+1,device='cuda',dtype=dtype)[1:].view(33,n)
  for v in ['naive','block','warp','vectorized','online']:
   for b in [32,256,512,1024]:fs.softmax(x,variant=v,block_size=b)
  scores=x.view(1,1,33,n);fs.fused_softmax(scores,None,.125)
torch.cuda.synchronize()
print('Sanitizer workload completed')
