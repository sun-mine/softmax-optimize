"""Offline tuning followed by an independent adaptive validation pass."""
import argparse,json,random
from pathlib import Path
import torch
import fastsoftmax as fs
from benchmarks.common import DTYPES,environment,measure,write_csv
from benchmarks.triton_baseline import softmax as triton_softmax

def main():
 p=argparse.ArgumentParser();p.add_argument('--suite',choices=['smoke','core','full'],default='core');p.add_argument('--warmup',type=int,default=100);p.add_argument('--repeats',type=int,default=1000);p.add_argument('--output',default='results/kernel_results.csv');p.add_argument('--tune-blocks',action='store_true');p.add_argument('--validation-only',action='store_true');a=p.parse_args()
 ms={'smoke':[32,512],'core':[32,512,4096],'full':[1,32,128,512,1024,4096,8192]}[a.suite]
 ns=[32,64,128,256,512,1024,2048,4096,8192,16384,127,513,1025,2049,4097]
 if a.suite=='smoke':ns=[128,1025,4096]
 torch.manual_seed(20261205);random.seed(20261205);rows=[];table={}
 out=Path(a.output);out.parent.mkdir(parents=True,exist_ok=True)
 phase_environment=environment();phase_environment['tuning_seed']=20261205;phase_environment['validation_seed']=20261206
 (out.parent/('environment_validation.json' if a.validation_only else 'environment.json')).write_text(json.dumps(phase_environment,indent=2))
 variants=['naive','block','warp','vectorized','online']
 if not a.validation_only:
  for dtype_name,dtype in DTYPES.items():
   for m in ms:
    for n in ns:
     x=torch.randn(m,n,device='cuda',dtype=dtype);ref=torch.softmax(x,dim=-1)
     candidates=[('pytorch',256),('triton',256)]
     for v in variants:
      blocks=[32,64,128,256,512,1024] if a.tune_blocks and v in ('block','warp','vectorized','online') else [256]
      candidates += [(v,b) for b in blocks]
     random.shuffle(candidates);shape_rows=[]
     for v,b in candidates:
      fn=(lambda:torch.softmax(x,dim=-1)) if v=='pytorch' else ((lambda:triton_softmax(x)) if v=='triton' else (lambda v=v,b=b:fs.softmax(x,variant=v,block_size=b)))
      actual=fn();tol=1e-5 if dtype==torch.float32 else (5e-4 if dtype==torch.float16 else 4e-3)
      torch.testing.assert_close(actual,ref,atol=tol,rtol=tol*5)
      rec={'dtype':dtype_name,'M':m,'N':n,'variant':v,'block_size':b,'effective_block_size':min(b,256) if v=='warp' and n<=1024 else b,**measure(fn,a.warmup,a.repeats)}
      rec['effective_GBps']=2*x.numel()*x.element_size()/rec['gpu_us']/1000;rec['max_abs_error']=(actual.float()-ref.float()).abs().max().item()
      rows.append(rec);shape_rows.append(rec)
     best=min((r for r in shape_rows if r['variant'] in variants),key=lambda r:r['gpu_us'])
     table[f'{dtype_name}:{m}:{n}']={'variant':best['variant'],'block_size':best['block_size']}
     write_csv(out,rows);print(f'{dtype_name} {m}x{n} best={best["variant"]}/{best["block_size"]} {best["gpu_us"]:.3f}us',flush=True)
  dispatch={'schema_version':1,'devices':{torch.cuda.get_device_name():table}};dispatch_path=out.parent/'dispatch.json';dispatch_path.write_text(json.dumps(dispatch,indent=2));(out.parent/'kernel_dispatch.json').write_text(json.dumps(dispatch,indent=2));fs.load_dispatch(dispatch_path)
 else:
  import csv
  with out.open() as f:rows=[r for r in csv.DictReader(f) if r['variant'] not in ('adaptive','pytorch_validation')]
  dispatch_path=out.parent/'kernel_dispatch.json'
  fs.load_dispatch(dispatch_path)
 # Validation uses an independent, reproducible RNG stream in both modes.
 torch.manual_seed(20261206)
 for dtype_name,dtype in DTYPES.items():
  for m in ms:
   for n in ns:
    x=torch.randn(m,n,device='cuda',dtype=dtype);ref=x.softmax(-1)
    for v,fn in [('pytorch_validation',lambda:x.softmax(-1)),('adaptive',lambda:fs.softmax(x))]:
     actual=fn();tol=1e-5 if dtype==torch.float32 else (5e-4 if dtype==torch.float16 else 4e-3)
     torch.testing.assert_close(actual,ref,atol=tol,rtol=tol*5)
     rec={'dtype':dtype_name,'M':m,'N':n,'variant':v,'block_size':0,**measure(fn,a.warmup,a.repeats)}
     rec['effective_GBps']=2*x.numel()*x.element_size()/rec['gpu_us']/1000;rec['max_abs_error']=(actual.float()-ref.float()).abs().max().item();rows.append(rec)
 write_csv(out,rows);print('Saved',out,'and',dispatch_path,flush=True)
if __name__=='__main__':main()
