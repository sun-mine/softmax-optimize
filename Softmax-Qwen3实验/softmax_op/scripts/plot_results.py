"""Render only measured data. Missing experiments are never synthesized."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
R=Path('results');F=R/'figures';F.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'figure.dpi':140,'savefig.dpi':180,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
COLORS={'pytorch':'#333333','naive':'#aab2bd','block':'#e6a23c','warp':'#7b68b5','vectorized':'#2a9d8f','online':'#d36b74','adaptive':'#0066cc','fused':'#d47615','sdpa':'#1b9e77','triton':'#8b572a','eager':'#333333'}
def save(fig,name):fig.tight_layout();fig.savefig(F/name,bbox_inches='tight');plt.close(fig)
summary={}
if (R/'kernel_results.csv').exists():
 d=pd.read_csv(R/'kernel_results.csv');base=d[d.variant=='pytorch_validation'][['dtype','M','N','gpu_us','api_us']].rename(columns={'gpu_us':'baseline_us','api_us':'baseline_api_us'})
 a=d[d.variant=='adaptive'].merge(base,on=['dtype','M','N']);a['speedup']=a.baseline_us/a.gpu_us;a['api_speedup']=a.baseline_api_us/a.api_us;a.to_csv(R/'kernel_speedups.csv',index=False)
 summary['kernel']={'shapes':len(a),'wins':int((a.speedup>1).sum()),'geomean_graph_speedup':float(np.exp(np.log(a.speedup).mean())),'max_graph_speedup':float(a.speedup.max()),'max_row':a.loc[a.speedup.idxmax()].to_dict(),'median_api_speedup':float(a.api_speedup.median())}
 fig,axs=plt.subplots(1,3,figsize=(15,4))
 for ax,(dtype,g) in zip(axs,a.groupby('dtype')):
  pv=g.pivot(index='M',columns='N',values='speedup');im=ax.imshow(pv.values,aspect='auto',cmap='RdYlGn',vmin=0.5,vmax=2.0)
  ax.set_title(dtype+' adaptive / PyTorch');ax.set_xticks(range(len(pv.columns)),pv.columns,rotation=90);ax.set_yticks(range(len(pv.index)),pv.index);ax.set_xlabel('N');ax.set_ylabel('M')
 fig.colorbar(im,ax=axs.ravel().tolist(),label='Graph GPU speedup (baseline/custom)',shrink=.7);fig.savefig(F/'kernel_heatmap.png',bbox_inches='tight');plt.close(fig)
 fig,axs=plt.subplots(1,3,figsize=(15,4))
 for ax,(dtype,g) in zip(axs,a.groupby('dtype')):
  for m in [1,32,512,4096,8192]:
   sub=g[(g.M==m)&g.N.isin([32,64,128,256,512,1024,2048,4096,8192,16384])].sort_values('N')
   ax.plot(sub.N,sub.speedup,'.-',label=f'M={m}')
  ax.axhline(1,color='#555',ls='--');ax.set_xscale('log',base=2);ax.set_xlabel('N');ax.set_ylabel('Graph speedup vs PyTorch');ax.set_title(dtype);ax.grid(alpha=.2)
 axs[-1].legend(fontsize=8);save(fig,'kernel_speedup.png')
 fig,ax=plt.subplots(figsize=(8,4))
 for dtype,g in a.groupby('dtype'):
  sub=g[g.M==32].sort_values('N');ax.plot(sub.N,sub.api_speedup,'.-',label=dtype)
 ax.axhline(1,color='#555',ls='--');ax.set_xscale('log',base=2);ax.set_xlabel('N');ax.set_ylabel('Synchronized API speedup (M=32)');ax.legend();ax.grid(alpha=.2);save(fig,'kernel_api_speedup.png')
 for metric,filename,ylabel in [('gpu_us','kernel_latency.png','CUDA Graph GPU time (us)'),('effective_GBps','kernel_bandwidth.png','Effective bandwidth (GB/s)')]:
  fig,axs=plt.subplots(1,3,figsize=(15,4))
  for ax,dtype in zip(axs,['float32','float16','bfloat16']):
   sub=d[(d.dtype==dtype)&(d.M==4096)&(d.N.isin([32,64,128,256,512,1024,2048,4096,8192,16384]))]
   for v in ['pytorch','block','warp','vectorized','online','adaptive','triton']:
    g=sub[sub.variant==v].sort_values('N');ax.plot(g.N,g[metric],'.-',label=v,color=COLORS[v])
   ax.set_xscale('log',base=2);ax.set_yscale('log');ax.set_title(dtype+', M=4096');ax.set_xlabel('N');ax.set_ylabel(ylabel);ax.grid(alpha=.2)
  axs[-1].legend(fontsize=8);save(fig,filename)
 fig,axs=plt.subplots(1,2,figsize=(12,4))
 for ax,shape in zip(axs,[(4096,1024),(4096,4096)]):
  g=d[(d.dtype=='bfloat16')&(d.M==shape[0])&(d.N==shape[1])&d.variant.isin(['pytorch','naive','block','warp','vectorized','online','adaptive','triton'])]
  ax.bar(g.variant,g.gpu_us,color=[COLORS[v] for v in g.variant]);ax.set_yscale('log');ax.set_ylabel('Graph GPU time (us, log)');ax.set_title(f'BF16 {shape[0]}x{shape[1]}');ax.tick_params(axis='x',rotation=35)
 save(fig,'kernel_ablation.png')
if (R/'attention_results.csv').exists():
 d=pd.read_csv(R/'attention_results.csv');g=d[d.level=='normalization'];p=g.pivot(index=['Q','K'],columns='variant',values='gpu_us');p['speedup']=p.eager_scale_mask_softmax/p.fused_scale_mask_softmax;summary['normalization_fusion']=p.reset_index().to_dict('records')
 fig,ax=plt.subplots(figsize=(9,4));p[['eager_scale_mask_softmax','fused_scale_mask_softmax']].plot.bar(ax=ax);ax.set_ylabel('Graph GPU time (us)');ax.set_yscale('log');ax.set_xlabel('(Q, K)');save(fig,'fusion_latency.png')
if (R/'thread_sweep/kernel_results.csv').exists():
 t=pd.read_csv(R/'thread_sweep/kernel_results.csv');fig,axs=plt.subplots(1,3,figsize=(15,4))
 for ax,n in zip(axs,[128,1025,4096]):
  for v in ['block','warp','vectorized','online']:
   sub=t[(t.dtype=='bfloat16')&(t.M==512)&(t.N==n)&(t.variant==v)].sort_values('block_size')
   ax.plot(sub.block_size,sub.gpu_us,'.-',label=v,color=COLORS[v])
  ax.set_title(f'BF16 512x{n}');ax.set_xlabel('Requested threads (warp <=1024 caps at 256)');ax.set_ylabel('Graph GPU time (us)');ax.set_xscale('log',base=2);ax.grid(alpha=.2)
 axs[-1].legend();save(fig,'block_size_sweep.png')
(R/'analysis_summary.json').write_text(json.dumps(summary,indent=2,ensure_ascii=False))
print(json.dumps(summary,indent=2,ensure_ascii=False))
