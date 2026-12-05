"""Parse measured Nsight counters and merge GPU activity intervals per NVTX range."""
import csv,json,math,sqlite3
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
R=Path('results');F=R/'figures';F.mkdir(exist_ok=True)
def read(path):
 with open(path) as f:return list(csv.DictReader(f))
def number(value):
 try:return float(value.replace(',',''))
 except (ValueError,AttributeError):return None
ncu=[]
for p in sorted((R/'ncu').glob('*.csv')):
 rows=read(p);units,raw=rows[0],rows[1]
 def get(key):return number(raw.get(key))
 duration=get('gpu__time_duration.sum');unit=units['gpu__time_duration.sum']
 duration*= {'nsecond':.001,'usecond':1,'msecond':1000,'second':1e6}[unit]
 bw=get('dram__bytes.sum.per_second');bw*= {'byte/second':1e-9,'Kbyte/second':1e-6,'Mbyte/second':1e-3,'Gbyte/second':1}[units['dram__bytes.sum.per_second']]
 stalled={k:get(k) for k in raw if k.startswith('smsp__average_warps_issue_stalled_') and 'not_selected' not in k and 'selected_per' not in k}
 stalled={k:v for k,v in stalled.items() if v is not None and math.isfinite(v)}
 top=max(stalled,key=stalled.get)
 ncu.append({'case':p.stem,'duration_us':duration,'dram_GBps':bw,
  'dram_peak_pct':get('gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed'),
  'sm_peak_pct':get('sm__throughput.avg.pct_of_peak_sustained_elapsed'),
  'achieved_occupancy_pct':get('sm__warps_active.avg.pct_of_peak_sustained_active'),
  'registers_per_thread':get('launch__registers_per_thread'),'shared_bytes_per_block':get('launch__shared_mem_per_block')*{'byte/block':1,'Kbyte/block':1000,'Mbyte/block':1000000}[units['launch__shared_mem_per_block']],
  'l1_hit_pct':get('l1tex__t_sector_hit_rate.pct'),'l2_hit_pct':get('lts__t_sector_hit_rate.pct'),
  'top_stall_reason':top.removeprefix('smsp__average_warps_issue_stalled_').removesuffix('_per_issue_active.ratio'),
  'top_stall_ratio':stalled[top],'top_stall_metric':top,'source':str(p)})
c=sqlite3.connect(R/'qwen3_profile.sqlite')
tables={x[0] for x in c.execute("select name from sqlite_master where type='table'")}
activity=[]
for table in ['CUPTI_ACTIVITY_KIND_KERNEL','CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
 if table in tables:activity.extend((a,b,table) for a,b in c.execute(f'select start,end from {table}'))
activity.sort();backends=[];timeline=[]
for row in read(R/'nsys_stats_nvtx_gpu_proj_trace.csv'):
 if row['Name'] not in ['eager','adaptive','fused','sdpa']:continue
 start=int(row['Projected Start (ns)']);span=int(row['Projected Duration (ns)']);end=start+span
 spans=[(max(start,a),min(end,b)) for a,b,_ in activity if a<end and b>start]
 merged=[]
 for a,b in spans:
  if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
  else:merged.append((a,b))
 busy=sum(b-a for a,b in merged)
 kernels=sum(t=='CUPTI_ACTIVITY_KIND_KERNEL' and start<=a<end for a,b,t in activity)
 backends.append({'backend':row['Name'],'nvtx_cpu_ms':int(row['Orig Duration (ns)'])/1e6,
  'gpu_span_ms':span/1e6,'gpu_busy_ms':busy/1e6,'activity_gap_pct':100*(1-busy/span),
  'cuda_kernel_count':kernels,'gpu_ops_count':int(row['NumGPUOps'])})
 timeline.append((row['Name'],[(a/1e6,(b-a)/1e6) for a,b in merged]))
report={'ncu':ncu,'nsys':{'workload':'B=1, input=1024, prefill plus 7 cache decode calls per backend; one profiled run after an unlabelled captured eager priming pass, not benchmark latency','backends':backends},
 'notes':['NCU metrics use default replay/cache-control/clock-control. Profiled duration can differ from the unprofiled hot-cache benchmark.',
 'DRAM bandwidth is measured hardware traffic. It differs from logical 2*M*N*sizeof(dtype)/time effective bandwidth.',
 'top_stall_ratio retains the raw smsp average-warps-stalled per issue-active metric; it is not a percentage.',
 'NVTX GPU busy time is the union of traced kernels, memcpy and memset; activity gaps describe this process, not all processes or global hardware idle.',
 'Roofline and detailed instruction counters are retained in each full .ncu-rep. exp special-function work is not modeled as an invented ordinary FP32 FLOP count.',
 'Fused normalization includes scale, mask, softmax and cast; SDPA includes normalization within Flash Attention.']}
(R/'profiling_analysis.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False))
with (R/'ncu_summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(ncu[0]));w.writeheader();w.writerows(ncu)
with (R/'nsys_summary.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(backends[0]));w.writeheader();w.writerows(backends)
fig,axs=plt.subplots(1,2,figsize=(14,5));labels=[x['case'].replace('_','\n',1) for x in ncu];xs=np.arange(len(ncu))
axs[0].bar(xs-.18,[x['dram_peak_pct'] for x in ncu],.36,label='DRAM % peak');axs[0].bar(xs+.18,[x['sm_peak_pct'] for x in ncu],.36,label='SM % peak');axs[0].set_xticks(xs,labels,rotation=35,ha='right',fontsize=8);axs[0].set_ylabel('Measured hardware utilization (%)');axs[0].legend()
axs[1].bar(xs,[x['achieved_occupancy_pct'] for x in ncu]);axs[1].set_xticks(xs,labels,rotation=35,ha='right',fontsize=8);axs[1].set_ylabel('Achieved occupancy (%)')
fig.tight_layout();fig.savefig(F/'ncu_utilization.png',dpi=170);plt.close(fig)
fig,ax=plt.subplots(figsize=(13,3.5))
for i,(backend,segments) in enumerate(timeline):ax.broken_barh(segments,(i-.35,.7),facecolors=['#333333','#0066cc','#d47615','#1b9e77'][i])
ax.set_yticks(range(len(timeline)),[x[0] for x in timeline]);ax.set_xlabel('Captured GPU activity timeline (ms; profiled, not benchmark)');ax.grid(axis='x',alpha=.2);fig.tight_layout();fig.savefig(F/'nsys_timeline.png',dpi=170);plt.close(fig)
print(json.dumps(report,ensure_ascii=False,indent=2))
