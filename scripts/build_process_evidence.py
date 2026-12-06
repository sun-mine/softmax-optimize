#!/usr/bin/env python3
"""Create traceable figures and browser captures of Nsight CLI exports."""
import base64,csv,hashlib,html,json,os,sqlite3,subprocess
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/课程实验过程'; E=OUT/'evidence'; A=OUT/'assets'
RT=ROOT/'.runtime/documentation_process'
for d in [OUT,E,A,RT]: d.mkdir(exist_ok=True,parents=True)
def rows(p): return list(csv.DictReader(Path(p).open()))
def savej(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2))
font=FontProperties(fname='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc')
plt.rcParams.update({'font.family':font.get_name(),'axes.unicode_minus':False,'font.size':11,'figure.dpi':160})
colors={'eager':'#555555','adaptive':'#2367a3','fused':'#c46c20','sdpa':'#23816d'}
c=sqlite3.connect('file:'+str(E/'qwen3_v2_profile.sqlite')+'?mode=ro',uri=True)
names=dict(c.execute('select id,value from StringIds'))
k=[dict(start=a,end=b,stream=s,name=names[n],corr=cor) for a,b,s,n,cor in c.execute('select start,end,streamId,demangledName,correlationId from CUPTI_ACTIVITY_KIND_KERNEL order by start')]
activity=[(x['start'],x['end']) for x in k]
for t in ['CUPTI_ACTIVITY_KIND_MEMCPY','CUPTI_ACTIVITY_KIND_MEMSET']:
 activity+=list(c.execute('select start,end from '+t))
activity.sort()
def merge(seq):
 m=[]
 for a,b in sorted(seq):
  if m and a<=m[-1][1]: m[-1]=(m[-1][0],max(b,m[-1][1]))
  else:m.append((a,b))
 return m
ranges=[r for r in rows(E/'v2_stats_nvtx_gpu_proj_trace.csv') if r['Name'] in colors]
summary=[]; selected={}
for r in ranges:
 a=int(r['Projected Start (ns)']); z=a+int(r['Projected Duration (ns)'])
 intervals=merge([(max(a,x),min(z,y)) for x,y in activity if x<z and y>a])
 sel=[x for x in k if a<=x['start']<z];selected[r['Name']]=sel
 norm=[x for x in sel if 'softmax' in x['name'].lower() or 'compatible_' in x['name']]
 summary.append({'backend':r['Name'],'gpu_span_ms':(z-a)/1e6,'gpu_busy_ms':sum(y-x for x,y in intervals)/1e6,'activity_gap_pct':100*(1-sum(y-x for x,y in intervals)/(z-a)),'cuda_kernel_count':len(sel),'gpu_ops_count':int(r['NumGPUOps']),'normalization_kernel_count':len(norm),'normalization_kernel_ms':sum(x['end']-x['start'] for x in norm)/1e6,'normalization_names':sorted(set(x['name'] for x in norm))})
savej(E/'nsys_v2_analysis.json',{'source':'qwen3_v2_profile.sqlite','source_commit':'2914d7b7a9b621577e4b954ebc70b1d57bbe69c5','workload':'B=1 input=1024 prefill +7 cached decode calls; one instrumented run per backend; priming range excluded','backends':summary})
with (E/'nsys_v2_summary.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=[x for x in summary[0] if x!='normalization_names']);w.writeheader();w.writerows([{k:v for k,v in s.items() if k!='normalization_names'} for s in summary])
# Relative activity timeline, retaining actual event start/end intervals.
fig,ax=plt.subplots(figsize=(11,3.7))
for i,r in enumerate(ranges):
 a=int(r['Projected Start (ns)']); z=a+int(r['Projected Duration (ns)'])
 spans=merge([(max(a,x),min(z,y)) for x,y in activity if x<z and y>a])
 ax.broken_barh([((x-a)/1e6,(y-x)/1e6) for x,y in spans],(i-.28,.56),facecolors=colors[r['Name']])
 s=summary[i];ax.text(s['gpu_span_ms']+2,i,f"{s['cuda_kernel_count']} kernels",va='center',fontsize=9)
ax.set_yticks(range(4),list(colors));ax.invert_yaxis();ax.set_xlim(0,350);ax.set_xlabel('各 NVTX 区间起点对齐后的时间  ms')
ax.set_title('v2 Nsight Systems 事件重绘  各后端独立运行');ax.grid(axis='x',alpha=.2)
fig.tight_layout();fig.savefig(A/'nsys_v2_timeline.png');plt.close(fig)
# Zoom around the first QK -> normalization -> PV interval, same semantic bounds.
fig,axs=plt.subplots(3,1,figsize=(11,5.3))
zoom={}
for ax,be in zip(axs,['eager','adaptive','fused']):
 ks=selected[be];idx=next(i for i,x in enumerate(ks) if 'softmax' in x['name'].lower() or 'compatible_' in x['name'])
 first=max(i for i in range(idx) if 'gemm' in ks[i]['name'].lower())
 last=next(i for i in range(idx+1,len(ks)) if 'cutlass' in ks[i]['name'].lower() or 'gemm' in ks[i]['name'].lower())
 zsel=ks[first:last+1];lo=zsel[0]['start'];zoom[be]=zsel
 labels={'eager':['QK','Scale','Mask','FP32 cast','Softmax','BF16 cast','PV'],'adaptive':['QK','Scale','Mask','Softmax','PV'],'fused':['QK','Fused','PV']}[be]
 assert len(labels)==len(zsel),(be,len(zsel))
 for x,label in zip(zsel,labels):
  is_norm=label in ['Softmax','Fused'];start=(x['start']-lo)/1e3;dur=(x['end']-x['start'])/1e3
  ax.broken_barh([(start,dur)],(.22,.45),facecolors='#c46c20' if is_norm else '#2367a3',edgecolors='white',linewidth=.7)
  ax.text(start+dur/2,.445,label+'\n'+str(round(dur,1)),ha='center',va='center',color='white',fontsize=8)
 ax.set_xlim(0,1250);ax.set_ylim(0,1);ax.set_yticks([])
 ax.set_title(be+'  首次 Prefill Attention  QK 至 PV  数字为单个 kernel 时长 μs',loc='left',fontsize=10)
 ax.set_xlabel('窗口起点对齐后的时间  μs');ax.grid(axis='x',alpha=.2)
fig.tight_layout();fig.savefig(A/'nsys_v2_zoom.png');plt.close(fig);savej(E/'nsys_v2_zoom_events.json',zoom)
# CLI excerpt screenshots: actual Chrome capture, explicitly no imitation of Nsight GUI.
chrome_env=os.environ.copy()
chrome_env['XDG_CONFIG_HOME']=str(RT/'config')
chrome_env['XDG_RUNTIME_DIR']=str(RT/'xdg-runtime')
Path(chrome_env['XDG_RUNTIME_DIR']).mkdir(exist_ok=True,mode=0o700)
def shot(stem,title,cmd,body,width=1500,height=900,fontsize=19):
 page=f'''<!doctype html><meta charset="utf-8"><style>body{{margin:0;padding:32px;background:white;color:#111;font:20px "Noto Sans CJK SC",sans-serif}}h1{{font-size:25px;margin:0 0 10px}}p{{font-size:16px;color:#444}}pre{{font:{fontsize}px/1.5 "DejaVu Sans Mono",monospace;white-space:pre-wrap;overflow-wrap:anywhere;margin:20px 0}}</style><h1>{html.escape(title)}</h1><p>Nsight CLI 导出文本的浏览器截屏 · 非 Nsight 图形界面 · 原文节选</p><pre>$ {html.escape(cmd)}\n\n{html.escape(body)}</pre>'''
 p=E/(stem+'.html');p.write_text(page)
 args=['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-dev-shm-usage','--no-first-run','--no-default-browser-check','--disable-breakpad','--disable-crash-reporter','--hide-scrollbars','--user-data-dir='+str(RT/'chrome'),'--disk-cache-dir='+str(RT/'chrome-cache'),f'--window-size={width},{height}','--screenshot='+str(A/(stem+'.png')),p.as_uri()]
 with (RT/(stem+'.log')).open('w') as log:subprocess.run(args,env=chrome_env,stdout=log,stderr=log,check=True)
for stem,src,title in [
 ('capture_ncu_fp32','ncu_vectorized_fp32_details.txt','Nsight Compute  FP32 4096 × 4096  Vectorized'),
 ('capture_ncu_fp16_torch','ncu_pytorch_fp16_details.txt','Nsight Compute  FP16 8192 × 1025  PyTorch'),
 ('capture_ncu_fp16_custom','ncu_vectorized_fp16_details.txt','Nsight Compute  FP16 8192 × 1025  Vectorized')]:
 ls=(E/src).read_text().splitlines()
 # The long mangled kernel name is retained in TXT; show launch summary separately in the report.
 body='\n'.join(ls[2:18])
 shot(stem,title,'ncu --import <对应 .ncu-rep> --page details',body,width=1250,height=800,fontsize=22)
api=rows(E/'v2_stats_cuda_api_sum.csv')[:6]
lines=['Time %   Total time ns    Calls    Median ns   API']
for r in api:
 lines.append(f"{r['Time (%)']:>6} {r['Total Time (ns)']:>15} {r['Num Calls']:>8} {r['Med (ns)']:>12}   {r['Name']}")
shot('capture_nsys_api','Nsight Systems  v2 CUDA API Summary  选列显示','nsys stats --report cuda_api_sum --format csv <report>','\n'.join(lines),width=1100,height=530,fontsize=22)
# Extracted original CSV columns, values unchanged; this capture is marked as an extraction.
lines=['Name      GPU start (ns)  GPU duration (ns)  CPU duration (ns)  GPU ops']
for r in rows(E/'v2_stats_nvtx_gpu_proj_trace.csv'):
 lines.append(f"{r['Name']:<9} {r['Projected Start (ns)']:>14} {r['Projected Duration (ns)']:>18} {r['Orig Duration (ns)']:>18} {r['NumGPUOps']:>8}")
shot('capture_nsys_nvtx','Nsight Systems  v2 NVTX 导出表的选列显示','nsys stats --report nvtx_gpu_proj_trace --format csv <report>','\n'.join(lines),width=1100,height=480,fontsize=21)
# Benchmark charts, all sourced directly from final recorded aggregates.
ag=rows(ROOT/'results/optimization_v2/model_aggregate.csv');lens=[128,512,2048,4096]
fig,axs=plt.subplots(1,2,figsize=(11,4.2))
for ax,key,title in [(axs[0],'e2e_wall_ms_median','端到端延迟'),(axs[1],'ttft_wall_ms_median','首 Token 延迟')]:
 for be in colors:
  vals=[]
  for le in lens:
   r=next(x for x in ag if x['backend']==be and int(x['input_length'])==le)
   vals.append(float(r[key]) if r['status']=='ok' else float('nan'))
  ax.plot(range(4),vals,'o-',label=be,color=colors[be])
 ax.set_xticks(range(4),lens);ax.set_xlabel('输入 Token 数');ax.set_ylabel('ms');ax.set_title(title);ax.grid(alpha=.2)
axs[0].legend();fig.suptitle('v2 关闭 Profiler 的正式性能测量  B=1  输出32  每配置5次中位数',fontsize=12)
fig.tight_layout();fig.savefig(A/'v2_latency.png');plt.close(fig)
print(json.dumps(summary,ensure_ascii=False,indent=2))

