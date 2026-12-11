#!/usr/bin/env python3
"""Build a report from measured cache experiment evidence, without rerunning it."""
from pathlib import Path
import csv
import hashlib
import io
import json
import math
import xml.etree.ElementTree as ET

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results/cache_optimization_20261206'
OUT=ROOT/'reports/缓存优化实测_2026-12-06'
OUT.mkdir(parents=True,exist_ok=True)
A=OUT/'assets';A.mkdir(exist_ok=True)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def readcsv(name):
    with (R/name).open() as f:return list(csv.DictReader(f))


quality=json.loads((R/'cache_model_validation.json').read_text())
assert quality['passed'] and quality['completed'] and quality['case_counts_complete']
assert quality['external_route_probe']['identity_matches']
probe=json.loads((R/'route_probe.json').read_text())
assert probe['passed']
op=readcsv('operator_summary.csv')
model=readcsv('model_aggregate.csv')
analysis=json.loads((R/'operator_analysis.json').read_text())


def op_row(m,n,fused,variant):
    return next(r for r in op if int(r['M'])==m and int(r['N'])==n and r['fused']==str(fused) and r['variant']==variant)


def model_row(n,backend):
    return next(r for r in model if int(r['input_length'])==n and r['backend']==backend)


counts=[]
for name in ('old_regression.xml','cache_tests.xml'):
    xml=ET.parse(R/name).getroot()
    suites=[xml] if xml.tag=='testsuite' else list(xml.iter('testsuite'))
    total=sum(int(s.get('tests',0)) for s in suites)
    assert sum(int(s.get(k,0)) for s in suites for k in ('failures','errors','skipped'))==0
    counts.append(total)
assert 'ERROR SUMMARY: 0 errors' in (R/'memcheck.log').read_text()
assert '0 hazards displayed (0 errors, 0 warnings)' in (R/'racecheck.log').read_text()

shapes=[(32,2048),(512,2048),(4096,2048),(65536,2048),(32,4096),(512,4096),(4096,4096),(131072,4096)]
fig,axs=plt.subplots(1,2,figsize=(13,4.8),sharey=True)
for ax,fused in zip(axs,[False,True]):
    x=np.arange(len(shapes));width=.36
    for offset,v,label,color in [(-width/2,'compatible_smem','S1: input cache','#6699cc'),(width/2,'compatible_smem_exp','S2: exponent cache','#008577')]:
        y=[float(op_row(m,n,fused,'compatible')['graph_gpu_us'])/float(op_row(m,n,fused,v)['graph_gpu_us']) for m,n in shapes]
        ax.bar(x+offset,y,width,label=label,color=color)
    ax.axhline(1,color='#666666',linewidth=1)
    ax.set_xticks(x,[f'{m:,}\n{n}' for m,n in shapes],fontsize=8)
    ax.set_title('Scale + mask + Softmax' if fused else 'Softmax')
    ax.set_xlabel('Rows M / Columns N');ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
axs[0].set_ylabel('Speedup vs existing compatible kernel')
axs[0].set_ylim(0,1.9);axs[1].legend(fontsize=8)
fig.suptitle('RTX 4090 / BF16 / median of 5 interleaved rounds / CUDA Graph')
fig.tight_layout();fig.savefig(A/'operator_speedups.png',dpi=170);plt.close(fig)

fig,ax=plt.subplots(figsize=(9,4.5));x=np.arange(2);width=.2
for i,(backend,label,color) in enumerate([('fused','Existing fused','#999999'),('fused_smem','S1 input cache','#6699cc'),('fused_smem_exp','S2 exponent cache','#008577'),('sdpa','PyTorch SDPA','#db8747')]):
    rs=[model_row(n,backend) for n in (2048,4096)]
    y=np.array([float(r['e2e_wall_ms_median']) for r in rs])
    lo=y-np.array([float(r['e2e_wall_ms_min']) for r in rs]);hi=np.array([float(r['e2e_wall_ms_max']) for r in rs])-y
    ax.bar(x+(i-1.5)*width,y,width,label=label,color=color,yerr=[lo,hi],capsize=3)
ax.set_xticks(x,['2048 input tokens','4096 input tokens']);ax.set_ylabel('End-to-end wall time (ms)')
ax.set_title('Qwen3-8B BF16 / batch 1 / 32 output tokens / 5 repeats')
ax.legend();ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(A/'model_latency.png',dpi=170);plt.close(fig)

ncu_text=(R/'ncu_raw.csv').read_text()
ncu=list(csv.DictReader(io.StringIO(ncu_text[ncu_text.index('"ID"'):])))
units=ncu[0];ncu=[r for r in ncu if r['ID']]
assert len(ncu)==6 and units['gpu__time_duration.sum']=='usecond'
fig,ax=plt.subplots(figsize=(8,4))
labels=['Plain S0','Plain S1','Plain S2','Fused S0','Fused S1','Fused S2']
ax.bar(labels,[float(r['gpu__time_duration.sum']) for r in ncu],color=['#999999','#6699cc','#008577']*2)
ax.set_ylabel('NCU replay duration (us)');ax.set_title('Nsight Compute export: BF16 4096 x 4096')
ax.grid(axis='y',alpha=.2);ax.set_axisbelow(True)
fig.tight_layout();fig.savefig(A/'ncu_duration.png',dpi=170);plt.close(fig)

lines=['# Softmax 缓存优化实践与精度验证','',
'日期：2026-12-06。硬件 RTX 4090；PyTorch 2.6.0+cu124；CUDA 编译工具链 12.2；本地 Qwen3-8B BF16。全部结果来自本轮真实执行。',
'','## 1. 实现与结论','',
'实现了两个显式可选的缓存内核：S1=`compatible_smem`缓存FP32输入；S2=`compatible_smem_exp`进一步以FP32指数覆盖缓存。只对BF16、N=2048/4096且既有vector_layout条件成立时启用；其他长度回退原compatible。原默认选择保持不变。',
'','两个版本都保留1024线程、每线程连续4元素的运算顺序、原max/sum归约树、expf和逐元素除法。共享内存分为独立行缓存与32个float的归约区；输出保持原strided映射，融合路径保留Scale和Mask各自的BF16舍入。',
'',f'原有{counts[0]}项回归与新增{counts[1]}项测试均通过，无跳过。四个模型候选的最终精度验收全部通过。S2相对原内核的Graph几何平均加速为普通Softmax 1.066×、融合Softmax 1.497×（各8个目标形状）。这不等于整模型加速，也不是针对所有PyTorch Softmax实现的结论。',
'','## 2. 精度测试','',
'| 检查 | 覆盖 | 结果 |','| --- | --- | --- |',
f'| 既有回归 | 通用算子、原compatible和fused | {counts[0]}通过 |',
f'| 新增精确回归 | 多seed、offset、特殊值、广播mask、边界、双stream、Graph重放 | {counts[1]}通过 |',
'| Compute Sanitizer memcheck | 完整新增230项 | 0 errors |',
'| Compute Sanitizer racecheck | 完整新增230项 | 0 errors、0 warnings |',
'| 模型prefill | 128、512、2048、4096；四个新后端 | logits最大/平均绝对误差0 |',
'| KV cache边界 | 2047→2048→2049→2050，4095→4096→4097→4098 | 每步logits与greedy token一致 |',
'| 长输入左padding | 两行有效长度1024/2048，物理长度2048，再decode至2049 | logits与greedy token一致 |',
'',
'算子参考为`x.float().softmax(-1).to(torch.bfloat16)`；特殊NaN输入检查NaN位置一致，不能据此声称NaN负载比特完全一致。模型以原始Eager为参考，额外要求本轮logits、NLL/PPL差值为0，没有放宽旧阈值。',
'','### 长上下文语言建模烟测','',
'每个长输入保留末尾64个logits，用前63个预测输入末尾63个token，两个上下文共126个标签。输入为项目已有的固定重复中文文本；这是数值回归烟测，不是标准语料困惑度或通用问答准确率。',
'','| 输入长度 | 标签数 | Eager NLL | Eager PPL | 下一token命中率 | 四候选相对Eager |','| --- | --- | --- | --- | --- | --- |']
for case in quality['prefill']:
    if case['input_length'] not in (2048,4096):continue
    t=case['eager']['teacher_forcing']
    lines.append(f"| {case['input_length']} | {t['token_count']} | {t['nll']:.8f} | {t['ppl']:.8f} | {t['top1_correct']}/{t['token_count']} ({100*t['top1_accuracy']:.2f}%) | NLL/PPL差值0、预测一致 |")
lines += ['',
'### 防止回退造成假通过','',
'最终模型验证同时记录Python请求及`_C.softmax/_C.fused_softmax`实际调用，要求数量、variant和目标长度匹配。独立物理kernel probe覆盖24例，区分两个共享内存模板及回退路径。probe绑定当前扩展.so、6个核心源码SHA256、Torch/CUDA/GPU身份，模型验证强制核对。报告还要求completed标志及预期case数量齐全。',
'','第一次模型运行已有零误差，但未充分排除Python层回退；该结果保存在`*_initial.json`，不作为最终验收依据。补齐上述证据后重新运行，最终`cache_model_validation.json`的passed、completed、case_counts_complete均为true，failures为空。',
'','## 3. 算子速度','',
'全部计时在分析工具关闭后完成；每个形状5轮，轮内随机交错S0/S1/S2/PyTorch参考。Graph设备时间与包含Python分派/分配的同步API循环时间分别保存。下表为Graph中位数；正式结果含每轮样本及min/max。',
'','| 场景 | M×N | S0原实现(μs) | S1输入缓存(μs) | S2指数缓存(μs) | S2加速 |','| --- | --- | --- | --- | --- | --- |']
for m,n in [(32,2048),(4096,2048),(65536,2048),(32,4096),(4096,4096),(131072,4096)]:
    for fused in (False,True):
        vals=[float(op_row(m,n,fused,v)['graph_gpu_us']) for v in ('compatible','compatible_smem','compatible_smem_exp')]
        lines.append(f"| {'融合' if fused else '普通'} | {m}×{n} | {vals[0]:.3f} | {vals[1]:.3f} | {vals[2]:.3f} | {vals[0]/vals[2]:.3f}× |")
lines += ['','![算子加速比](assets/operator_speedups.png)','',
'本轮PyTorch对照包含BF16→FP32→BF16转换；融合对照另包含Scale/Mask。不可把这些倍率当成相对原生BF16 `torch.softmax`或SDPA的加速。普通S1在部分形状不获益，保留全部负面样本。',
'','## 4. Qwen整模型速度','',
'同一进程、batch=1、固定生成32 token（忽略EOS），每后端预热2次、测量5次并轮换运行顺序；每次从空KV cache开始。表中为墙钟中位数。',
'','| 输入长度 | 后端 | 总耗时(ms) | 首token耗时(ms) | 有效重复 |','| --- | --- | --- | --- | --- |']
for n in (2048,4096):
    for b in ('eager','adaptive','adaptive_smem_exp','fused','fused_smem','fused_smem_exp','sdpa'):
        r=model_row(n,b)
        if r['status']!='ok':lines.append(f'| {n} | {b} | {r["status"]} | — | 0 |');continue
        lines.append(f"| {n} | {b} | {float(r['e2e_wall_ms_median']):.3f} | {float(r['ttft_wall_ms_median']):.3f} | {r['successful_repeats']} |")
for n in (2048,4096):
    b=model_row(n,'fused');c=model_row(n,'fused_smem_exp')
    e=100*(1-float(c['e2e_wall_ms_median'])/float(b['e2e_wall_ms_median']))
    t=100*(1-float(c['ttft_wall_ms_median'])/float(b['ttft_wall_ms_median']))
    lines.append(f'\n输入{n}时，S2融合版本总耗时降低{e:.2f}%，首token耗时降低{t:.2f}%。')
lines += ['','![模型耗时](assets/model_latency.png)','',
'SDPA在本轮两个长度仍更快。Eager在4096输入的性能流程中OOM，因此该格不填速度；精度流程使用use_cache=False且在case间释放缓存，4096 prefill成功。边界精度流程的4095起始KV-cache测试也成功；这些运行条件不同，不能用一项替代另一项。',
'','## 5. Nsight分析：收益来自哪里','',
'Nsight Systems记录6个带NVTX标签的代表调用，确认原内核、S1、S2各自的实际kernel。Nsight Compute对BF16 4096×4096分别采集普通与融合路径。下面是分析工具回放数据，不能混入前面的无Profiler测速。',
'','| 路径 | NCU耗时(μs) | 寄存器/线程 | 动态共享内存(KB，十进制) | 实测warp占用(%) |','| --- | --- | --- | --- | --- |']
for label,r in zip(labels,ncu):
    lines.append(f"| {label} | {float(r['gpu__time_duration.sum']):.3f} | {float(r['launch__registers_per_thread']):.0f} | {float(r['launch__shared_mem_per_block_dynamic']):.3f} | {float(r['sm__warps_active.avg.pct_of_peak_sustained_active']):.2f} |")
lines += ['','![NCU导出数据图](assets/ncu_duration.png)','',
'编译报告中四个BF16新模板均为0 spill loads/stores。S2普通路径26寄存器/线程，融合路径38；原融合42。各路径warp占用均约65%，不支持把收益归因于occupancy大幅提高。源码上S1减少重复输入处理，S2再减少重复指数求值；融合收益更大与减少Scale/Mask/地址处理相符。实际DRAM流量受L1/L2缓存影响，不能按源码三次读取直接推断带宽流量变成三分之一。',
'','本轮NCU采集的是SpeedOfLight、MemoryWorkloadAnalysis、LaunchStats、Occupancy。bank读写吞吐不等于bank conflict计数；未把前者解释成“无冲突”。三张图为真实测量数据绘图，不是Nsight原生GUI截图。',
'','## 6. 使用与复现','',
'```python','import fastsoftmax as fs',
'y = fs.softmax(x, variant="compatible_smem_exp")',
'y = fs.fused_softmax(scores, mask, scale, variant="compatible_smem_exp")','```','',
'模型使用`qwen3_attention_backend(model, "fused_smem_exp")`。完整复现命令与文件列表见同目录`复现命令.md`。不用修改site-packages，不下载模型或数据，不上传Git；进程环境由项目`scripts/env.sh`设置。',
'','## 7. 原始证据','',
'- [最终模型精度JSON](../../results/cache_optimization_20261206/cache_model_validation.json)',
'- [算子逐轮样本](../../results/cache_optimization_20261206/operator_samples.json)',
'- [算子统计CSV](../../results/cache_optimization_20261206/operator_summary.csv)',
'- [模型统计CSV](../../results/cache_optimization_20261206/model_aggregate.csv)',
'- [物理kernel路由和构建身份](../../results/cache_optimization_20261206/route_probe.json)',
'- [NCU原始CSV](../../results/cache_optimization_20261206/ncu_raw.csv)',
'- [NSYS kernel统计](../../results/cache_optimization_20261206/nsys_stats_cuda_gpu_kern_sum.csv)',
'','同目录交付包保留源码、日志、Nsight原始报告和SHA256清单；历史实验与初次验证证据不覆盖。']
(OUT/'实验报告.md').write_text('\n'.join(lines)+'\n')
print(json.dumps({'report':str(OUT/'实验报告.md'),'tests':sum(counts),'quality_passed':True,'figures':3},ensure_ascii=False))
