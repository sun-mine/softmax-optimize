#!/usr/bin/env python3
"""Build the course process report from checked-in data and retained Nsight evidence."""
import base64,csv,html,json,re
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
O=ROOT/'reports/课程实验过程';E=O/'evidence';A=O/'assets'
def read(p):return json.loads((ROOT/p).read_text())
def csvread(p):return list(csv.DictReader((ROOT/p).open()))
analysis=read('results/analysis_summary.json')
prof=read('results/profiling_analysis.json')
ns=read('reports/课程实验过程/evidence/nsys_v2_analysis.json')['backends']
ag=csvread('results/optimization_v2/model_aggregate.csv')
kr=csvread('results/kernel_results.csv')
sw=csvread('results/thread_sweep/kernel_results.csv')
acc=read('results/optimization_v2/acceptance.json')
pages=[]
def P(t):return ('p',t)
def H(t):return ('h',t)
def C(t):return ('code',t)
def T(head,rows):return ('table',head,rows)
def F(fn,caption):return ('fig',fn,caption)
def S(t):return ('source',t)
def page(title,*blocks):pages.append((title,blocks))
def f(x,n=3):return f'{float(x):.{n}f}'
def model(be,le,k):
 r=next(x for x in ag if x['backend']==be and int(x['input_length'])==le)
 return f(r[k]) if r['status']=='ok' else 'OOM'
page('Softmax 算子优化与 Qwen3 推理实验过程',
 P('高性能计算课程实验项目文档  |  2026年12月6日'),
 P('本实验从一个线程处理一行的 CUDA Softmax 出发，比较 Block 归约、Warp Shuffle、向量化访存、Online Softmax 和离线自适应调度，再把归一化与 Scale、Mask 融合到 Qwen3 Attention 中。本文件解释每一步改了什么、如何判断哪里慢，以及哪些结论有实测证据。'),
 H('实验结论'),
 P('优化收益取决于形状和测量范围。v1 算子测试中，315 个独立验证形状有149个快于 PyTorch，CUDA Graph 设备时间加速比几何均值为1.032倍，最佳为3.709倍；普通 Python API 的加速比中位数仅0.524倍。不能据此宣称全面超过 PyTorch。'),
 P('v2 对齐了当前 PyTorch 的 BF16 归一化算术顺序，修复了已测长上下文的数值失败。559项算子测试通过；指定长度、缓存解码和左 Padding 场景记录的最终 logits 差异为0。B=1、输入2048、输出32时，Fused端到端约为Eager的1.10倍速度，仍慢于SDPA。'),
 H('如何阅读本文件'),
 T(['部分','重点'],[['第2至7页','基线口径、各 CUDA 变体、调度与融合'],['第8至11页','Nsight Systems 采集、时间线和 kernel 启动分析'],['第12至15页','Nsight Compute 指标、优势与劣势形状'],['第16至19页','数值失败定位、v2修复、正确性和模型性能'],['第20至23页','复现命令、GUI查看方法、证据索引与后续方向']]),
 P('所有新增文档、图片、工具导出和脚本均保存在服务器项目内。本次未修改算子实现或模型权重，未上传 GitHub。'),
 S('项目 /home/shipl/data/llm/softmax_op；实现快照 2914d7b7a9b621577e4b954ebc70b1d57bbe69c5。旧版实验报告及PPT保留，本文覆盖过程与最新证据。'))
page('实验环境与证据边界',
 T(['项目','实际配置'],[['系统与GPU','Ubuntu 24.04.4 LTS；RTX 4090 24GB；计算能力8.9'],['Python与框架','Python 3.10.16；PyTorch 2.6.0+cu124；Transformers 4.52.3'],['编译与分析工具','nvcc 12.2.91；Nsight Compute 2023.2.0；Nsight Systems 2023.2.3'],['模型','现有 Qwen3-8B 后训练检查点，并非 Qwen3-8B-Base'],['模型结构','36层；32个Q头；8个KV头；head_dim=128；BF16'],['权重位置','/home/shipl/data/llm/Qwen-suggestion/Qwen3-8B']]),
 P('CUDA编译器12.2、PyTorch携带的CUDA运行时12.4和nvidia-smi显示的驱动支持版本是不同概念，报告分别记录，不能混写为同一个“CUDA版本”。'),
 H('三组证据分别使用'),
 T(['证据组','用途与边界'],[['v1历史结果','顶层results、6份NCU报告、旧NSYS报告。解释通用算子变体和早期模型表现。'],['v2验收与性能','results/optimization_v2。精确回归和新模型性能；未重跑全部v1形状矩阵。'],['本次补采v2时间线','本目录evidence/qwen3_v2_profile.nsys-rep。用于当前调用链和启动数诊断，不替代正式基准。']]),
 P('本文按实验逻辑重建优化过程。v1的多个变体在同一初始实现提交中交付，没有每个小版本的独立提交时间线。因此“第几步”表示设计与验证顺序，不伪造每天的开发日志，也不声称每个方案都由某一次Nsight截图单独触发。'),
 S('环境 results/environment_full.json；模型身份与文件信息见environment_full.json的model_identity、model_config及manifest字段；本次系统版本读取/etc/os-release。环境脚本 scripts/env.sh 只作用于当前shell及子进程。'))
page('先建立可比较的性能基线',
 P('Softmax对每行先减去最大值，再计算指数、求和并归一化。减最大值保持数学结果不变，同时避免大正数的指数溢出；FP16/BF16输入在内部用FP32累积。'),
 C('m = max(x)\ny[i] = exp(x[i] - m) / sum(exp(x[j] - m))'),
 H('为什么记录两种时间'),
 P('CUDA调用是异步的，Python函数返回不代表GPU已经完成。基准把CUDA Graph设备时间与同步Python API时间分别记录：前者降低主机发射间隔的影响，后者保留实际API路径的分派、检查和输出分配成本。不能只选较好看的一个口径。'),
 T(['测量','本项目实现'],[['算子主矩阵','预热100次；1000次计量；5组CUDA Graph设备时间取中位数；另记API时间'],['线程数扫描','预热10次；100次计量；仅在该扫描文件内部比较'],['v2模型基准','每配置预热2次、正式5次；B=1，输入128/512/2048/4096，输出32'],['公平性','相同权重、输入、精度和输出长度；OOM明确保留；Profiler关闭后计时']]),
 P('融合方案必须与完整 Scale + Mask + FP32 Softmax + BF16 Cast 比较。把融合操作与一个独立 torch.softmax 的耗时直接相比，无法说明融合是否有效。'),
 P('有效带宽定义为 2 × M × N × sizeof(dtype) / 时间。这里分子是逻辑输入读一次、输出写一次，不是实际DRAM流量；三遍扫描、缓存命中及中间张量都会改变真实硬件流量。'),
 S('实现 benchmarks/common.py:6-27；benchmarks/benchmark_softmax.py:18-55。实际形状与精度以CSV为准，未按最初建议预设必须达到1.5或2倍。'))
page('从串行行计算到并行归约',
 H('第一步 Naive 建立自研参照'),
 P('naive_softmax_kernel让每个线程负责一整行。线程先扫描最大值，再扫描指数和，最后扫描并写输出。这使正确性容易核对，但列数增加时，行内工作仍由一个线程串行完成。'),
 H('第二步 Block 让一行的列并行处理'),
 P('block_softmax_kernel改为一个block负责一行。每个线程按threadIdx.x起步、按blockDim.x跨列取值，先计算自己的局部最大值，再通过共享内存树归约得到全行最大值；分母求和使用同样结构。'),
 C('// 工作划分示意，完整实现见 csrc/kernels.cu\nfor (int col = threadIdx.x; col < cols; col += blockDim.x) {\n    local_max = max(local_max, float(x[row * cols + col]));\n}\nrow_max = block_max(local_max);\n// 分布式计算 exp / sum，然后归一化输出'),
 P('这一步优化的是行内并行度，代价是共享内存访问和多次block同步。长行可能受益，短行可能只增加归约成本。Block版本仍有多遍读输入，不能把它描述成“数据只从显存读一次”。'),
 H('用工具验证什么'),
 P('Nsight Systems先确认相关kernel是否在真实模型热点里；Nsight Compute再看Launch Statistics里的block/grid、Occupancy里的活跃warp，以及Scheduler和Warp State是否出现大量同步或访存等待。最后以关闭Profiler的同形状耗时决定是否采用。'),
 S('源码 csrc/kernels.cu:72-159；naive启动固定256线程，见:533-539。共享内存树归约与warp归约是不同设计，不是只修改一个编译参数。'))
page('Warp Shuffle 与向量化访存',
 H('第三步 Warp 减少短行归约开销'),
 P('warp_softmax_kernel用一个warp处理一行，数据驻留寄存器，以shuffle完成归约，减少共享内存和block级同步。一个block处理多行，提高短行的并行工作量。'),
 P('实际边界很重要：N大于1024时，通用warp入口回退到block；N不大于1024时，有效线程数上限是256。请求512或1024线程，不代表warp内核实际获得同等规模的线程扩展。寄存器数组和指数计算仍有成本。'),
 H('第四步 Vectorized 降低部分访存指令开销'),
 P('FP32使用float4，FP16/BF16使用二元素向量。代码处理不对齐前缀、向量主体与尾部；输入和输出的对齐条件不兼容时，binding回退到block，以保证正确性。向量化没有改变Softmax必须归约的数学依赖。'),
 P('这个版本仍进行三遍扫描及block归约，也增加了打包、边界分支和重复加载。因此“vectorized”是实现方式，不是所有形状都更快的保证。'),
 T(['v1 BF16同形状比较','Block μs','Vectorized μs','观察'],[['M=512 N=4096','7.511','6.339','Vectorized低约15.61%'],['M=4096 N=4096','44.916','66.719','Vectorized高约48.54%']]),
 P('上表来自同一主矩阵。它说明行数、工作集和缓存行为会改变最优选择；它本身不能证明差异只由“向量化”一个因素造成，还需要计数器或控制变量实验。'),
 S('源码 csrc/kernels.cu:161-332、489-519；csrc/bindings.cpp:75-82。数据 results/kernel_results.csv，第1836/1841及2048/2052行。'))
page('Online 与线程配置如何取舍',
 H('第五步 Online 减少一次输入遍历'),
 P('Online Softmax把最大值和分母联合更新。看到新值x时，用新最大值m_new重新缩放旧分母，再加入当前指数项；多个线程的状态也可合并。输出时仍需再次遍历。'),
 C('m_new = max(m, x)\nd_new = d * exp(m - m_new) + exp(x - m_new)'),
 P('节省一遍输入读取，换来状态更新和合并时更多指数运算、两份共享数组与同步。是否值得取决于访存和计算哪个更紧张。不能仅按扫描次数判断速度。'),
 H('线程数通过扫描选择'),
 T(['Block线程数','32','64','128','256','512','1024'],[['BF16 512×4096 μs']+[f(next(r['gpu_us'] for r in sw if r['dtype']=='bfloat16' and r['M']=='512' and r['N']=='4096' and r['variant']=='block' and r['block_size']==str(b))) for b in [32,64,128,256,512,1024]]]),
 P('该形状在扫描中256线程最好。32线程的行内并行不足；继续增到1024也变慢。具体资源瓶颈还需配合NCU验证，不能只凭这张表断言寄存器溢出或同步就是唯一原因。'),
 H('第六步 Adaptive 把选择离线完成'),
 P('通用adaptive并不是新CUDA内核。离线benchmark在五种候选中选择最小设备耗时，保存查找表；运行时按dtype与M、N查表，失败后尝试dtype与N，再用启发式fallback。验证用独立随机种子。运行时不在线搜索或学习。'),
 P('调度表只在被测环境和候选集合内有意义。Python分派本身也有成本，所以必须保留API时间。v2模型中标作adaptive的后端实际改走compatible，通用adaptive查表逻辑没有被替换。'),
 S('源码 csrc/kernels.cu:334-414；fastsoftmax/_dispatch.py:148-164。扫描 results/thread_sweep/kernel_results.csv；该扫描与主矩阵预热/重复数不同，不跨文件拼接速度结论。'))
page('模型集成究竟融合了哪里',
 P('Qwen3 Eager Attention先计算QK转置矩阵乘，再Scale、Mask、FP32 Softmax、转回BF16，最后乘V。优化入口保持GQA、掩码广播、KV Cache和输出结构。通过独立后端上下文接入，没有修改安装环境中的Transformers源码。'),
 C('Eager\nQK matmul → scale → mask → FP32 cast\n          → softmax → BF16 cast → PV matmul\n\n模型 Adaptive v2\nQK matmul → scale → mask → compatible softmax → PV matmul\n\n模型 Fused v2\nQK matmul → compatible(scale + mask + softmax) → PV matmul'),
 P('仅替换归一化可消除物化的FP32输入和输出转换；融合版本进一步合并Scale和Mask，减少中间张量读写和kernel启动。QK与PV矩阵乘仍独立存在，attention scores仍然物化，因此这不是完整FlashAttention实现。'),
 P('fused_value保留原Eager中的BF16中间舍入：先scale后转换回BF16，再加mask后转换回BF16，最后以FP32归一化。把所有操作一直保留为FP32会得到数学上接近、但舍入路径不同的结果。'),
 P('模型后端在训练、非CUDA、非BF16、启用梯度且输入需要梯度、mask类型不匹配时回退Eager。并非所有不支持条件都会自动回退：某些非法mask布局会由binding报错。实际是否执行自研内核通过调用计数和profiler核对，不能只看后端名称。'),
 S('源码 models/qwen3.py:116-135；csrc/kernels.cu:416-433、579-580；当前公共fused走compatible，旧fused内核保留作历史实现。'))
page('先用 Nsight Systems 找系统热点',
 H('采集控制'),
 P('模型加载、权重拷贝和首轮初始化会淹没稳态推理。trace_model.py先预热四个后端，cudaProfilerStart之后再做一次无标签Eager priming，然后以NVTX标出四个后端，完成后cudaProfilerStop。分析时排除无标签区间。'),
 C('source scripts/env.sh\nnsys profile --trace=cuda,nvtx,osrt \\\n  --sample=none --cpuctxsw=none \\\n  --capture-range=cudaProfilerApi --capture-range-end=stop \\\n  -o <项目内新路径> \\\n  python profiling/trace_model.py \\\n  --input-length 1024 --decode-tokens 8'),
 P('此负载是B=1、1024 Token Prefill，随后7次带KV Cache的Decode前向。不是8次额外Decode，也不是输出32的正式性能矩阵。每后端只有一次带工具采集的运行。'),
 H('按这个顺序看时间线'),
 P('先选NVTX区间确定比较范围，再看GPU stream上的kernel是否连续；用Correlation ID关联CPU CUDA API和GPU kernel，区分主机发射时间与GPU执行时间。若GPU空档同时没有新launch，优先检查主机供给、同步和已有NVTX/OSRT；若launch已经发出，要检查排队、前序工作与流依赖。'),
 P('本次关闭CPU采样与线程上下文切换，降低采集开销，但也无法仅凭此报告定位某个Python函数或线程被抢占。时间线空档只能作为进一步检查的入口。'),
 S('脚本 profiling/trace_model.py、profiling/profile_model.sh；新原始报告 evidence/qwen3_v2_profile.nsys-rep；工具定义见文末R1。'))
page('Nsight Systems 的范围与时间线证据',
 F('capture_nsys_nvtx.png','图1 由nsys导出的原始CSV选取5列后截屏，数值未改。None行为采集后的priming，不计入四组对照。'),
 F('nsys_v2_timeline.png','图2 根据SQLite原始事件起止时间重绘，四组起点分别对齐。不是Nsight GUI截图；横向长度是带工具的GPU投影跨度。'),
 T(['后端','kernel数','GPU跨度 ms','活动间隙 %'],[[r['backend'],r['cuda_kernel_count'],f(r['gpu_span_ms']),f(r['activity_gap_pct'],2)] for r in ns]),
 P('GPU busy按kernel、memcpy和memset区间的并集计算，避免重叠重复计时。活动间隙只描述该进程的已采集GPU活动，不代表整张卡全局空闲；也不能直接归因于CPU。'),
 S('原始CSV evidence/v2_stats_nvtx_gpu_proj_trace.csv；计算 evidence/nsys_v2_analysis.json；重绘脚本 scripts/build_process_evidence.py。'))
page('从时间线确认融合消除了什么',
 F('nsys_v2_zoom.png','图3 原始v2时间线首个Prefill Attention的QK至PV邻域。横轴同尺度；橙色是归一化，蓝色是相邻操作；不同后端各自窗口起点对齐。'),
 P('Eager中可见Scale、Mask、FP32 Cast、Softmax、BF16 Cast五个归一化相关kernel。Adaptive v2保留Scale与Mask，转换在compatible内部完成；Fused v2把这五步归并为一个kernel。QK和PV仍然在两侧。'),
 T(['对照','kernel变化','与模型结构核对'],[['Eager → Adaptive v2','18634 → 18058，少576','36层 × 8次前向 × 2个Cast'],['Adaptive v2 → Fused v2','18058 → 17482，再少576','36层 × 8次前向 × Scale及Mask'],['Eager → Fused v2','共少1152，约6.18%','每次Attention少4个kernel']]),
 P('这是“结构改变”与“trace观测”相互印证。单个Fused kernel包含更多工作，不能只把它的时间与纯Softmax kernel比较。融合收益应看完整归一化区间，再看整个推理任务。图3只展示一次调用，不把该调用的比值当作正式加速比。'),
 S('evidence/nsys_v2_zoom_events.json保留所画事件的完整kernel名称、起止时间和Correlation ID。'))
page('为什么启动统计不是端到端瓶颈证明',
 F('capture_nsys_api.png','图4 Nsight Systems v2 CUDA API Summary导出CSV的前6行选列截屏，数值未改。采集包含priming和四个后端，百分比来自完整API表。'),
 P('cudaLaunchKernel在这张API表中占81.9%，不表示模型81.9%的端到端时间都花在launch。API可以与GPU执行重叠，整段采集还包含priming；它支持“调用次数多、需要检查发射路径”，不能直接给出理论加速上限。'),
 H('先量清楚优化对象占多少'),
 P('v1 PyTorch Profiler按物理CUDA事件统计：1024 Token Prefill的Eager Softmax占kernel自时间之和约7.48%；Decode阶段约0.70%。这些是kernel累计时间占比，不是wall time占比。SDPA内部包含归一化，单独Softmax事件为0不代表没有计算Softmax。'),
 P('Amdahl公式 S_total = 1 / ((1-P) + P/S)。只有P采用与目标总时间一致的可加成本分解时，才可作为端到端上限。把7.48%代入，仅能作kernel累计时间域的示意：Softmax无限快时约1.081倍，不能作为模型端到端实证。'),
 P('本次v2投影区间的进程活动间隙约4%至6%。已有证据更直接支持减少中间转换与访存，而不是宣称“大部分时间是CPU空等”。'),
 S('v1占比 results/profile_prefill/summary.json、results/profile_decode/summary.json；新API表 evidence/v2_stats_cuda_api_sum.csv；定义R1。'))
page('再用 Nsight Compute 解释单个内核',
 P('Nsight Compute采集硬件计数器，适合解释某个具体kernel为什么慢。先选形状、精度和实现，跳过初次匹配调用，只采一个代表调用；先完成无工具基准，再采计数器。'),
 C('PROFILE_OUTPUT=results/ncu/<新报告名> \\\n  bash profiling/profile_kernel.sh \\\n  --variant vectorized --dtype float32 \\\n  --rows 4096 --cols 4096\n\nncu --import <报告.ncu-rep> --page details\nncu --import <报告.ncu-rep> --page raw --csv > <指标.csv>'),
 P('封装脚本使用 --set full、--launch-skip 1、--launch-count 1和匹配Softmax的kernel名称过滤。原始采集硬件计数器曾需要管理员权限；导入已有报告不需要重新跑GPU工作。复现时使用新输出名，避免覆盖历史报告。'),
 T(['先看什么','回答什么问题'],[['Speed Of Light','计算或内存哪个单元接近峰值；Memory高时继续拆L1/L2/DRAM'],['Memory Workload Analysis','真实DRAM字节与吞吐；L1/L2命中、sectors/request、合并访问'],['Launch与Occupancy','block/grid、寄存器、共享内存是否限制活跃warp'],['Scheduler与Warp State','能否持续发射；等待来源与吞吐是否一致'],['Source与Roofline','必要时定位指令；不要把exp随意换算成普通FP32 FLOP']]),
 P('full集合需要多pass replay，默认缓存控制和时钟控制改变执行环境，甚至序列化launch。因此报告中的Duration用于解释该次profile；最终性能以关闭Profiler的重复测量为准。'),
 S('原始6份报告 results/ncu/*.ncu-rep；实际选型 profiling/collect_ncu.sh；指标含义R2至R4。'))
page('FP32 大矩阵已经接近显存带宽上限',
 F('capture_ncu_fp32.png','图5 v1 Vectorized FP32 4096×4096的Nsight Compute CLI Speed Of Light输出截屏。原始报告未重新采集。'),
 T(['实现','NCU时长 μs','DRAM峰值 %','SM峰值 %','Occupancy %'],[[r['case'].split('_')[0],f(r['duration_us'],2),f(r['dram_peak_pct'],2),f(r['sm_peak_pct'],2),f(r['achieved_occupancy_pct'],2)] for r in prof['ncu'] if 'float32' in r['case']]),
 P('Vectorized的DRAM吞吐约896.22 GB/s，达到工具估计峰值的93.11%，SM吞吐仅26.43%。这支持“此形状主要受DRAM吞吐约束”的判断。它已接近PyTorch的profile时长，继续增加线程或只减少普通算术指令，很难获得成倍收益。'),
 P('Block的occupancy高于PyTorch却更慢，直接说明occupancy不是越高越好。Online的123.04 μs也没有超过Block的118.88 μs；减少扫描次数可能被额外指数和合并成本抵消，具体归因仍需进一步控制变量实验。'),
 S('results/ncu_summary.csv及对应原始CSV；表中全部为NCU profile Duration，不与正式Graph时间混算加速比。'))
page('FP16 不规则长度暴露另一类机会',
 F('capture_ncu_fp16_torch.png','图6 v1 PyTorch FP16 8192×1025的Nsight Compute CLI输出截屏。'),
 T(['指标','PyTorch','Vectorized'],[['NCU时长 μs','148.832','43.168'],['DRAM峰值 %','11.50','40.47'],['SM峰值 %','42.64','65.87'],['Occupancy %','63.01','91.21'],['每线程寄存器','39','27'],['L2命中率 %','54.58','54.68']]),
 P('这里PyTorch的DRAM吞吐很低，不像上一页已接近DRAM上限。自研实现同时表现为更短的profile时长、更高的SM利用和更低的寄存器数。它说明该形状存在实现与资源配置上的优化空间。'),
 P('1025列越过短行边界，并包含非规则尾部。代码与kernel名称显示两者采用不同实现，但没有一项单独消融能证明“全部收益仅来自向量化”或“仅由寄存器降低导致”。这些指标共同支持解释，需要保留因果上的限度。'),
 S('results/ncu/pytorch_float16_8192_1025.ncu-rep与vectorized_float16_8192_1025.ncu-rep；原始CSV及details导出均保留。'))
page('把计数器解释与正式收益接起来',
 F('capture_ncu_fp16_custom.png','图7 同一FP16形状的自研Vectorized输出截屏。可与图6核对Duration和各单元吞吐。'),
 P('正式关闭Profiler的独立验证中，该形状的Adaptive选中了Vectorized/256：PyTorch为123.017 μs，Adaptive为33.167 μs，速度为3.709倍。NCU中148.832/43.168约3.45倍属于另一种缓存、时钟与replay条件，不应拿二者交叉计算。'),
 P('该形状的逻辑有效带宽约1012.68 GB/s，而NCU测得自研DRAM流量吞吐约389.11 GB/s。这不矛盾：有效带宽按逻辑输入输出字节计算，NCU测的是profile条件下经过DRAM接口的实际流量，两者也来自不同测量过程。'),
 P('最大stall项只能作为线索。当前分析保存的smsp__average_warps_issue_stalled_*_per_issue_active.ratio是比值，并非百分比；不能把28.96直接写成“28.96%的时间”。只有调度器不能持续发射时，才结合相关指令、访存吞吐和其他计数器继续追查。'),
 P('本实验没有通过Roofline图证明一个精确的算术强度上限。原始报告保留Roofline和指令计数，exp的特殊函数工作不能凭空当作普通乘加次数。'),
 S('正式收益 results/analysis_summary.json；计数器 results/profiling_analysis.json。NCU默认缓存控制、replay与指标口径见R2至R4。'))
page('首轮数值失败如何定位',
 P('v1算子容差测试通过，并不自动保证36层模型的最终logits通过。模型使用固定阈值：max_abs不超过0.25，mean_abs不超过0.015；NLL与困惑度另有标准。长上下文的实际结果曾失败，因此没有把性能数据直接等同于“可替代原模型”。'),
 T(['2048 Token Prefill','最大绝对误差','平均绝对误差'],[['v1 Adaptive','0.375','约0.04857'],['v1 Fused','0.453125','约0.08830'],['冻结验收上限','0.25','0.015']]),
 H('先隔离局部算术差异'),
 P('diagnose_numerics.py采用shadow方法：在同一份Eager激活上同时计算自研概率，记录局部差异，但把Eager输出送入下一层。这样可以避免前一层不同输出污染当前层比较，检查差异是否已经出现在归一化本身。'),
 P('浮点加法不满足结合律。即使都用FP32累积，线程内分组、warp归约树、除法与倒数相乘、指数实现及BF16中间舍入不同，都可能改变最后一个BF16舍入结果。多层传播可能扩大差异；长上下文也可能触发不同内核分支，但不能简单说“长度越长误差必然越大”。'),
 H('区分性能分析与正确性诊断'),
 P('Nsight帮助确认实际执行了哪个kernel、做了哪些转换；它不会直接证明数值等价。误差来源还需要源码核对、相同输入比较和模型回归。因此本实验用两条证据链共同定位，而不是靠一张性能截图解释全部数值问题。'),
 S('results/model_long_context.json；results/numerical_diagnostics.json；profiling/diagnose_numerics.py。旧失败记录保持原样。'))
page('v2 对齐归约顺序而不是放宽阈值',
 H('明确要匹配的参考路径'),
 P('PyTorch 2.6中，BF16输入指定dtype=float32时，先转换成FP32，再进行FP32 Softmax，最后转回BF16。Half专用的half_to_float路径不能直接套用于BF16。v2在寄存器中转换，避免物化大FP32中间张量，同时对齐参考算术分组。'),
 T(['输入长度','v2具体改动'],[['N不超过1024','固定128线程；每block四个warp；warp XOR归约；缓存指数后归一化'],['N超过1024','固定1024线程；FP32四元素分组；warp内和warp间两级归约'],['对齐与尾部','区分共享内存布局分支与通用尾部路径；模拟FP32参考分配的行对齐'],['融合输入','保留Scale后、Mask后的BF16舍入，再进入相同归一化过程']]),
 P('第一次compatible尝试仍在2048 Token失败，最大误差约0.2891、均值约0.04987。发现连续四项的分组与参考Smem分支仍不一致后修正；最终预设场景通过。attempt1文件保留这次失败，避免把优化写成一次成功的直线过程。'),
 P('模型adaptive标签现在明确映射compatible；普通fastsoftmax.softmax的adaptive仍使用旧离线调度。精确布局会忽略用户请求的block_size，API文档和metadata已说明。此处优先保证已定验收下的数值一致性，再测量性能。'),
 P('这只是在RTX4090、当前PyTorch/CUDA编译配置与BF16已测输入上的结论。升级框架、换GPU或改变精度后必须重跑精确回归，不能把逐位相等扩展为任意平台保证。'),
 S('csrc/compatible.cuh；results/optimization_v2/attempt1_model_long_context.json；模型最终记录model_long_context_fixed.json；参考源码R5、R6。'))
page('正确性与真实调用路径的验收',
 T(['验证项','最终结果','覆盖边界'],[['算子测试','559项通过','原有353项，加206项精确归一化回归'],['精确输入矩阵','17种长度与4种存储偏移','随机/因果输入；非规则长度；Mask边界'],['GPU生命周期','非默认stream及Graph回放通过','Graph回放更换输入并检查输出实际回写'],['Compute Sanitizer','0错误；0 race hazard','205项数值/stream用例；Graph额外用例单独验证'],['模型Prefill','128/512/2048/4096已测误差0','两个自研后端最终logits最大/平均绝对差均0'],['模型缓存与Padding','已测误差0','128 Token后16步强制解码；左Padding后8步解码'],['短样本回归','通过既定阈值','logits、NLL、PPL与缓存回归']]),
 P('精确比较参考是 x.float().softmax(-1).to(x.dtype)，不是任意其他Softmax实现。全-inf行以匹配NaN语义处理；全最小有限值掩码与全-inf在数值语义上也要区分。'),
 H('防止回退造成假通过'),
 P('route_verification.json记录compatible_block_kernel，且所测调用中没有aten::softmax或aten::_softmax回退。本次新NSYS中，Adaptive/Fused各有288次compatible归一化kernel，与36层 × 8次前向相符；这是自研路径真实生效的另一项证据。'),
 P('测试日志和零误差只说明已覆盖样本通过，不能替代全部真实文本的质量评估。正式报告保留这一覆盖边界，也保留原失败记录。'),
 S('results/optimization_v2/acceptance.json、kernel_tests_final.log、kernel_tests.xml、memcheck.log、racecheck.log、route_verification.json。'))
page('模型性能回到无工具测量',
 F('v2_latency.png','图8 v2正式测量。B=1，输出32，每配置5次中位数；Eager在4096输入OOM，曲线保留缺失。'),
 T(['输入Token','Eager ms','Adaptive v2 ms','Fused v2 ms','SDPA ms'],[[le]+[model(be,le,'e2e_wall_ms_median') for be in ['eager','adaptive','fused','sdpa']]for le in [128,512,2048,4096]]),
 P('2048输入：Eager 1069.857 ms，Fused 972.669 ms，加速约1.100倍，延迟下降约9.08%。SDPA为915.997 ms，仍更快。4096输入时Fused 1491.908 ms，SDPA 1272.975 ms；Eager OOM，不计算相对Eager的加速比。'),
 P('短输入的差距只有几个毫秒，不能把约1%的描述性差异解释成稳定显著优势。本轮只有小矩阵、每配置5次，没有置信区间，也不是v1与v2直接配对实验。'),
 P('长上下文仍明显落后SDPA的事实，与当前方案仍物化scores、保留独立QK/PV一致。更大的下一步应研究完整Attention分块融合，并重新验证精度与系统收益。'),
 S('results/optimization_v2/model_aggregate.csv、model_details.csv、performance_summary.json；75次成功正式测量与1个配置OOM。'))
page('复现正确性和正式基准',
 P('以下命令从项目根目录执行。显式报告写入results/reproduction；pytest中的模型用例另在results根目录生成带时间戳JSON。历史证据不覆盖；模型沿用现有路径。不要在Profiler同时运行时测正式延迟。'),
 C('cd /home/shipl/data/llm/softmax_op\nsource scripts/env.sh\nmkdir -p results/reproduction\n\npython -m pytest -q tests\n\npython tests/test_model_output.py \\\n  --dispatch-table results/dispatch.json \\\n  --backends adaptive,fused \\\n  --report-path results/reproduction/model_short.json\n\npython tests/validate_long_context.py \\\n  --dispatch-table results/dispatch.json \\\n  --output results/reproduction/model_long_context.json\n\npython benchmarks/benchmark_qwen3.py \\\n  --dispatch-table results/dispatch.json \\\n  --backends eager,adaptive,fused,sdpa \\\n  --input-lengths 128,512,2048,4096 \\\n  --batch-sizes 1 --output-lengths 32 \\\n  --warmup 2 --repeats 5 \\\n  --output-prefix results/reproduction/model'),
 H('本次文档可重新生成'),
 C('python scripts/build_process_evidence.py\npython scripts/build_process_report.py\npython scripts/render_process_report.py'),
 P('第一个脚本只读取已有NCU文本、NSYS SQLite和基准CSV来重绘/截屏，不重新采集GPU；第二个构建Markdown与自包含HTML；第三个使用已有Chrome打印PDF并检查页面边界。新采集脚本另见scripts/capture_process_nsys.sh，必须提供新的目标目录。'),
 P('长上下文、缓存与左Padding扩展回归由tests/validate_long_context.py执行，沿用冻结阈值。短样本命令本身不覆盖这些场景；最终验收JSON还记录源码SHA256。'),
 S('命令参数已与当前脚本核对；source scripts/env.sh设置的环境变量只影响当前shell进程树。'))
page('在 Nsight 图形界面中复查',
 H('Nsight Systems'),
 P('打开evidence/qwen3_v2_profile.nsys-rep。展开对应进程的NVTX、CUDA API与GPU CUDA stream轨，选择eager区间，缩放到首次Softmax附近，按图3顺序确认QK、Scale、Mask、Cast、Softmax与PV。再选择adaptive和fused区间核对被删除的独立操作。'),
 P('检查Summary或对应统计视图时，同时看单位、调用次数和筛选范围。若要截图用于答辩，应保留NVTX范围名、横轴单位和kernel名称；不要只截一个没有上下文的百分比。'),
 H('Nsight Compute'),
 P('打开results/ncu/vectorized_float32_4096_4096.ncu-rep。先看Details中的Speed Of Light，再看Memory Workload Analysis的DRAM、L2和L1/TEX；随后看Launch Statistics、Occupancy、Scheduler Statistics与Warp State。'),
 P('以pytorch_float32_4096_4096作为同形状对照，然后对照两份FP16 8192×1025报告。若使用GUI的baseline比较，须确认dtype、形状、工具版本、采集设置一致；显示差异不等同于因果证明。'),
 H('本文截图的类型'),
 P('图1与图4是CLI导出CSV的选列页面截屏；图5至7是CLI文本页面的真实Chrome截屏。图2、3、8由原始数据重绘。本文没有伪造Nsight GUI界面，也没有声称曾保存开发当时的桌面截图。每张图均有对应数据与生成脚本。'),
 P('本机共享挂载未恢复时，所有新文件在服务器项目内。本次不向本机挂载点下的旧骨架写入；可以在可用的Nsight客户端打开项目保存的原始报告。'),
 S('NCU与NSYS原始格式都保留，可在兼容版本客户端中复查。不同版本菜单布局可能有差异，以报告内容与已安装版本为准。'))
page('证据文件与来源索引',
 T(['结论','主要项目内证据'],[['通用算子速度与选择','results/kernel_results.csv；kernel_speedups.csv；dispatch.json'],['线程配置','results/thread_sweep/kernel_results.csv'],['NCU指标','results/ncu/*.ncu-rep、*.csv；ncu_summary.csv'],['v1系统证据','results/qwen3_profile.nsys-rep、qwen3_profile.sqlite'],['v2系统证据','本目录evidence/qwen3_v2_profile.nsys-rep及SQLite、v2_stats_*.csv'],['新时间线分析','evidence/nsys_v2_analysis.json、nsys_v2_zoom_events.json'],['数值修复','results/optimization_v2/acceptance.json及attempt1_*、model_long_context_fixed.json'],['v2正式模型性能','results/optimization_v2/model_aggregate.csv、model_details.csv'],['图文生成','scripts/build_process_evidence.py、build_process_report.py、render_process_report.py'],['完整性','本目录evidence/manifest.json与SHA256SUMS.txt']]),
 H('官方资料'),
 P('R1 NVIDIA Nsight Systems 2023.2 User Guide：CUDA trace、NVTX与统计分母。https://docs.nvidia.com/nsight-systems/2023.2/pdf/UserGuide.pdf'),
 P('R2 NVIDIA Nsight Compute 2023.2 Profiling Guide：吞吐、占用率、replay、缓存和内存表。https://docs.nvidia.com/nsight-compute/2023.2/pdf/ProfilingGuide.pdf'),
 P('R3 NVIDIA Nsight Compute CLI 2023.2：采集、导入和缓存控制。https://docs.nvidia.com/nsight-compute/2023.2/pdf/NsightComputeCli.pdf'),
 P('R4 CUDA 12.2 Best Practices：有效带宽与Occupancy取舍。https://docs.nvidia.com/cuda/archive/12.2.0/cuda-c-best-practices-guide/index.html'),
 P('R5 PyTorch 2.6 CUDA Softmax源码。https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/SoftMax.cu'),
 P('R6 PyTorch 2.6 Softmax dtype处理。https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/SoftMax.cpp'),
 S('资料解释工具与参考行为，项目数值全部来自项目文件。本文未使用示意数据替代实测数据。'))
page('本次完成了什么以及下一步怎么验证',
 H('已经形成的实验过程'),
 P('先建立正确性与双口径基线，再尝试不同工作划分、归约和访存方式，通过同形状测试挑选候选；进入模型后用Systems观察调用结构，用Compute解释代表性内核的资源瓶颈；最后发现并修复数值不一致，再回到关闭Profiler的模型测量。'),
 P('完整过程包含负面结果：向量化有些形状更慢、Online没有在代表FP32形状获胜、普通API整体并不占优、首轮长上下文未过精度阈值、第一次compatible尝试仍失败、长上下文仍慢于SDPA。保留这些结果，才能说明优化决定是由证据约束的。'),
 H('下一轮可以做的实验'),
 T(['候选方向','需要先补的证据','通过标准'],[['减少API开销','小矩阵真实API调用、分配与dispatch分项','API耗时下降，设备时间和正确性不退化'],['长上下文Attention分块融合','QK/PV、scores中间流量与峰值显存','无Profiler模型端到端收益，保持既定精度'],['更稳健的形状调度','多次独立运行，更多M/N与真实激活','持出形状仍有收益，避免只拟合调优集'],['加强精确兼容边界','新GPU、框架版本与更多mask/offset输入','重跑精确回归和模型质量评估']]),
 P('这些是下一轮待验证方向，不是本次已经完成的优化。已有证据说明：先问“总时间花在哪里”，再问“这个kernel受什么限制”，最后用独立性能与正确性实验判断改动是否值得保留。'),
 S('本文件与附图为本次课程过程补充；旧报告、旧PPT和v1/v2原始证据均保留。'))

def inline(s):
 s=html.escape(str(s))
 s=re.sub(r'(https://[^\s<]+)',r'<a href="\1">\1</a>',s)
 return s
def render(b):
 k=b[0]
 if k=='p':return '<p>'+inline(b[1])+'</p>'
 if k=='h':return '<h2>'+inline(b[1])+'</h2>'
 if k=='code':return '<pre>'+html.escape(b[1])+'</pre>'
 if k=='source':return '<p class="source">'+inline('证据与口径  '+b[1])+'</p>'
 if k=='table':
  widths=({'部分':[23,77],'项目':[27,73],'证据组':[26,74],'测量':[25,75],'v1 BF16同形状比较':[32,20,24,24],'Block线程数':[24,12.67,12.67,12.67,12.67,12.67,12.65],'对照':[28,34,38],'先看什么':[34,66],'指标':[48,26,26],'输入长度':[26,74],'验证项':[23,27,50],'结论':[27,73],'候选方向':[26,39,35]}).get(b[1][0],[100/len(b[1])]*len(b[1]))
  return '<table><colgroup>'+''.join('<col style="width:'+str(w)+'%">' for w in widths)+'</colgroup><thead><tr>'+''.join('<th>'+inline(x)+'</th>' for x in b[1])+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+inline(x)+'</td>' for x in row)+'</tr>' for row in b[2])+'</tbody></table>'
 if k=='fig':
  data=base64.b64encode((A/b[1]).read_bytes()).decode()
  return '<figure><img src="data:image/png;base64,'+data+'"><figcaption>'+inline(b[2])+'</figcaption></figure>'
def md(b):
 k=b[0]
 if k=='h':return '## '+b[1]
 if k in ['p','source']:return b[1]
 if k=='code':return '```text\n'+b[1]+'\n```'
 if k=='fig':return '!['+b[2]+'](assets/'+b[1]+')'
 if k=='table':return '\n'.join(['| '+' | '.join(map(str,b[1]))+' |','| '+' | '.join(['---']*len(b[1]))+' |']+['| '+' | '.join(map(str,row))+' |' for row in b[2]])
css='''
@page {size:A4;margin:0}
*{box-sizing:border-box}
body{margin:0;background:#e5e7eb;color:#111;font-family:"Noto Sans CJK SC",sans-serif;font-size:10.4pt;line-height:1.68}
.page{width:210mm;height:297mm;margin:8mm auto;background:white;padding:16mm 17mm 18mm;position:relative;break-after:page}
.page:last-child{break-after:auto}
.header{font-size:8pt;color:#555;margin-bottom:6mm}
h1{font-size:20pt;line-height:1.38;margin:0 0 6mm;font-weight:700;color:#000}
h2{font-size:12.5pt;line-height:1.4;margin:5mm 0 2mm;color:#000}
p{margin:0 0 3.5mm;text-align:left;overflow-wrap:anywhere}
pre{font:9pt/1.6 "DejaVu Sans Mono",monospace;white-space:pre-wrap;overflow-wrap:anywhere;padding:3mm 0;margin:2mm 0 4mm}
table{border-collapse:collapse;table-layout:fixed;width:100%;font-size:9.2pt;line-height:1.55;margin:3mm 0 4mm}
th,td{border:1px solid #d9d9d9;padding:2mm 2.3mm;vertical-align:middle;overflow-wrap:anywhere}
th{background:#e5edf4;color:#111;text-align:left;font-weight:700}
tbody tr:nth-child(even){background:#f7f9fb}
figure{margin:3mm 0 4mm;break-inside:avoid}
figure img{display:block;width:100%;height:auto}
figcaption{font-size:8pt;color:#444;line-height:1.5;margin-top:2mm}
.source{font-size:8pt;color:#555;line-height:1.55;margin-top:4mm}
a{color:#222;text-decoration:none;overflow-wrap:anywhere}
.footer{position:absolute;bottom:9mm;left:17mm;right:17mm;font-size:8pt;color:#666;display:flex;justify-content:space-between}
.page[data-page="22"] p{font-size:9pt;line-height:1.5;margin-bottom:2.5mm}
@media print{body{background:white}.page{margin:0}}
'''
# Per-page content is deliberately bounded and verified in Chrome after layout.
chunks=[]
for i,(title,blocks) in enumerate(pages,1):
 chunks.append(f'<section class="page" data-page="{i}"><div class="content"><div class="header">高性能计算课程实验  /  过程与性能证据</div><h1>{inline(title)}</h1>'+''.join(render(b) for b in blocks)+f'</div><div class="footer"><span>Softmax 与 Qwen3  /  2026年12月6日</span><span>{i:02d} / {len(pages):02d}</span></div></section>')
check='''<script>window.addEventListener('load',()=>{const rows=[...document.querySelectorAll('.page')].map(p=>({page:+p.dataset.page,contentBottom:p.querySelector('.content').getBoundingClientRect().bottom-p.getBoundingClientRect().top,footerTop:p.querySelector('.footer').getBoundingClientRect().top-p.getBoundingClientRect().top,scroll:p.scrollWidth>p.clientWidth}));let x=document.createElement('script');x.type='application/json';x.id='layout-check';x.textContent=JSON.stringify(rows);document.body.append(x);});</script>'''
(O/'课程实验过程.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Softmax 算子优化与 Qwen3 推理实验过程</title><style>'+css+'</style><body>'+''.join(chunks)+check+'</body></html>')
(O/'课程实验过程.md').write_text('\n\n'.join('# '+t+'\n\n'+'\n\n'.join(md(b) for b in bs) for t,bs in pages)+'\n')
(E/'document_outline.json').write_text(json.dumps([{'page':i,'title':p[0]} for i,p in enumerate(pages,1)],ensure_ascii=False,indent=2))
print('Built',len(pages),'pages')

