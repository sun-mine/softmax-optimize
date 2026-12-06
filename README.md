# FastSoftmax：Softmax 算子优化与 Qwen3 推理实验

在 RTX 4090 上实现并比较 CUDA Softmax、离线形状分派、数值兼容归约、Scale/Mask/Softmax 融合，以及共享内存缓存优化。项目把**算子速度、模型速度、数值正确性和实际执行路径**分开验证。

- 项目路径：`/home/shipl/data/llm/softmax_op`。
- 本地模型：`/home/shipl/data/llm/Qwen-suggestion/Qwen3-8B`。权重标识为 **Qwen/Qwen3-8B**，是经过后训练的模型，不是 Qwen3-8B-Base。实验不下载或修改权重。
- 文档更新：2026-12-06。下文的 v1 / v2 / v3 用于区分实验阶段，v3 指最新缓存实验，不代表新增 Git tag。

## 1. 当前结论与阅读入口

| 问题 | 已测结论 | 比较范围 |
| --- | --- | --- |
| 单独 Softmax 能否快于 PyTorch？ | v1 最佳案例约 **3.71×**：123.017 μs 降至 33.167 μs | FP16、8192×1025，原生 `torch.softmax` 与 Adaptive，CUDA Graph 设备计时 |
| 最新缓存优化是否有效？ | S2 普通路径几何均值 **1.066×**，融合路径 **1.497×** | 相对同轮原 compatible / 原融合，各 8 个 BF16 目标形状 |
| Qwen 是否同样加速数倍？ | S2 融合使模型总耗时降低 **1.74% / 2.38%** | 相对同轮原 Fused，输入 2048 / 4096、输出 32 token；SDPA 仍更快 |
| 精度验证到了什么程度？ | **789 项算子回归通过**，已测模型 logits 最大/平均差值为 0 | 指定版本、输入和后端；包含 Prefill、KV 边界、Padding 与回退检查 |
| 是否完成通用问答准确率评测？ | 尚未完成 | 126 个标签的固定文本烟测用于数值回归，不能替代标准数据集评测 |

最新依据以 `results/cache_optimization_20261206/` 为准。v1 的长上下文失败和 v2 的初次修复失败均保留，不能把早期性能结果解释成最新实现已经通过的成绩。

| 阅读目的 | 入口 |
| --- | --- |
| 最新缓存实现、精度、性能和图表 | [缓存优化实验报告](reports/缓存优化实测_2026-12-06/实验报告.md) |
| 最新完整复现步骤 | [缓存实验复现命令](reports/缓存优化实测_2026-12-06/复现命令.md) |
| 从第一版开始的实现与 Nsight 分析过程 | [过程文档 Markdown](reports/课程实验过程/课程实验过程.md)、[PDF](reports/课程实验过程/课程实验过程.pdf)、[HTML](reports/课程实验过程/课程实验过程.html) |
| v2 数值修复记录 | [优化记录-v2](reports/优化记录-v2.txt) |
| 文献与开源方案 | [Softmax 专项方案](reports/Softmax专项优化方案_2026-12-06.md)、[后续优化调研](reports/后续优化文献调研_2026-12-06.md) |
| 最终模型验收 | [cache_model_validation.json](results/cache_optimization_20261206/cache_model_validation.json) |
| 最新算子 / 模型原始耗时 | [operator_summary.csv](results/cache_optimization_20261206/operator_summary.csv)、[model_aggregate.csv](results/cache_optimization_20261206/model_aggregate.csv) |

共享盘另有 **50 页课程 PPT 与按页码命名的 Nsight 报告包**，位置见本文第 11 节。服务器的 `reports/实验答辩.pptx` 是历史材料，不能当作该 50 页新版。

## 2. 实测环境

| 项目 | 实际配置 |
| --- | --- |
| GPU | NVIDIA GeForce RTX 4090，标称 24 GB，Compute Capability 8.9 |
| 驱动 | 580.178.04 |
| Python / PyTorch | Python 3.10，PyTorch 2.6.0+cu124 |
| CUDA 编译器 / PyTorch runtime | nvcc 12.2.91 / PyTorch CUDA runtime 12.4，二者版本口径不同 |
| Transformers | 4.52.3 |
| 模型 | Qwen3-8B，BF16，36 层，32 个 Q 头，8 个 KV 头，head_dim=128 |
| Nsight Systems | 2023.2.3.1001-32894139v0 |
| Nsight Compute | 2023.2.0.0，build 32895467 |

完整环境见 [environment_full.json](results/environment_full.json) 和最新轮次的 [operator_metadata.json](results/cache_optimization_20261206/operator_metadata.json)、[model_metadata.json](results/cache_optimization_20261206/model_metadata.json)。本项目的精确归约目标针对这套 PyTorch、设备和精度；迁移后需要重新验证。

## 3. 从第一版到最新实现

| 阶段 | 实现内容 | 发现的问题与后续处理 |
| --- | --- | --- |
| v1 通用优化 | Naive、Block、Warp、Vectorized、Online；离线测量后由 Adaptive 选择候选 | 向量化和 Online 并非所有形状都快。局部算子容差通过后，模型长上下文仍出现超阈值误差 |
| v2 数值兼容与融合 | `compatible` 对齐 PyTorch 2.6 的分组、归约顺序和 BF16 舍入；融合 Scale、Mask、Softmax 与转换 | 第一次 compatible 尝试仍失败。修正连续四项分组等差异后，通过已测 Prefill、KV 与 Padding 回归 |
| v3 缓存实验 | S1=`compatible_smem` 缓存 FP32 输入；S2=`compatible_smem_exp` 进一步复用指数 | 保留原有算术顺序，减少重复输入处理和指数计算；补充物理 kernel 与二进制身份验证，排除内部回退造成的假通过 |

核心代码：通用内核在 [csrc/kernels.cu](csrc/kernels.cu)，兼容归约与缓存内核在 [csrc/compatible.cuh](csrc/compatible.cuh)，Python 分派在 [fastsoftmax/__init__.py](fastsoftmax/__init__.py)，Qwen 接入在 [models/qwen3.py](models/qwen3.py)。

S1 / S2 仅在 **BF16、N=2048 或 4096、满足既有 `vector_layout` 条件**时启用共享内存缓存。其他长度或不满足内部布局条件时使用原 compatible 路径。它们保持 1024 线程、每线程连续 4 元素分组、原 max/sum 归约树、`expf` 和逐元素除法；融合路径保留 Scale 和 Mask 后各自的 BF16 舍入。N=4096 时动态共享内存为 16,512 字节。

新缓存路径是**显式可选项**，没有替换原默认后端。QK 与 PV 仍独立执行，scores 仍然物化；当前实现没有完成整段 FlashAttention。

## 4. PyTorch 基线与计时口径

### 4.1 算子与模型的比较基线

| 层次 | 基线定义 | 包含的工作 |
| --- | --- | --- |
| v1 原生 Softmax | `torch.softmax(x, dim=-1)` | 同形状、同输入/输出 dtype 的原生算子；没有额外显式 FP32 输入/输出张量转换 |
| v3 普通归一化参考 | `x.float().softmax(-1).to(x.dtype)` | BF16 输入转换为 FP32，Softmax 后转换回 BF16 |
| v3 融合归一化参考 | `((x * scale) + mask).float().softmax(-1).to(x.dtype)` | BF16 Scale、Mask 逐步舍入，加上 FP32 Softmax 和转换，`scale=1/√128` |
| Qwen Eager | Transformers 的 PyTorch 显式 Attention 算子链 | QK、Scale、Mask、FP32 Softmax、BF16 转换、PV，以及模型其他部分 |
| Qwen SDPA | `torch.nn.functional.scaled_dot_product_attention` | 框架优化 Attention 对照，以及模型其他部分；不在此额外指定某个 FlashAttention 版本 |

原生 Softmax 保留输入/输出 dtype，不等于内部没有 FP32 累积。最新缓存表中的“PyTorch 参考”包含显式转换成本，不能当成对所有原生 BF16 Softmax 或 SDPA 的普遍加速。

### 4.2 三种耗时分开报告

- `graph_gpu_us`（v1 中也保存为 `gpu_us`）：CUDA Graph 热缓存稳态设备时间。v1 默认预热 100 次，图内 20 次调用，5 批各回放 10 次，用 CUDA Event 取批次中位数。v3 为 5 轮随机交错，按规模选择图内调用次数与回放次数，再取中位数。
- `api_us`：普通 Python 调用循环同步后的墙钟平均耗时，包含调度、分配、提交与同步。`eager_event_us` 是该普通循环的 CUDA Event 时间，也可能包含提交间隙。
- 模型 `e2e_wall_ms_median` / `ttft_wall_ms_median`：完整生成 / 首 token 的墙钟中位数。TTFT 包括 prefill、最后位置 logits、argmax 和同步；TPOT 覆盖后续逐 token 解码。生成长度固定、忽略 EOS，每次从新 KV Cache 开始。

Graph 回放校验会先用哨兵值污染输出，再回放并检查真实回写，避免空图造成假加速。正式测速关闭 profiler。NCU 的 replay、缓存与时钟控制，以及 NSYS 的单次带工具跨度，均不混入正式基准。

逻辑有效带宽 `2*M*N*sizeof(dtype)/t` 只表示输入输出字节的估算，不能当作实际 DRAM 流量；源码多次读取也不等于每次都从 DRAM 取数。

## 5. 性能结果

### 5.1 v1 原生 Softmax：最佳 3.71× 的完整配对

| 同轮场景 | PyTorch Graph μs | 自研 Graph μs | PyTorch / 自研 |
| --- | ---: | ---: | ---: |
| FP16 8192×1025，validation | 123.017282 | 33.166561 | **3.709076×** |
| BF16 512×4096，主矩阵 tuning | 7.654400 | 6.338560 | 1.207593× |

第一行是 Adaptive 实际选择 Vectorized / 256 线程后的独立随机输入验证；第二行是 Vectorized / 256 的 tuning 行。每行只比较其自身同轮数据。NCU 对第一组测得的 148.832 / 43.168 μs 属于另一种带工具口径，不用于计算 3.71×。

v1 的 tuning 与 validation 遍历**同一 315 个形状的网格**，独立的是随机输入种子（20261205 / 20261206），并不是未见过的形状测试集。validation 中 149 个形状快于 PyTorch，Graph 加速几何均值为 1.032×；普通 API 加速比中位数为 0.524×，反映 Python 分派等开销。原始依据：[kernel_results.csv](results/kernel_results.csv)、[analysis_summary.json](results/analysis_summary.json)。

v1 模型曾在 2048 输入时出现 Adaptive / Fused logits 最大误差 0.375 / 0.453125，未全部通过原冻结阈值。历史的模型性能和失败记录仍在 `results/`，不可把这些结果等同于数值修复后版本的成绩。

### 5.2 v3 缓存算子：同轮列出 PyTorch、S0、S2

下表为 BF16、无 profiler、5 轮随机交错的 CUDA Graph 中位数，单位 μs。S0 是原 compatible；S2 是指数缓存。PyTorch 列分别使用第 4 节的普通 / 融合 FP32 参考路径。

| M×N | 普通 PyTorch | 普通 S0 | 普通 S2 | 融合 PyTorch | 融合 S0 | 融合 S2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 32×2048 | 5.211 | 2.481 | 2.348 | 7.911 | 3.779 | 2.752 |
| 32×4096 | 5.854 | 2.969 | 2.831 | 8.713 | 4.832 | 3.328 |
| 512×2048 | 13.035 | 7.563 | 7.000 | 18.321 | 12.775 | 8.518 |
| 512×4096 | 19.976 | 10.348 | 9.809 | 27.706 | 17.991 | 11.886 |
| 4096×2048 | 106.349 | 53.942 | 49.587 | 138.213 | 93.015 | 58.857 |
| 4096×4096 | 327.701 | 70.139 | 65.900 | 417.714 | 127.744 | 79.989 |
| 65536×2048 | 2981.133 | 960.438 | 876.333 | 4142.765 | 1566.381 | 1033.997 |
| 131072×4096 | 12209.622 | 2632.691 | 2521.030 | 17008.870 | 4027.785 | 2768.182 |

**相对同轮 S0**，S2 普通路径几何平均加速 1.066×、融合 1.497×，两组均为 8/8 目标形状获益。S1 普通路径仅 6/8 获益，负收益保留。额外的 32×2049、32×4097、512×512 是回退对照，不纳入这 8 个目标形状的几何均值。

全部候选、API 耗时和 min/max 见 [operator_summary.csv](results/cache_optimization_20261206/operator_summary.csv)，逐轮样本见 [operator_samples.json](results/cache_optimization_20261206/operator_samples.json)，汇总见 [operator_analysis.json](results/cache_optimization_20261206/operator_analysis.json)。

### 5.3 最新 Qwen 模型：Eager、SDPA 与自研同轮比较

固定 BF16、batch=1、输出 32 token，每后端预热 2 次、正式测量 5 次并轮换顺序，关闭 profiler。表中是同一轮的端到端 / 首 token 墙钟中位数，单位 ms。

| 输入 token | 后端 | 总耗时 | 首 token |
| --- | --- | ---: | ---: |
| 2048 | PyTorch Eager | 1069.958 | 373.487 |
| 2048 | PyTorch SDPA | **915.565** | **213.079** |
| 2048 | 原 Fused | 972.385 | 281.442 |
| 2048 | S2 Fused | 955.442 | 264.398 |
| 4096 | PyTorch Eager | OOM | OOM |
| 4096 | PyTorch SDPA | **1273.248** | **476.327** |
| 4096 | 原 Fused | 1492.806 | 694.322 |
| 4096 | S2 Fused | 1457.272 | 658.616 |

S2 相对原 Fused 的总耗时下降为 1.74% / 2.38%，首 token 下降为 6.06% / 5.14%。SDPA 在这两个长度上仍更快。缓存仅在 key length 恰为 2048 / 4096 时启用；随后的 2049+ / 4097+ decode 回到原 compatible，因此收益主要集中在 prefill。5 次重复未给出置信区间，小幅差异仅作本轮描述。4096 输入的 Eager 在该性能流程中 OOM，不补零值，也不计算相对它的倍率。

4096 Prefill 精度流程采用 `use_cache=False` 并在 case 间释放缓存，因此可以成功；KV 边界验证又有自己的运行条件。不能用一项流程的成功或 OOM 替代其他流程的结论。

全部 7 个实测后端及重复样本见 [model_aggregate.csv](results/cache_optimization_20261206/model_aggregate.csv)、[model_details.csv](results/cache_optimization_20261206/model_details.csv)。v2 历史模型表位于 [optimization_v2/model_aggregate.csv](results/optimization_v2/model_aggregate.csv)，不与本轮拼接计算加速比。

## 6. 精度、执行路径与验收边界

| 检查 | 覆盖 | 最终结果 |
| --- | --- | --- |
| 原有回归 | 通用内核、compatible、融合归一化 | 559 项通过 |
| 新增缓存回归 | seed、offset、特殊值、广播 mask、边界、双 stream、Graph 回放 | 230 项通过，无跳过 |
| Compute Sanitizer | 完整新增 230 项 | memcheck 0 errors，racecheck 0 hazards |
| 模型 Prefill | 四个缓存候选，128 / 512 / 2048 / 4096 输入 | 已测 logits 最大/平均差值 0 |
| KV 边界 | 2047 至 2050、4095 至 4098 | 每步 logits 与 greedy token 一致 |
| 左 Padding | 有效长度 1024 / 2048、物理长度 2048，再 decode | logits 与 token 一致 |
| 语言建模烟测 | 固定重复中文文本，两个长度共 126 个标签 | NLL/PPL 差值 0、预测一致 |

四个候选为 `adaptive_smem`、`adaptive_smem_exp`、`fused_smem`、`fused_smem_exp`。模型参考是 Eager；没有放宽原冻结阈值。Prefill 每例只比较最后位置的全词表 logits（`logits_to_keep=1`），forced decode 比较每步最后位置；语言建模烟测保留末尾 64 个 logits，共检查 126 个标签，并非全序列所有 logits。特殊 NaN 用例检查 NaN 位置一致，不代表 NaN 负载比特逐位一致。

最终验证同时核对 Python 请求、`_C.softmax/_C.fused_softmax` 调用、长度和 variant。独立 probe 的 24 个案例区分目标内核与回退，绑定当前扩展 `.so`、6 个核心源码 SHA256、Torch/CUDA/GPU 身份。缓存物理路径仅在 2048 / 4096 确认，其余长度验证的是 compatible 回退；`no_python_reference_fallback=true` 不等于全程启用缓存内核。最终 JSON 要求 `passed`、`completed`、`case_counts_complete` 均为 true，`failures` 为空。只看到“误差 0”不足以证明新内核实际运行。

证据：[最终模型 JSON](results/cache_optimization_20261206/cache_model_validation.json)、[物理 kernel probe](results/cache_optimization_20261206/route_probe.json)、[原回归 XML](results/cache_optimization_20261206/old_regression.xml)、[新增回归 XML](results/cache_optimization_20261206/cache_tests.xml)、[memcheck](results/cache_optimization_20261206/memcheck.log)、[racecheck](results/cache_optimization_20261206/racecheck.log)。`*_initial.json` 只保留初次验证过程，不能替代最终验收。

这些结论限定于已测输入与当前环境。126 个固定文本标签没有覆盖真实任务分布，不能声称模型问答准确率达到 100%。双 stream 测试只覆盖算子；Qwen 接入会替换进程全局的 Transformers 函数，锁仅串行化进入该上下文的调用，未使用同一锁的其他模型线程仍可能受到补丁影响。因此该接口用于串行实验，同进程其他 forward 必须停用或采用同锁协调，不应直接用于并发多模型服务。

## 7. API 与后端选择

### 7.1 直接调用算子

在完成第 8 节环境加载与构建后：

```python
import torch
import fastsoftmax as fs

with torch.inference_mode():
    x = torch.randn(32, 2048, device="cuda", dtype=torch.bfloat16)
    y = fs.softmax(x, variant="compatible_smem_exp")
    reference = x.float().softmax(-1).to(x.dtype)
    torch.testing.assert_close(y, reference, rtol=0, atol=0)

    scores = x.reshape(1, 1, 32, 2048)
    mask = torch.zeros(1, 1, 1, 2048, device="cuda", dtype=scores.dtype)
    probabilities = fs.fused_softmax(
        scores, mask, 128 ** -0.5, variant="compatible_smem_exp"
    )
```

| 通用 `softmax` variant | 含义 |
| --- | --- |
| `naive` / `block` / `warp` / `vectorized` / `online` | 显式选择通用 CUDA 候选 |
| `adaptive`（默认） | 查离线 dispatch 表，未命中使用确定性启发式，不在调用中在线调优 |
| `compatible` | BF16、PyTorch 2.6 数值兼容归约，固定内部线程布局 |
| `compatible_smem` | S1，满足条件时缓存输入，否则回到 compatible |
| `compatible_smem_exp` | S2，满足条件时缓存指数，否则回到 compatible |

`fused_softmax` 接受 `scores[B,H,Q,K]`、`mask` 或 `None`、`scale`。mask 为同设备、同 dtype、连续的可广播 additive mask。它的 variant 默认为 `compatible`，另支持 S1 / S2 两个缓存候选。

主要契约：

- 通用 CUDA 路径沿最后一维处理连续 FP32 / FP16 / BF16 张量，最大 N=16384；compatible 系列普通 Softmax 仅接受 BF16。compatible 的内部线程布局不受 `block_size` 控制。
- 普通 `softmax` 的显式命名 variant 对不支持的输入报错；`adaptive` 对不支持的设备、布局、dtype、梯度或长度走 PyTorch 参考。合法输入但扩展未构建时会明确报错。
- `fused_softmax` 对不支持的输入或 mask 可回退参考实现；显式 S1/S2 拒绝非 BF16。参考路径仍要求广播和设备等操作合法，不保证任意非法输入都成功。因而性能验证必须同时检查真实 kernel，不能只看参数名。
- Warp 在 N>1024 时转 Block；短行 Warp 每 block 最多 256 线程。向量化路径遇到输入/输出对齐不一致等情况也会回退。内部候选回退与 Python 层参考回退是两种不同情况。
- 全 `-inf` 行得到 NaN，全 `finfo.min` 行按 Eager 语义得到均匀分布；没有增加“全屏蔽行返回 0”的新语义。
- 扩展使用当前 CUDA stream 与 device guard，用于推理。需要训练梯度时使用 PyTorch 路径。

### 7.2 Qwen 后端名

| Qwen backend | 对应实现 |
| --- | --- |
| `eager` | Transformers 原始 Eager |
| `sdpa` | PyTorch SDPA |
| `adaptive` | v2 `softmax(variant="compatible")`，**不是通用 Adaptive 查表** |
| `fused` | v2 `fused_softmax(variant="compatible")` |
| `adaptive_smem` / `adaptive_smem_exp` | 普通归一化 S1 / S2 |
| `fused_smem` / `fused_smem_exp` | 融合归一化 S1 / S2 |

Qwen 使用可恢复的 `qwen3_attention_backend(model, backend)` 上下文，保留 GQA、RoPE、KV Cache 与原 mask 生成，不修改 site-packages。训练、非 CUDA、非 BF16、需要梯度或不支持的 mask dtype 等条件下回到原 Eager；这些调用不能计作候选内核的性能。停用缓存时选回 `adaptive`、`fused` 或 `sdpa`，无需撤销代码。

## 8. 环境、构建和复现

### 8.1 已有服务器环境

以下命令在同一个独立 **Bash 会话**中运行。每轮创建新目录，以 `set -euo pipefail` 在构建或命令失败时停止，并保存关键日志；缺少工具链时先执行 8.2。命令中的 `RUN_DIR` 不指向历史验收目录。

```bash
set -euo pipefail
cd /home/shipl/data/llm/softmax_op
test -x .venv/bin/python
test -x .toolchain/usr/bin/g++-12
source scripts/env.sh
export XDG_CONFIG_HOME="$SOFTMAX_PROJECT_ROOT/.cache/config"
export XDG_DATA_HOME="$SOFTMAX_PROJECT_ROOT/.cache/data"
export XDG_RUNTIME_DIR="$SOFTMAX_PROJECT_ROOT/.runtime/nsight"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"
RUN_DIR="results/recheck_$(date +%Y%m%d_%H%M%S)_$$"
mkdir -p "$RUN_DIR"
python setup.py build_ext --inplace 2>&1 | tee "$RUN_DIR/build.log"
```

`scripts/env.sh` 选择已有的项目内 `.venv` 与 `.toolchain`，不负责创建它们；它设置 PyTorch/CUDA 编译参数，并把 pip、CUDA、Torch extension、Hugging Face、Matplotlib、Python bytecode 缓存和临时文件定向到项目内。上述 XDG 补充设置同样只作用于当前 shell 和子进程，没有修改 `.bashrc` 或系统环境配置。该脚本按当前服务器配置固定了架构 8.9、CUDA 与基础环境路径，迁移时需要检查这些设置。

### 8.2 首次初始化或重建

仅当项目工具链/虚拟环境未准备好时运行：

```bash
cd /home/shipl/data/llm/softmax_op
bash scripts/bootstrap_local.sh
source scripts/env.sh
python setup.py build_ext --inplace
```

脚本通过 `apt-get download` 下载 amd64 GCC 12 相关包并解压到 `.toolchain/`，不使用 `apt install` 安装系统包。以已有 `/home/shipl/data/conda/envs/llama_factory/bin/python` 创建 `.venv --system-site-packages`，在项目环境安装固定测试依赖；基础 Python 可通过 `SOFTMAX_BASE_PYTHON=/path/to/python bash scripts/bootstrap_local.sh` 覆盖。

CUDA Toolkit、PyTorch、Transformers 与推理依赖从基础环境复用，脚本不下载 CUDA、PyTorch 或模型。工具链用于构建，运行时仍复用现有兼容库，不通过 `LD_PRELOAD` 强行替换。迁移到其他机器需先准备兼容的基础环境并重新编译；不要直接复用不同 PyTorch/CUDA ABI 下的 `.so`。

### 8.3 算子回归、路由与模型精度

先完成 8.1，再执行：

```bash
python -m pytest -q tests/test_correctness.py tests/test_model_normalization.py \
  --junitxml="$RUN_DIR/old_regression.xml" 2>&1 | tee "$RUN_DIR/old_regression.log"
python -m pytest -q tests/test_cache_optimization.py \
  --junitxml="$RUN_DIR/cache_tests.xml" 2>&1 | tee "$RUN_DIR/cache_tests.log"

python benchmarks/benchmark_cache.py --probe-only --output-dir "$RUN_DIR" \
  2>&1 | tee "$RUN_DIR/route_probe.log"
python tests/validate_cache_model.py \
  --route-probe "$RUN_DIR/route_probe.json" \
  --output "$RUN_DIR/cache_model_validation.json" \
  2>&1 | tee "$RUN_DIR/cache_model_validation.log"
```

预期回归分别为 559、230 项通过，无跳过。probe 必须在当前扩展构建后重新生成，不能复制旧 probe 充当新构建的身份凭据。模型默认使用本机权重路径，也可用 `--model-path` 指定已有权重目录。

完整新增测试的内存与竞争检查：

```bash
compute-sanitizer --tool memcheck --error-exitcode 9 \
  python -m pytest -q tests/test_cache_optimization.py \
  2>&1 | tee "$RUN_DIR/memcheck.log"
compute-sanitizer --tool racecheck --error-exitcode 9 \
  python -m pytest -q tests/test_cache_optimization.py \
  2>&1 | tee "$RUN_DIR/racecheck.log"
```

`pipefail` 保留上游失败状态，`tee` 保存完整输出；验收不能仅搜索日志中的 `passed` 字样。模型、算子和 Sanitizer 检查的含义与覆盖范围见第 6 节。

### 8.4 最新性能重测

```bash
PERF_DIR="$RUN_DIR/performance"
mkdir -p "$PERF_DIR"
python benchmarks/benchmark_cache.py --rounds 5 --output-dir "$PERF_DIR" \
  2>&1 | tee "$PERF_DIR/operator.log"
python benchmarks/benchmark_qwen3.py \
  --backends eager,adaptive,adaptive_smem_exp,fused,fused_smem,fused_smem_exp,sdpa \
  --input-lengths 2048,4096 --batch-sizes 1 --output-lengths 32 \
  --warmup 2 --repeats 5 --output-prefix "$PERF_DIR/model" \
  2>&1 | tee "$PERF_DIR/model.log"
```

测速使用独立子目录，因为 `benchmark_cache.py` 每次都会生成 `route_probe.json`；这样不会覆盖 8.3 模型验收引用的 probe。模型 CSV 保留 OOM 和错误状态，不补值。`--matrix axes` 是默认分轴扫描，`--matrix cartesian` 才是完整笛卡尔积；`--quick` 仅用于流程检查。正式测速关闭 profiler，避免同时运行其他 GPU 工作负载。

需要重新执行 v1 通用形状网格时，给它单独输出位置：

```bash
python benchmarks/benchmark_softmax.py --suite full \
  --output "$RUN_DIR/v1/kernel_results.csv"
```

同一 `kernel_results.csv` 包含 tuning 与独立种子的 Adaptive validation 行；同目录另生成 `environment.json`、`dispatch.json`、`kernel_dispatch.json`。`--tune-blocks` 会增加线程扫描；`--validation-only` 要求指定 CSV 和同目录 `kernel_dispatch.json` 已存在。历史 `scripts/run_all.sh`、部分报告生成脚本使用固定 `results/` 或报告路径，复现实验前应检查输出设置，不能直接覆盖验收证据。

## 9. Nsight 分析和原始报告

### 9.1 分析顺序与证据边界

1. **Systems 确定范围。** 预热后采集，通过 NVTX 选中可比较的后端区间。展开 CUDA stream，比较 QK 与 PV 之间的独立操作和启动次数，用 Correlation ID 关联主机 API 与设备 kernel。
2. **Compute 解释内核。** 在同形状、dtype 下检查 Speed Of Light、Memory Workload、Launch 与 Occupancy；把吞吐、寄存器、共享内存和耗时联系到实现。
3. **关闭 profiler 再判断收益。** NCU replay 的 Duration 和单次 NSYS trace 仅用于诊断，最终取舍依赖独立多轮基准和精度回归。

v2 Systems 的 `eager` 就是 PyTorch Eager 基线，`sdpa` 是框架优化对照。负载为 B=1、1024 token Prefill 加 7 次 KV Decode，每后端一次带工具运行。`None` 是无标签 priming，不属于四后端比较。Eager/Fused 的 GPU 投影跨度为 298.627/269.538 ms；这个跨度不等于输出 32 token 的模型正式基准。

v2 的融合将每个 Attention 的 Scale、Mask、FP32 Cast、Softmax、BF16 Cast 从 5 个 kernel 合并为 1 个；36 层 × 8 次前向共减少 1152 次启动。CUDA API Summary 中 `cudaLaunchKernel` 的 81.9% 是所统计 API 时间占比，不能解释成模型墙钟时间的 81.9%。

v3 的 Systems/Compute 只采集普通与融合的 S0、S1、S2 六条路径；**PyTorch 参考在采集前计算，报告内没有 PyTorch profile 区间**。其 PyTorch 正式算子基线见第 5.2 节。

### 9.2 与 50 页 PPT 对应的服务器文件

| PPT 页 / 图 | 服务器项目内原始报告 | 打开后查看 |
| --- | --- | --- |
| 第 14–17 页，图 1–4 | `reports/课程实验过程/evidence/qwen3_v2_profile.nsys-rep` | NVTX eager / adaptive / fused / sdpa；总览、首次 Attention、CUDA API |
| 第 19 页，图 5 | `results/ncu/vectorized_float32_4096_4096.ncu-rep` | Vectorized FP32 4096×4096 |
| 第 19 页，PyTorch 对照 | `results/ncu/pytorch_float32_4096_4096.ncu-rep` | 同形状 PyTorch，可设为 baseline |
| 第 20 页，图 6 | `results/ncu/pytorch_float16_8192_1025.ncu-rep` | PyTorch FP16 8192×1025 |
| 第 21 页，图 7 | `results/ncu/vectorized_float16_8192_1025.ncu-rep` | 同形状 Vectorized，可与图 6 对照 |
| 第 33 页，路由表 | `results/cache_optimization_20261206/cache_trace.nsys-rep` | 普通 / 融合各 S0、S1、S2 |
| 第 34 页，图 10 | `results/cache_optimization_20261206/cache_counters.ncu-rep` | 六条路径的 Details / Raw |
| 第 9 页，补充数据 | `results/ncu/block_float32_4096_4096.ncu-rep`、`results/ncu/online_float32_4096_4096.ncu-rep` | Block 118.880 μs / Online 123.040 μs，带工具 |

可复制原始报告到另一台电脑离线查看，无需重新加载模型。Systems 打开 `.nsys-rep`，使用采集版本 2023.2.3 或更新版；Compute 打开 `.ncu-rep`，优先匹配采集的 2023.2 系列版本。Systems 在 NVTX Events View 搜索后端名并定位 Timeline；Compute 同时打开两份报告，选择 PyTorch 的具体 kernel 后 `Add Baseline`，再比较同形状自研 kernel。

历史 NCU 报告用 `--set full` 采集。v3 仅采 `SpeedOfLight`、`MemoryWorkloadAnalysis`、`LaunchStats`、`Occupancy` 四个 section，没有 Scheduler/WarpState/SourceCounters/bank-conflict 专项；`Raw` 仅展示已采指标，换 GUI 无法补出未采指标。PPT 图 1、4、5、6、7 为 CLI 导出的浏览器截图，图 2、3、10 为原始数据重绘，均未冒充原生 GUI 截图。

历史打包版本可能只保留 [profiler_raw.tar.gz](reports/profiler_raw.tar.gz)。需恢复时先用 `tar -tzf` 查看，再解到新目录，避免覆盖已存在报告：

```bash
tar -tzf reports/profiler_raw.tar.gz
mkdir -p "$RUN_DIR/restored_profiler"
tar -xzf reports/profiler_raw.tar.gz -C "$RUN_DIR/restored_profiler"
```

### 9.3 重新采集缓存内核

完成 8.1 后，使用同一新 `RUN_DIR`：

```bash
nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  --capture-range=cudaProfilerApi --capture-range-end=stop \
  --output="$RUN_DIR/cache_trace" python benchmarks/profile_cache.py
nsys stats --report cuda_gpu_kern_sum,cuda_api_sum --format csv \
  --output "$RUN_DIR/nsys_stats" "$RUN_DIR/cache_trace.nsys-rep"

ncu --profile-from-start off \
  --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section LaunchStats --section Occupancy \
  --export "$RUN_DIR/cache_counters" python benchmarks/profile_cache.py
ncu --import "$RUN_DIR/cache_counters.ncu-rep" --page raw --csv \
  > "$RUN_DIR/ncu_raw.csv"
```

`profile_cache.py` 使用固定 BF16 `[1,1,4096,4096]` 负载，采集六条路径，不接受形状或 dtype 命令行参数。

本机 NCU 性能计数器需要管理员权限，应在已授权的管理员 shell 中重新加载同一项目环境，再执行 NCU 命令，确保输出仍在项目的新结果目录。不要把密码写进脚本，也不要直接运行旧脚本覆盖历史报告。完整环境与日志重定向示例见 [复现命令](reports/缓存优化实测_2026-12-06/复现命令.md)。

## 10. 文件组织与历史结果

| 目录 | 用途 |
| --- | --- |
| `csrc/`、`fastsoftmax/` | CUDA/C++ 内核、绑定、Python API 与离线分派 |
| `models/` | Qwen 加载与可恢复 Attention 后端上下文 |
| `tests/` | 通用数值、兼容归约、缓存、stream/Graph、模型与长上下文验证 |
| `benchmarks/` | 算子、完整归一化、模型、缓存与 profiler 工作负载 |
| `results/` 顶层 | v1 主矩阵、调度表、原始模型性能及失败记录 |
| `results/optimization_v2/` | v2 最终验收、数值修复及历史模型性能；`attempt1_*` 是失败尝试 |
| `results/cache_optimization_20261206/` | v3 最终测试、模型 JSON、性能 CSV、逐轮样本、NCU/NSYS 原始报告 |
| `reports/` | 过程报告、缓存报告、文献调研、历史答辩材料与交付包 |
| `.toolchain/`、`.venv/` | 项目本地构建工具链与测试虚拟环境 |
| `.cache/`、`.runtime/` | 项目本地缓存、临时文件、构建前备份和运行记录 |
| `.local_archive/` | 早期归集的项目临时条目 |

`results/acceptance.json` 与 `results/optimization_v2/acceptance.json` 属于不同阶段，不能替代最新 `cache_model_validation.json`。当前源码版本下重跑也不会自动产生与历史完全相同的耗时；请同时记录源码/二进制身份、环境、计时参数和失败结果。

## 11. 共享盘课程材料

本机共享盘的最新课程交付位于：

```text
/Users/mac/mounts/smb-work/交接文档/Softmax-Qwen3实验/
└── PPT全流程_2026-12-06/output/
    ├── Softmax_PPT与Nsight原始报告_2026-12-06.zip
    └── Softmax_PPT与Nsight原始报告_2026-12-06/
        ├── Softmax与Qwen3优化全过程_含PyTorch基线与Nsight索引.pptx
        ├── README.md
        ├── PPT页码与报告对应表.csv
        ├── reports/       # 9 份 .nsys-rep / .ncu-rep，按 P页码_F图号 命名
        ├── images/        # 11 张 PPT 原图
        ├── data/          # PyTorch 基线、模型 CSV 与导出证据
        ├── MANIFEST.json
        └── SHA256SUMS.txt
```

这是 **Mac 共享盘挂载路径**，不是服务器 Linux 本地路径。服务器原始报告仍按第 9.2 节查找。该 PPT 的第 46–49 页列出 PyTorch 基线，第 50 页是报告索引；报告包已记录原始文件 SHA256，复制到其他电脑后可核对。

## 12. 参考资料与后续方向

- [PyTorch 2.6 SoftMax.cu](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/SoftMax.cu) 与 [PersistentSoftmax.cuh](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/cuda/PersistentSoftmax.cuh)：v2 算术分组与归约顺序的参考，v3 继续保持该数值路径。
- [Triton Fused Softmax 教程](https://github.com/triton-lang/triton/blob/v3.2.0/python/tutorials/02-fused-softmax.py)：行数据片上复用与减少中间读写；项目有独立算子对照，没有将该教程内核接入 Qwen。
- [AITemplate Fast Softmax](https://github.com/facebookincubator/AITemplate/wiki/How-to-write-a-fast-Softmax-CUDA-kernel%3F)：输入缓存、指数覆盖与复用的设计参考。
- [Online normalizer](https://arxiv.org/abs/1805.02867) 与 [FlashAttention](https://arxiv.org/abs/2205.14135)：联合归一化、分块 Attention 与 IO 思路。通用 Online 已实现，完整 Attention 融合仍是后续方向。
- [Nsight Systems 2023.2 User Guide](https://docs.nvidia.com/nsight-systems/2023.2/pdf/UserGuide.pdf)、[Nsight Compute 2023.2 Profiling Guide](https://docs.nvidia.com/nsight-compute/2023.2/pdf/ProfilingGuide.pdf)：采集范围、Timeline、replay、缓存和计数器解释。

后续可研究更多形状的缓存分派、减少 Python/API 调度、完整 Attention 融合，以及标准语料和任务质量评测。以上尚未完成的方向不作为本次实现或性能结论。
