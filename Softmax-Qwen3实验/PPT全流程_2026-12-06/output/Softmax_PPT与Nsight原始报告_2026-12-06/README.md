# Softmax 课程实验：PPT、PyTorch 基线与 Nsight 原始报告

本包对应 **50 页** PPT《Softmax与Qwen3优化全过程_含PyTorch基线与Nsight索引.pptx》。原第 1–45 页的页码保留，第 46–49 页补充 PyTorch 基线，第 50 页是报告索引。PPT 中涉及原始报告的页面底部也标了文件名。

`P14` 表示 PPT 第 14 页，`F01` 表示图 1，`BASE` 表示配套基线，`SUPP` 表示正文数据的补充报告。同一份 Systems 报告支撑多张图，因此合并命名为 `P14-P17_F01-F04`。

## 文件与页码对应

| PPT 页 / 图 | `reports/` 内的文件 | 对应内容与查看位置 |
| --- | --- | --- |
| 第 14–17 页，图 1–4 | [P14-P17_F01-F04_Qwen_v2.nsys-rep](reports/P14-P17_F01-F04_Qwen_v2.nsys-rep) | Qwen v2，NVTX 的 eager / adaptive / fused / sdpa；第 14 页区间、第 15 页总览、第 16 页首次 Attention、第 17 页 CUDA API |
| 第 19 页，图 5 | [P19_F05_Vectorized_FP32_4096x4096.ncu-rep](reports/P19_F05_Vectorized_FP32_4096x4096.ncu-rep) | 自研 Vectorized，FP32 4096×4096，256 线程，Speed Of Light / Memory |
| 第 19 页，PyTorch 对照 | [P19_BASE_PyTorch_FP32_4096x4096.ncu-rep](reports/P19_BASE_PyTorch_FP32_4096x4096.ncu-rep) | 同形状 PyTorch，1024 线程；可与图 5 报告做 Baseline |
| 第 20 页，图 6 | [P20_F06_PyTorch_FP16_8192x1025.ncu-rep](reports/P20_F06_PyTorch_FP16_8192x1025.ncu-rep) | PyTorch FP16 8192×1025，1024 线程 |
| 第 21 页，图 7 | [P21_F07_Vectorized_FP16_8192x1025.ncu-rep](reports/P21_F07_Vectorized_FP16_8192x1025.ncu-rep) | 自研 Vectorized FP16 8192×1025，256 线程；可与图 6 报告做 Baseline |
| 第 33 页，路由表（无图号） | [P33_Cache_v3.nsys-rep](reports/P33_Cache_v3.nsys-rep) | BF16 4096×4096，普通 / 融合各 S0、S1、S2，共 6 次调用 |
| 第 34 页，图 10 | [P34_F10_Cache_v3.ncu-rep](reports/P34_F10_Cache_v3.ncu-rep) | 同上 6 条缓存路径，查看 Details 与 Raw |
| 第 9 页，Block 补充 | [P09_SUPP_Block_FP32_4096x4096.ncu-rep](reports/P09_SUPP_Block_FP32_4096x4096.ncu-rep) | Block FP32 4096×4096，工具时长 118.880 μs |
| 第 9 页，Online 补充 | [P09_SUPP_Online_FP32_4096x4096.ncu-rep](reports/P09_SUPP_Online_FP32_4096x4096.ncu-rep) | Online FP32 4096×4096，工具时长 123.040 μs |

`images/` 保存全部 11 张 PPT 原图，文件名前缀与上述页码、图号相同。第 26、32、35 页的图是无 profiler 基准绘图，来源在 `data/`，没有可一对一替代的 Nsight 报告。

图的来源需区分：图 1、4、5、6、7 是 Nsight CLI 文本或 CSV 的浏览器截图；图 2、3 是从 Systems SQLite 事件重绘；图 10 是 Compute 原始 CSV 绘图。因此 GUI 打开后的布局不会与这些图片完全一致，底层报告、区间和指标相对应。

## 在另一台电脑打开

先完整解压本包，再把 `reports/` 中需要的报告复制到查看电脑本地打开。查看已采集报告无需重新运行 Qwen，也无需连接原服务器。查看机器不必使用同型号 RTX 4090。安装软件需要自行准备安装包；本包没有捆绑 Nsight 安装程序。

实际采集版本（根据报告内部 metadata 核验）：

- **Nsight Systems 2023.2.3.1001-32894139v0**。使用 **2023.2.3 或更新版** GUI。不要使用低于采集版本的旧 GUI。
- **Nsight Compute 2023.2.0.0，build 32895467**。优先使用匹配的 2023.2 系列 GUI；如遇格式兼容提示，使用与采集一致的 2023.2.0。这里不把 Systems 的跨版本承诺套用到 Compute。

NVIDIA 将 `.nsys-rep` 定义为可直接打开、可分享的自包含报告，支持同版或更新版 GUI；Compute 的报告也支持跨机器查看。依据：[Systems User Guide 24.2–24.3](https://docs.nvidia.com/nsight-systems/2023.2/pdf/UserGuide.pdf#page=268)、[Compute Release Notes](https://docs.nvidia.com/nsight-compute/2023.2/pdf/ReleaseNotes.pdf#page=36)。

### Nsight Systems：第 14–17 页

1. 在 **Nsight Systems** 中选择 `File > Open`，打开 `P14-P17_F01-F04_Qwen_v2.nsys-rep`。
2. 进入 Timeline，先缩放到完整采集范围，展开目标进程、线程、NVTX、CUDA HW 与 stream。
3. 右键 NVTX 行，选择 `Show in Events View`，在 Events View 搜索 `eager`。双击匹配事件定位范围，再依次搜索 `adaptive`、`fused`、`sdpa`。
4. `eager` 是 **Transformers 的 PyTorch 显式 Attention 基线**，`sdpa` 是 **PyTorch SDPA 优化对照**，`adaptive` 在此 v2 报告中执行 compatible 路径，`fused` 使用融合归一化。
5. 第 14 页的 `None` 对应一次无标签的 Eager priming，排除在四后端比较之外。四后端负载均为 `batch=1、1024 token prefill + 7 次 KV decode`，每个后端仅有一次带工具运行。
6. 对应第 16 页时，放大每个区间中的第一次 Prefill Attention，比较 QK 与 PV 之间的 Scale、Mask、Cast、Softmax：Eager 为 5 个独立操作，Fused 合并为 1 个归一化 kernel。`data/figure_exports/nsys_v2_zoom_events.json` 保留事件名称、时间与 Correlation ID，可用于定位。
7. 第 17 页来自整份 trace 的 CUDA API Summary。`cudaLaunchKernel` 的 81.9% 是已统计 API 时间占比，不能当成整个模型的墙钟占比。

事件搜索受当前 Timeline 时间窗限制；搜不到时先恢复完整范围，再打开 Events View。官方操作依据：[Timeline / Events 联动](https://docs.nvidia.com/nsight-systems/2023.2/pdf/UserGuide.pdf#page=272)。

第 14 页原始 GPU 投影跨度如下（ms，带 profiler）：

| 后端 | GPU 投影跨度 | GPU operations |
| --- | ---: | ---: |
| PyTorch Eager | 298.627086 | 18702 |
| v2 Adaptive / compatible | 277.024439 | 18126 |
| v2 Fused | 269.538381 | 17550 |
| PyTorch SDPA | 262.627527 | 17206 |

这些数值不是第 49 页输出 32 token 的正式模型基准。GPU 投影跨度也不等于所有 kernel duration 的简单求和。

### Nsight Systems：第 33 页

打开 `P33_Cache_v3.nsys-rep`。搜索以下 NVTX 标签：

- `compatible/fused=False`、`compatible_smem/fused=False`、`compatible_smem_exp/fused=False`
- `compatible/fused=True`、`compatible_smem/fused=True`、`compatible_smem_exp/fused=True`

它们分别对应普通 / 融合的 S0 原路径、S1 输入缓存、S2 指数缓存。每种路径各一次调用，BF16 4096×4096。这份采集只覆盖六条自研路径，PyTorch 参考在正式采集前计算，**报告里没有一个可供对比的 PyTorch profile 区间**；PyTorch 的正式无工具基线已补在第 47–48 页。

### Nsight Compute：第 19–21 页与第 34 页

1. 启动 **Nsight Compute (`ncu-ui`)**，选择 `File > Open`，或拖入 `.ncu-rep`。也可运行 `ncu-ui 报告路径`。依据：[Compute CLI Manual](https://docs.nvidia.com/nsight-compute/2023.2/pdf/NsightComputeCli.pdf#page=8)。
2. 在同一个 GUI 中同时打开 PyTorch 与自研报告。第 19 页比较两个 FP32 4096×4096 报告，第 20–21 页比较两个 FP16 8192×1025 报告。
3. 在 PyTorch 报告选中对应的 Softmax kernel result，点击 `Add Baseline`。切到自研报告中对应的 kernel，在 `Details` / `Raw` 查看对照值。
4. `Add Baseline` 绑定具体的一条 kernel 结果，不会自动替你选择同形状候选。基线默认只在当前 GUI 实例存活，需要时在 Baselines 窗口另存 `.ncu-bln`。依据：[Compute Baselines](https://docs.nvidia.com/nsight-compute/2023.2/pdf/NsightCompute.pdf#page=61)。
5. 优先看 `Speed Of Light`、`Memory Workload Analysis`、`Launch Statistics`、`Occupancy`。第 19–21 页历史报告用 `--set full` 采集，缓存版第 34 页仅采集上述 4 个 section。
6. 第 34 页的 6 条 launch 顺序为：普通 S0、S1、S2，然后融合 S0、S1、S2。S0 是 `compatible_block_kernel`；S1/S2 是 `compatible_smem_kernel`，通过 `Fused` / `CacheExp` 模板参数区分。需要比较缓存收益时，在同一报告把对应 S0 设为 baseline，再查看同一普通/融合组的 S2。

第 34 页没有采集 Scheduler、WarpState、SourceCounters 或 bank-conflict 专项。`Raw` 只展示已采集指标，换 GUI 或导入更多 section 不会补回缺失计数。依据：[Compute Raw](https://docs.nvidia.com/nsight-compute/2023.2/pdf/NsightCompute.pdf#page=60)、[Section 定义](https://docs.nvidia.com/nsight-compute/2023.2/pdf/CustomizationGuide.pdf#page=6)。

用于核对打开结果的 NCU 数值（均为带工具测量）：

| 对应页 | 实现与形状 | Duration μs | 线程数 |
| --- | --- | ---: | ---: |
| P19 | FP32 4096×4096 PyTorch | 103.840 | 1024 |
| P19 | FP32 4096×4096 Vectorized | 104.704 | 256 |
| P20 | FP16 8192×1025 PyTorch | 148.832 | 1024 |
| P21 | FP16 8192×1025 Vectorized | 43.168 | 256 |

FP16 两报告还有寄存器 39 / 27 每线程、occupancy 63.01% / 91.21% 等对照。这里的 Duration 不用于计算正式 3.71×。

## PPT 新增的 PyTorch 基线

### 第 46 页：原生算子

v1 基线调用是 `torch.softmax(x, dim=-1)`，输入为同形状、同 dtype 的 contiguous CUDA 张量，输出保持输入 dtype。实验为 RTX 4090、PyTorch 2.6.0+cu124。原生调用内部仍可能用 FP32 累积；这里的“保留 dtype”指没有额外构造 FP32 输入/输出张量。

FP16 8192×1025 的独立随机输入 validation 配对：

- PyTorch：**123.017282 μs**。
- Adaptive：**33.166561 μs**，实际选择 Vectorized / 256 线程。
- **123.017282 / 33.166561 ≈ 3.709076×**。

这组是无 profiler 的 CUDA Graph 设备计时。默认先预热 100 次，Graph 内捕获 20 次调用，5 批各回放 10 次，CUDA event 取批次中位数，共 1000 次测量调用。普通 Python API 另测 100 次墙钟耗时，不能直接套用 Graph 倍率。

tuning 与 validation 使用同一 315 形状网格，独立的是随机输入种子（20261205 / 20261206），不应描述为未见过的形状测试集。另一行 BF16 512×4096 的主矩阵 tuning 为 PyTorch 7.654400 μs、自研 Vectorized 6.338560 μs。两行分别在各自同轮数据内比较。

原始数据：[data/v1/kernel_results.csv](data/v1/kernel_results.csv)。测速代码：[source_reference/v1_benchmark_softmax.py](source_reference/v1_benchmark_softmax.py)、[source_reference/v1_common.py](source_reference/v1_common.py)。

### 第 47–48 页：缓存实验的参考区间

普通路径：`x.float().softmax(-1).to(x.dtype)`。

融合路径：`((x * scale) + mask).float().softmax(-1).to(x.dtype)`，x/mask 为 BF16，scale=1/√128，Scale 与 Mask 后各自保留 BF16 舍入。

因此这个 PyTorch 参考包含 dtype 转换，融合参考还包含 Scale / Mask；与第 46 页的原生算子口径不同，也不是完整 Attention/SDPA。PPT 列出全部 8 个目标形状的 PyTorch、S0、S2 绝对耗时，以及明确标注的“参考 / S2”比值。原 CSV 也保留 3 个回退形状。

计时为无 profiler、5 轮随机交错的 Graph GPU 中位数；每轮预热 10 次，Graph 内 inner=16/4/1（按大小选择），回放 40/10 次；普通 API 另测 30 次。S2 相对 S0 的普通 / 融合几何均值为 1.066× / 1.497×。

原始数据：[data/v3/operator_summary.csv](data/v3/operator_summary.csv)，定义：[source_reference/v3_benchmark_cache.py](source_reference/v3_benchmark_cache.py)。

### 第 49 页：Qwen 模型

Eager 是 Transformers 4.52.3 的 Qwen3 显式 Attention（PyTorch 算子链），包括 QK、Scale、Mask、FP32 Softmax、转回 BF16 和 PV。SDPA 使用 PyTorch `scaled_dot_product_attention`。它们均包含完整模型其他部分，不能与单个 Softmax 的 μs 直接比较。

PPT 分别列出 v2（128 / 512 / 2048 / 4096 输入）和 v3（2048 / 4096 输入）的 Eager、SDPA、自研 Fused 与 S2。固定 batch=1、输出 32 token，5 次端到端墙钟中位数。4096 输入的 Eager 记录为 OOM，不补值、不计算相对其加速比。各轮只在同轮比较。

原始数据：[data/v2/model_aggregate.csv](data/v2/model_aggregate.csv)、[data/v3/model_aggregate.csv](data/v3/model_aggregate.csv)。

## 文件完整性与范围

- `MANIFEST.json` 保存原始路径、页码图号映射、字节数、SHA256。9 份 Nsight 二进制报告按原字节复制，仅更改交付文件名。
- `SHA256SUMS.txt` 覆盖包内交付文件，可用于跨电脑复制后核验。
- `data/` 是原始 CSV、metadata 与截图导出证据，`source_reference/` 是基线定义代码摘存，不是可独立运行的完整工程。
- 本次整理使用共享盘已有的报告，没有重新采集 GPU profile，没有修改服务器环境，也没有上传 Git。
