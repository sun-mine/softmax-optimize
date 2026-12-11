# FastSoftmax / Qwen3 实验

CUDA Softmax 优化、离线自适应调度与真实 Qwen3-8B BF16 推理评估。实验入口位于 `/home/shipl/data/llm/softmax_op`，使用用户提供的 `/home/shipl/data/llm/Qwen-suggestion/Qwen3-8B` 权重。

该权重标识为 **Qwen/Qwen3-8B**（经过后训练），不是 Qwen3-8B-Base。本项目不下载或修改权重。

## 课程实验过程文档（2026-12-06）

新增 [课程实验过程 PDF](reports/课程实验过程/课程实验过程.pdf)、[可编辑 Markdown](reports/课程实验过程/课程实验过程.md) 和 [自包含 HTML](reports/课程实验过程/课程实验过程.html)。23页文档说明各轮优化、Nsight Systems / Compute 的采集与分析、数值修复、性能边界及复现步骤，含5幅工具导出页面截屏和3幅实测重绘图。截图类型在图注中明确，未冒充Nsight GUI截图。

原始工具报告、CSV、图片来源和校验清单见 `reports/课程实验过程/evidence/`。本次补采的v2 Systems时间线用于结构诊断，正式性能仍引用关闭Profiler的 `results/optimization_v2/`；本次没有改动算子实现或模型权重。

## 当前验收边界（2026-12-06 v2）

本轮新增 BF16 `compatible` CUDA 路径，对齐当前 PyTorch 2.6.0 中 FP32 Softmax 的数据分组、归约和最终 BF16 舍入，同时融合输入/输出转换；fused 进一步保留 scale 与 mask 的逐步低精度舍入。Qwen 的 `adaptive` 后端现在显式调用 `variant="compatible"`，通用算子的 `adaptive` 仍使用原离线 dispatch 表。compatible 的线程布局固定，不受 `block_size` 参数影响；其精确回归目标仅为本次 PyTorch 2.6.0 BF16 环境。

当前 559 项算子/模型归一化测试通过；短文本模型回归通过。128、512、2048、4096 Token Prefill、128 Token 后的 16 步强制解码及左 Padding 后的 8 步解码均通过原冻结阈值，已检查的 Logits 最大/平均误差为 0。Compute Sanitizer memcheck 为 0 errors，racecheck 为 0 hazards。Profiler 已验证执行新 CUDA 内核，未调用 PyTorch Softmax 回退。这些是指定环境和样本的实测结论，不是任意输入或跨版本的逐位一致保证。

最新证据在 `results/optimization_v2/`，说明在 `reports/优化记录-v2.txt`。其中 `acceptance.json`、`model_long_context_fixed.json`、`model_short.json`、`kernel_tests.xml` 记录验收，`performance_summary.json` 记录本轮性能。原 `results/` 顶层数据和既有 PDF/PPT 保留首轮 v1 结果，包括当时的真实长上下文失败；不能把 v1 的 470 次性能测量当作 v2 的性能。`attempt1_*` 保留本轮第一次尝试的失败，不作最终结论。

为确认构建不依赖本次临时加入的系统开发包，系统中的 `g++-12` 与 `libstdc++-12-dev` 已移除；随后使用项目内 GCC 12 编译器、头文件及链接库副本重新构建，353 项测试在 1.34 秒内全部通过。项目内工具链用于构建；执行时继续复用既有兼容的 Conda/CUDA 运行库，未修改这些运行库。实测 Conda 的 `DT_RPATH` 优先，`/proc/self/maps` 中加载的仍是原 Conda `libstdc++.so.6.0.29`，因此不通过 `LD_PRELOAD` 强行改变现有运行时。`scripts/env.sh` 负责选择项目内构建工具并把缓存与临时目录固定在项目内。

## 首次初始化

Ubuntu 主机可在不使用 `sudo`、不执行 `apt install` 的情况下初始化项目工具链和测试环境：

```bash
cd /home/shipl/data/llm/softmax_op
bash scripts/bootstrap_local.sh
source scripts/env.sh
```

脚本通过 `apt-get download` 获取 amd64 的 `gcc-12`、`g++-12`、`cpp-12`、`libgcc-12-dev`、`libstdc++-12-dev` 和 `libstdc++6`，逐包核对并确认 C++ 链接库目标可解析后解压到 `.toolchain/`。每次运行都使用全新的下载 staging 目录，工具链与虚拟环境全部验证成功后才清理旧版本，避免多个旧版本同名包混合解压。脚本还会以已有 `/home/shipl/data/conda/envs/llama_factory/bin/python` 创建 `.venv --system-site-packages`，在项目虚拟环境中安装固定的 `pytest==9.2.0`、`iniconfig==2.3.1`、`pluggy==1.7.0`、`tomli==2.5.0` 及 pytest 正常解析出的依赖，不会升级或修改原 Conda 环境。基础 Python 可显式覆盖：

```bash
SOFTMAX_BASE_PYTHON=/path/to/python bash scripts/bootstrap_local.sh
```

CUDA Toolkit、PyTorch、Transformers 及模型推理依赖仍从所选基础 Python 环境复用，脚本不下载 CUDA、PyTorch 或模型权重。`.toolchain/`、`.venv/`、`.cache/`、`.runtime/` 和其他大缓存均位于项目内且已排除在 Git 跟踪之外。

## 运行

```bash
cd /home/shipl/data/llm/softmax_op
source scripts/env.sh
python setup.py build_ext --inplace
python -m pytest tests/test_correctness.py -q
python benchmarks/benchmark_softmax.py --suite full
python benchmarks/tune_qwen_shapes.py
python tests/test_model_output.py --backends adaptive,fused --dispatch-table results/dispatch.json --decode-steps 16 --report-path results/model_custom_correctness.json
FASTSOFTMAX_DISPATCH_PATH=results/dispatch.json python benchmarks/benchmark_attention.py
python benchmarks/benchmark_qwen3.py --dispatch-table results/dispatch.json --batch-sizes 1,2,4,8 --output-lengths 32,64,128,256 --warmup 3 --repeats 10 --output-prefix results/model
```

`--matrix axes`（默认）分别扫描输入长度、batch 和输出长度，共 12 个模型配置。当前数据使用默认 axes；完整笛卡尔积可通过 `--matrix cartesian` 开启，会显著延长运行时间。`--quick` 仅用于流程检查。

## 首轮实测结果（v1 历史数据）

- 315 个通用形状：Adaptive Graph 设备时间几何平均 1.032×，149 个更快；最高 3.709× 出现在 FP16 8192×1025。普通 API 调用中位加速比 0.524×，说明调度开销仍是限制。
- 模型 12 个分轴配置、四后端，共 470 次成功正式测量。混合进程中的 Eager/4096 输入发生一次 warmup OOM，原始失败记录保留；它不表示所有 24GB 环境必然失败。
- 在能与 Eager 配对的 11 个配置中，Adaptive/Fused 的 E2E 几何平均加速比为 1.022×/1.031×，配对中位数仅 1.009×/1.014×；长输入仍落后 SDPA。性能结论同时受上文模型数值验收边界约束。
- Nsight Compute 六组同形状对照和 Nsight Systems 四后端时间线均已保存。Profiler 数据只用于归因，正式延迟来自关闭 Profiler 的独立测量。

`results/acceptance.json` 区分“实验执行完成”和“数值验收通过”。完整重跑可用 `WITH_NVIDIA_PROFILERS=1 bash scripts/run_all.sh`；该全套流程还包含 SDPA 独立数值对照，不保证全部后端通过；它不会吞掉任何冻结阈值失败。本轮自研 v2 验收请读取 `results/optimization_v2/acceptance.json`。首轮报告入口是 `reports/实验报告.html`，历史 PDF 和 PPT 位于同一目录；本轮追加记录在 `reports/优化记录-v2.txt`。

交付包中的大型 Profiler 原始文件单独压缩在 `reports/profiler_raw.tar.gz`。从项目根目录执行 `tar -xzf reports/profiler_raw.tar.gz` 可恢复 Torch trace、Nsight Compute `.ncu-rep`、Nsight Systems `.nsys-rep` 和 SQLite 原始活动记录，再执行 `python scripts/analyze_profiling.py` 重建统计与图表。小型实测数据保留在本地项目目录；大型原始证据随交付压缩包保存。

本次本机产生的临时文件已经归档到项目内 `.local_archive/`；从外部临时位置收回的 14 项本次条目位于 `.runtime/recovered_external/`，包括本次 pip 条目、3 个空锁文件和工具链测试项。最终交付已从公共交接目录移至本项目 `reports/交付文件/`。GitHub 上传已取消，本项目未执行远程推送；交付以本地项目目录中的报告、答辩材料、验收记录和完整实验包为准。

## 实现与契约

- `csrc/kernels.cu` 包含 Naive、Block、Warp、Vectorized、Online 与 Fused 内核。Warp 对 N≤1024 使用寄存器驻留，长行转用 Block 路径；线程调度与回退均可检查。短行 Warp 每block最多256线程，线程扫描表另列 effective_block_size，512/1024请求是256的重复测量。向量路径遇到输入storage offset与输出对齐不一致时回退Block。
- `fastsoftmax.softmax(x, variant='adaptive')` 支持最后一维、连续 CUDA FP32/FP16/BF16 输入，最大 N=16384。半精度计算在 FP32 中归约，结果写回输入类型。
- `fused_softmax(scores, mask, scale)` 接受 `[B,H,Q,K]` 和可广播 additive mask，按照 Eager 的低精度 scale 舍入、mask 加法舍入、FP32 softmax 顺序计算。
- 全 `-inf` 行返回 NaN，全 `finfo.min` 行按 PyTorch Eager 得到均匀分布。这是与 Eager 一致的全屏蔽行语义，未引入全屏蔽行返回零的新语义。
- 不支持的设备、布局、类型或需要梯度时由 Python API 回退；显式指定某个 CUDA variant 时会严格检查，避免 benchmark 静默测到回退路径。
- 使用当前 CUDA stream 和 device guard；本扩展用于推理，训练走 PyTorch。
- `results/dispatch.json` 按 GPU 名、dtype、M、N 精确匹配，运行时无在线调优。通用算子表按 Graph GPU 时间选择；Qwen 专用形状按实测 API 时间覆盖选择。未命中使用确定性默认路径。
- Qwen 的接入位于 `models/qwen3.py`，通过可恢复上下文切换 eager 函数，保留 GQA、RoPE、KV Cache 与原有 mask 生成。该上下文的模块补丁是进程级实验接口，不作为并发多模型服务 API。

## 计时与正确性

`kernel_results.csv` 中 `gpu_us`/`graph_gpu_us` 表示 **CUDA Graph 热缓存稳态设备时间**，五批取中位数。`eager_event_us` 是普通 Python 循环的 CUDA Event 时间（包含提交间隙），`api_us` 是同循环同步后的墙钟平均时间。Graph 回放会先污染输出并检查回写，防止空图假加速。

算子有效带宽按 `2*M*N*sizeof(dtype)/t` 计算，是逻辑输入输出带宽，不能作为实际 DRAM 带宽。融合归一化与完整 `scale+mask+FP32 softmax+cast` 比较；完整 Attention 对照包括 GQA K/V 展开，与当前 Transformers 4.52.3 路径一致。

模型 TTFT 包含 prefill、最后位置 logits、argmax 与同步；TPOT 包含后续 `output_length-1` 个逐 token 解码步骤；固定生成长度、忽略 EOS，各次使用新 Cache。基准复用同一模型，四组轮换顺序，正式测量关闭 profiler。B1 同时消除了原始 BF16→FP32→BF16 的显式中间张量，不应把全部收益只归给归约算法。

小语料 PPL 只用于输出回归，不是 WikiText 等标准语料的模型质量评估。SDPA 是独立数值对照，原始冻结阈值结果保存在 `model_correctness.json`；不能因它的数值差异而修改自研算子的验证标准。

## 性能分析

```bash
source scripts/env.sh
python profiling/profile_model.py --input-length 1024 --phase prefill --output-dir results/profile_prefill
python profiling/profile_model.py --input-length 1024 --phase decode --decode-tokens 16 --output-dir results/profile_decode
sudo bash profiling/profile_kernel.sh --variant vectorized
bash profiling/profile_model.sh
```

PyTorch Profiler 的 Amdahl 分析只累计 `DeviceType.CUDA` 物理事件，避免将 CPU 算子的 GPU 归因与真实 kernel 时间重复相加。Nsight Systems 使用独立的无 Torch Profiler workload，避免 CUPTI 同时占用。管理员权限仅用于 Nsight Compute 的性能计数器读取。

## 文件

- `tests/`：逐内核数值、非默认 stream、CUDA Graph、模型输出及长上下文测试。
- `benchmarks/`：全网格算子实验、线程数扫描、Qwen 精确形状调优、完整 Attention 和模型实验。
- `results/`：原始重复样本、CSV、调度表、真实环境、测试日志、Profiler/Nsight 数据与图表。
- `reports/`：最终课程报告、答辩材料和 `交付文件/` 本地交付包。
- `requirements.txt`：核心依赖版本；`results/environment_full.json` 含实际完整环境。

原机虚拟环境基于已有 `llama_factory` 环境的只读系统包创建，新安装的测试包位于本项目 `.venv`。同机重建优先运行 `scripts/bootstrap_local.sh`；迁移到其他机器时，应准备兼容的 Python 3.10、PyTorch/CUDA 基础环境，再重新运行初始化脚本并编译本扩展。不要把已编译 `.so` 复制到不同 PyTorch/CUDA ABI 环境。
