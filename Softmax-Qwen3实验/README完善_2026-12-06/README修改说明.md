# Softmax 项目 README 完善记录

更新时间：2026-12-06T10:56:19.718441+00:00。

已实际更新服务器 `/home/shipl/data/llm/softmax_op/README.md`。共享盘的 [README.md](README.md) 与服务器文件 SHA256 相同。

## 本次修改

- 将最新状态更新为 v3 缓存实验候选，梳理 v1 通用内核、v2 数值兼容与融合、v3 S1/S2 缓存演进，保留早期长上下文失败记录。
- 补齐原生 PyTorch Softmax、含精度转换的 PyTorch 参考路径、Qwen Eager 和 SDPA 的定义与绝对耗时；明确 3.709× 是最佳单算子 Graph 案例，1.497× 是缓存融合相对同轮原融合的几何均值。
- 补充最新模型总耗时/TTFT、4096 Eager OOM、SDPA 仍更快，以及 789 项历史验收和模型最后位置 logits、126 标签烟测的准确边界。
- 完善 API、回退条件、缓存启用形状、进程全局 Qwen 补丁限制，避免把正确性通过误当成候选内核实际运行。
- 补齐环境初始化、构建、回归、Sanitizer、路由验证、模型验证、性能与 Nsight 命令；增加失败即停和日志保存，将测速输出移到新子目录，避免覆盖模型验收引用的 probe。
- 增加 Nsight 分析步骤、PPT 页码/图号与原始报告映射、共享盘最新 50 页 PPT 位置、官方论文/源码/工具资料入口。

## 验证

- 独立只读审查分别核对 CLI/API 契约与结果证据，发现的复现目录覆盖、失败处理及准确性措辞问题均已修正。
- 逐项校对 48 个算子耗时单元格、8 行模型结果；核算两组 v1 加速比。
- 对 8 个 Bash 代码块执行 `bash -n`，对 1 个 Python 代码块执行 AST 语法解析。
- 在服务器检查 39 处相对链接/原始报告路径，全部存在。
- 服务器 `git diff --check` 通过，最终 Git 工作区只显示 ` M README.md`。HEAD 仍为 `5556ffbc4a303400a457f135416869ea34b9d219`，没有提交或推送。
- README 写回后重新读取并核验 SHA256：`5596e63d42459c3fe4d9747fc54a8bf43fe1f8eb86f2d0277abd4316c0dc36c5`。
- 本轮是文档更新，未重跑 GPU 测试、性能基准或 profiler；文中的 789 项通过和模型结果引用既有验收证据。

## 文件位置与回退

- 服务器原文备份：`/home/shipl/data/llm/softmax_op/.runtime/readme_update_20261206_185619_017ad0bb/README.before.md`。
- 共享盘原文：[README.before.md](README.before.md)；更新后：[README.md](README.md)；差异：[README.diff](README.diff)。
- 静态核验：[static_validation.json](static_validation.json)；服务器核验：[remote_validation.json](remote_validation.json)。
- 只读源代码/证据快照保存在本目录 `remote_snapshot/` 和 `remote_snapshot.tar`，用于审查溯源。

本次新文件仅写入共享盘本交接目录及服务器项目内的 `.runtime/readme_update_.../`。没有安装或下载依赖、修改模型、调整 shell/系统环境变量配置、写入 GitHub 凭据或上传 Git。
