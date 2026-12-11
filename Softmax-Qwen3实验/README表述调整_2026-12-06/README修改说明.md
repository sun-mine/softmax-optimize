# README 表述调整说明

已更新服务器 `/home/shipl/data/llm/softmax_op/README.md`。

- 按用户要求改为成果导向表述，突出最佳 3.71× 算子加速、S2 缓存收益、模型首 token 与端到端改善、数值回归结果。
- 删除指定提醒句及类似反复强调结论限制的措辞；使用基线定义、形状、精度、轮次和绝对耗时表描述实验条件。
- 删除外部挂载目录说明及其章节，保留项目内报告和 PPT 图号对应关系，章节重新编号为 1–11。
- 保留性能表格数据，9 个 Python/Bash 代码块逐字不变；数据表比较、语法检查与独立只读审查均通过。
- 服务器核验 39 个链接/报告路径全部存在，`git diff --check` 通过，Git 工作区仅 README.md 发生修改。

备份：`/home/shipl/data/llm/softmax_op/.runtime/readme_update_20261206_195100_30081946/README.before.md`。
最终 SHA256：`4491c5ac54ea60ff0eea511d642bd1741696feabe3a5b4801c12d18bcc7b39be`。
HEAD 保持 `0a26b5c05d10c562790136fedd73563b1d7fb14c`，本次没有 Git 提交/推送，没有 GPU 运行、依赖安装或环境配置修改。
