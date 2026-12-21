# 复核指南

在本分支根目录操作。GitHub 下载整个分支后先解压外层包；`results/` 下的 ZIP 保持原样。源码和 CSV 保留原始换行以支持逐字节校验。

## 一条命令核实 C10（推荐）

```bash
python -B verify.py
```

Python 3.10+ 标准库，无需联网、第三方数值库或 RCAIDE。请勿加 `-O`。脚本校验协议中的 20 个源码指纹与恢复代码，逐项读取原始 ZIP 和 SHA-256 索引，核对初始设计、逐步设计、已存预测和失败标签。对所有有效输入按原始 `weights_s × power_W` 重算电能，根据原生 SOC、双侧油门和质量重建可行性。最后在临时目录由[统计脚本](results/experiment_c_complex10/analysis/c10_summary.py)复算五张表，对照已发布结果；不运行优化或仿真。

应见 1,560 次评估、1 次失败、40 条轨迹、1,920 行记录。每组 12 个初始化 JSON 各被四种方法引用一次。ZIP 中 `seed_<seed>/init_01.json` 至 `init_12.json` 为共用初始化，`<method>_13.json` 至 `<method>_48.json` 为之后的独立决策。`job` 为任务，`row` 为优化器账本，`result.segments` 给出四个航段，`detail.forecast` 为两种 BO 选定设计的评估前预测。没有归档所有未选候选的真实响应。

`721000/Random_35` 的爬升未收敛，伴随 `solver/balance/energy` 标记。原检查拒绝 `energy`，运行中断；[恢复脚本](experiment_c_20261218/c10_resume.py)核对该原件指纹、已选设计和失败状态，保留计费、留空目标、继续缺失步骤。见[处理记录](results/experiment_c_complex10/interruption_721000/review.json)。不能把失败算成物理不可行或删掉重抽。

## 重画对照图、检查历史冻结接口

```bash
python -B results/experiment_c_complex10/analysis/redraw.py
python -B -m unittest discover -s tests -p test_frozen_v1.py
```

重绘脚本从已发布的表生成 `C10-redrawn.png` 和 `.pdf`，使用通用字体，允许与原图有排版差异。验证环境为 Python 3.12.7、NumPy 1.26.4、SciPy 1.13.1、Matplotlib 3.9.2、threadpoolctl 3.5.0、psutil 5.9.0。第二条检查的是旧冻结接口和合成断点恢复，不是重新执行 C10。`experiments/`、`examples/` 和 `tests/` 包含历次开发路径；部分历史实验依赖早期缓存及 Windows，不能将全部脚本视为当前主方法。

## 审阅与重跑的区别

`verify.py` 检查现有数据、源码一致性和统计，不重新求解流场，也不证明每步选到了采集函数全域最大值。若要复算单个设计，可在匹配环境读取原件 `job`，调用 `experiment_c_20261218.c4_problem.evaluate(job)`。外部 RCAIDE 提交为 `32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469`，需同时具备其 `VnV` 参考机和 FLOPS 翼重实现，文件指纹见 [protocol.json](results/experiment_c_complex10/analysis/protocol.json)。原有工作进程环境为 Python 3.11.9、NumPy 2.4.6、SciPy 1.15.3、threadpoolctl 3.8.0；这些版本号不是完整的 RCAIDE 环境锁。

完整在线重跑依赖 Windows 的进程绑定与原项目相邻的 RCAIDE 安装目录；路径见 [launch_v010.py](experiments/launch_v010.py)、[space_mda.py](experiment_c_20261218/space_mda.py)、[c4_run.py](experiment_c_20261218/c4_run.py)。此快照不分发外部求解器、私人环境路径、活动进程状态或日志。`protocol.json` 已删除解释器路径，不可直接代替在线启动器校验的 `manifest.json`。重跑需在独立副本准备环境及生成相符的 C4 清单后再生成 C10 清单。处理新失败应独立复核，不能套用本次特定故障的恢复脚本。

## 来源与完整性

[SHA256SUMS](SHA256SUMS) 记录本快照除清单本身以外的全部文件。C10 原始包内附逐条索引；旧阶段 `raw.zip` 与历史 `blocks.zip` 是分开封存的开发资料。根目录为本次研究快照，实际配置取自 C10 协议和原始记录，历史文档的运行说明仅反映各自形成时的环境。
