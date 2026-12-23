# AACBO V12｜12 核验证结果

**[实验结果与数据索引](results/v12-12core/README.md)** · [完整返回包](results/v12-12core/return.zip) · [SHA-256](results/v12-12core/return.zip.sha256) · [配对结果](results/v12-12core/analysis/paired.csv) · [工作机协议](confirm12/WORKSTATION.md)

两个锚点通过，576 次正式评价和八种策略的回放完成。主对照 Port 与 All 在 N10 的最佳可行电能逐对相同。下文为原有 C10 快照的历史说明。

## AACBO｜论文框架、实现与实验审阅

**Architecture-Aware Causal Bayesian Optimization · 架构感知因果贝叶斯优化**

独立研究快照 `paper/aacbo-v1-c10`。当前状态：v1.0 共享策略 + 九变量冷启动适配器，已完成 Experiment C 单工况十组配对开发验证（C10）。论文处于方法与证据审查阶段。

**研究问题**：同一飞机的不同离散设计方案遵循部分共同物理规律。如何在有限的多学科分析（MDA）预算下复用这些规律，同时保留分支差异，尽早找到低电能需求的可行设计？

| 先看什么 | 对应材料 |
|---|---|
| 论文逻辑、拟议贡献与证据边界 | [论文框架](paper/FRAMEWORK.md) · [给审阅者的任务](REVIEW.md) |
| 三层算法、物理图、数学定义和伪代码 | [方法与代码对照](paper/METHOD.md) · [核心库](aacbo/) · [九变量实现](experiment_c_20261218/c4_problem.py) |
| 实验设计、历史协议与未完成项 | [实验地图](paper/DESIGN.md) · [C10 协议](experiment_c_20261218/complex10.md) · [输入与源码指纹](results/experiment_c_complex10/analysis/protocol.json) |
| 实验结果、失败和反例 | [C10 报告](results/experiment_c_complex10/analysis/README.md) · [逐步轨迹及预测](results/experiment_c_complex10/analysis/trajectories.csv) · [开发消融](paper/development/) |
| 数据与复核 | [C10 全部原始航段 ZIP](results/experiment_c_complex10/AACBO_C10_raw.zip) · [原始索引](results/experiment_c_complex10/analysis/raw_index.csv) · [复核说明](REPRODUCE.md) |

## 已观察到什么

102 km、750 m 电动 Twin Otter 概念衍生机。机翼、电池与飞行参数联合优化；每组共享 12 个初始点，各方法再选 36 次。每个数值为十个种子上**截至第 48 次评估的最佳可行任务电能**均值 ± 样本标准差。

| 方法 | J / kWh ↓ | 初始化后可行数 |
|---|---:|---:|
| AACBO | 70.472 ± 0.240 | 109/360 |
| Mixed-variable BO | 71.732 ± 1.099 | 248/360 |
| GA | 73.359 ± 1.496 | 341/360 |
| Random Search | 74.955 ± 1.537 | 208/360 |

AACBO 在 9/10 组终点优于 Mixed BO，但主动可行率只有 30.28%。这两点需要一起解释。**单工况整体策略对比无法识别双假设的净贡献。** 旧小网格中有更简单的端点模型比等权更快，见[冷启动对照](results/cold_demo/summary.csv)。

![最佳可行电能、配对终点与可行性诊断](results/experiment_c_complex10/analysis/preview.png)

本分支无需检出其他分支即可核对 C10。根目录的 `examples/aacbo_v1.py` 是旧网格冻结入口；本轮使用 `experiment_c_20261218/c4_problem.py` 和 `c10_run.py`。`formal_v1/`、`paper_smo_20261217/` 与 `experiment_c_20261218/inputs/` 保留设计沿革，不能作为 C10 的实际运行清单。第三方 RCAIDE 需另行安装。
