> **历史资料**：请先看[当前论文框架](../paper/FRAMEWORK.md)和[版本对照](../paper/DESIGN.md)。本文记录当时的计划或冻结定义，不能用作 C10 的执行配置。

# AACBO 1.0.0 冻结记录  |  2026-12-14

本地标签 `aacbo-v1.0.0`。版本范围为优化器、Twin Otter 网格适配器、输入协议及回归检查。正式对照运行器与外部 RCAIDE 安装单独管理。历史脚本仍保留供审计，正式入口只有 `examples.aacbo_v1.optimizer(km, seed, checkpoint=None)`。代码冻结后任何算法修改需另起版本并列出差异。

## 数学约定

对于同一端口输入 x 和方案 d，H_S 使用 φᵀβ+r(x)，H_R 使用 φᵀβ+r_d(x)。两者分别拟合，共享指各自模型内的不同方案共享。终端预测固定为 p=.5p_S+.5p_R，方差为 (σ²_S+σ²_R)/2+(μ_S−μ_R)²/4。后验随观测更新，权重不更新。该式描述预测分布混合，不能解释为通过数据估计出的模型后验概率。

φ=(1,s²−1,m²/s²−1,(h−1)600/(1000L),(s−1)²/w)。s、m、h 分别为速度、总质量、爬升率除以各自域中点，w 为速度全跨度除以中点，L 为航程 km。趋势先验标准差起点 U 为标称容量中点的 35%，残差标准差为 U×0.013101397732592125，依据 results/residual_v011/fit.json 的 97、109 km 开发校准。各非恒定特征斜率标准差至少为残差标准差除以该特征已知跨度。原航空回放按航程留一校准，正式版四航程共用上述常数，开发成绩不能直接记为 v1.0 正式结果。

仅 terminal 等权。throttle_excess 共享，gap 在共享与独立之间按证据更新，soc_delta 独立。按机制图逐样本计算 energy=terminal+gap，reserve=energy/capacity−.35−soc_delta，overweight=电池质量+4127.804798157522−5670。三个约束均要求 ≤0。一步选点有可行历史时最大化 P(返回有效)×E[(当前最佳−energy)₊ I(可行)]，无可行历史时最大化 P(返回有效)×P(可行)。并列时按 aacbo/search.py 的次级分数和距离排序。无前瞻、无主动辨识。

## 恢复与核验

解压源码包并在根目录运行下列命令。分析环境 Python 3.12.7，NumPy 1.26.4，SciPy 1.13.1，threadpoolctl 3.5.0。输入清单生成不需要求解器。全仓历史测试另需开发环境和部分开发归档。

```python
from examples.aacbo_v1 import optimizer
opt = optimizer(96, 6100)
print(opt.ask()['design'])  # 只生成第一点
```

`python -B -m formal_v1.plan` 仅重建协议与初始点。源码包内 `python -B verify.py` 检查文件摘要和四个航程的首次请求。实际接入时将请求交给求解器，用 `opt.tell(req['id'], **adapt(row, km))` 记录，adapt 来自 examples.otter。每条轨迹使用独立检查点。
