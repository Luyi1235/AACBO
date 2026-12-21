# AACBO：从物理变量到下一次 MDA

以下针对 C10。代码中的 `terminal` 是本次目标，`reserve` 表示违反量，正值为不可行。未使用旧网格的 `terminal + gap`、历史残差标定或主动辨识。

## 1 设计方案和物理图

令 $d$ 为电芯方案 NMC 或 LFP，$x\in\mathcal X_d$ 为允许的并联数与机翼、飞行变量。矩形翼的外翼收缩起点无物理意义，搜索编码置零，送入求解器为 `None`。并联数按分支选择合法档位。翼形类别不是第三个残差分支。

```mermaid
flowchart LR
    D[电芯和并联数] --> K[电池包质量]
    D --> C[标称容量]
    G[主翼几何] --> A[学习非电池质量]
    A --> M[总质量]
    K --> M
    M --> W[质量约束]
    M --> X[动压面积与诱导特征]
    G --> X
    V[速度与爬升率] --> X
    X --> J[任务电能 J]
    G --> J
    V --> J
    X --> T[油门约束]
    V --> T
    C --> U[J/C 减 0.35]
    J --> U
    U --> R[SOC 约束]
    U --> B[分支修正]
    V --> B
    D --> B
    B --> R
```

该图用于预测，箭头表示代理的计算关系。给定设计，由 RCAIDE 独立求解实际物理响应。四个航段按求解器时间积分权重 $w_{si}$ 累计功率（W），单位换算为 kWh：

$$
J=\frac{1}{3.6\times10^6}\sum_s\sum_i w_{si}P_{\mathrm{pack,out},si}.
$$

约束分别是 $m-5670\le0$、$0.65-\min SOC\le0$、$\max(-u_{\min},u_{\max}-1)\le0$，油门取全程双侧。有效且不可行的评估仍给出学习标签。失败只影响求解可用性，不作为回归数据。

## 2 在端口保留两种可解释的共享假设

令 $z$ 为电能端口的物理特征。以 $s=V/64.5$、$a=S/39$、$b=AR/10$ 归一化，前两项为 $s^2a-1$ 和 $(m/5670)^2/(s^2ab)-1$，对应寄生阻力与诱导阻力趋势。另有爬升、速度曲率、$1-\lambda$、$\eta(1-\lambda)$、扭转弧度、面积比及展弦比偏差。它们是物理启发的基函数，不是完整气动方程。$\phi(z)=(1,z^\top)^\top$。

$$
H_S:\ f_d(z)=\phi(z)^\top\beta_S+r(z),\qquad
H_R:\ f_d(z)=\phi(z)^\top\beta_R+r_d(z).
$$

每种假设内部各方案共享趋势系数，两套假设分别条件化。$H_R$ 的不同分支残差先验独立，仍可通过趋势传递信息。若趋势先验协方差为 $\Sigma$，端口协方差为 $\phi(z)^\top\Sigma\phi(z')+k(z,z')q(d,d')$，其中 $q_S=1$、$q_R=\mathbf1[d=d']$。残差采用 Matérn 5/2。给定相同父节点输入和历史后，预测为

$$
p=\tfrac12p_S+\tfrac12p_R,\qquad
\operatorname{Var}(J)=\tfrac12(\sigma_S^2+\sigma_R^2)+\tfrac14(\mu_S-\mu_R)^2.
$$

等权表示不按当前算例调节两种结构的比例。它不是物理常数、模型后验概率或已证最优权重。先平均核再拟合单个 GP，通常得不到相同预测。**仅电能端口等权**。非电池质量与油门各自共享；SOC 修正用分支独立 GP（在线均值和标准差由该条轨迹的有效样本汇总）。

冷启动取 $U=0.35(C_{\min}+C_{\max})/2$，$w=19/64.5$，残差标准差 $Uw^2$。截距先验标准差为 $U$，斜率标准差为 $\max(U,Uw^2/s_j)$，其中 $s_j$ 是实现中的 `spans`，并非每一项都是真实物理极差。核尺度、正则项与特征仍含建模选择，不能称为无参数。约束修正标签为 $\delta=(0.65-\min SOC)-(J/C-0.35)$；预测时 $g_{\rm SOC}=J/C-0.35+\delta$。原生 SOC 负责最终判定。

## 3 根据联合样本选点

有可行历史时，$J^+$ 为最佳可行观测。沿图传播同一组 128 个扰动 Sobol 样本，联合评估改进和约束：

$$
\alpha(x,d)=\widehat p_{\rm valid}(x,d)\frac1{128}\sum_{i=1}^{128}
(J^+-J_i)_+\,\mathbf 1[\max_j g_{ij}\le0].
$$

没有可行历史时去掉改进因子。求解可用率采用编码空间中的平滑估计 $(1+\sum_i w_i I_i)/(2+\sum_i w_i)$，$w_i=\exp[-\|e-e_i\|^2/(2\cdot0.35^2)]$，$I_i$ 表示求解有效。它不同于物理可行率。主分数并列时再看辅助分数和离已访点的距离。候选间使用公共随机数计算逐点采集值，不作联合多点采集或前瞻。

```text
每个种子先在 NMC、LFP 各取 6 个分层设计并做 MDA
各算法复制相同初始账本，随后互不交换结果
重复到第 48 次：
  从本轨迹有效观测构造标签，按物理图分别拟合节点
  生成合法、未访问的候选，传播样本，计算联合改善分数
  按分支局部细化至多两轮；总候选预算 512
  记录所选设计及评估前预测；运行一次 MDA；追加状态与可用观测
返回已观测的最佳可行设计，或报告无可行解
```

## 源码导航

| 需要检查的内容 | 实际文件及符号 |
|---|---|
| 输入、初始化、物理特征与基线 | [c4_problem.py](../experiment_c_20261218/c4_problem.py) 的 `initial / job / evaluate / record / heuristic / graph / propose` |
| 趋势、固定预测混合 | [trend](../examples/trend_otter.py) · [fixed_terminal_pair](../examples/layer2_otter.py) · [Effects](../aacbo/effects.py) |
| 条件化与图传播 | [gp.py](../aacbo/gp.py) · [graph.py](../aacbo/graph.py) 的 `Graph.fit / Posterior.sample` |
| 合法域、可用率和一步约束 EI | [space.py](../aacbo/space.py) · [search.py](../aacbo/search.py) 的 `usability / acquisition / select` |
| 航段、几何、质量与积分 | [space_plan.py](../experiment_c_20261218/space_plan.py) · [space_mda.py](../experiment_c_20261218/space_mda.py)；Complex 在 `c4_problem.evaluate` 覆盖设置 |
| 调度、BO 预测、故障恢复 | [c4_run.py](../experiment_c_20261218/c4_run.py) · [c10_run.py](../experiment_c_20261218/c10_run.py) · [c10_resume.py](../experiment_c_20261218/c10_resume.py) |
| 通用接口、旧冻结适配器 | [optimizer.py](../aacbo/optimizer.py) · [aacbo_v1.py](../examples/aacbo_v1.py)；C10 直接调用 `select` |
