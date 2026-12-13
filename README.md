# AACBO — Architecture-Aware Causal Bayesian Optimization

> **当前研究入口（2026-12-13）：[算法状态、实验与待解决问题](HANDOFF.md)**。以下早期项目说明保留作背景；当前算法尚未冻结。

**面向层次化混合变量飞行器多学科设计的构型感知因果贝叶斯优化**

*Architecture-Aware Causal Bayesian Optimization for Hierarchical Mixed-Variable Multidisciplinary Aircraft Design*

> Research proposal · v0.1 · 2026-12-13
> 当前为研究方案与算法设计阶段，尚未完成算法实现、实验验证或穷尽式新颖性排查。

## 1. 面向什么问题

飞行器概念设计涉及气动、重量、推进、能源与任务性能之间的多学科关系。设计空间同时包含连续几何和尺寸变量、序数变量、类别变量，以及由上层构型控制的条件激活变量。传统混合变量 BO 通常学习设计变量到系统目标的整体响应，未必能充分利用一次完整 MDA 产生的中间物理信息，也未必能识别不同构型之间可复用的局部物理机制。

**核心科学问题：如何在离散构型与连续变量协同优化过程中，利用构型依赖的物理机制，实现跨学科、跨构型知识迁移与系统级不确定性传播，从而提高有限 MDA 预算下的优化能力？**

首个工程算例使用 RCAIDE 中的 X-57 Mod II 参考飞机及扩展候选构型，继承已有的层次化混合设计空间（17 个连续变量、7 个离散变量）。连续变量包括翼面积、展弦比、推进器尺寸等；序数变量包括推进器数量和桨叶数量；类别变量包括推进布局、翼型、尾翼布局、增升装置、翼梢小翼状态。具体合法域及条件激活规则以现有代码为准。

目标为完整任务能耗最小化，同时满足工程约束与仿真有效性要求。设离散构型为 $d$、连续变量为 $x$，则

$$
\Omega=\bigcup_{d\in\mathcal D_{\mathrm{valid}}}(\{d\}\times\Omega_c(d)).
$$

$$
\min_{(d,x)\in\Omega} E_{\mathrm{mission}}(d,x),\qquad g_k(d,x)\leq0,\quad s(d,x)=1.
$$

其中 $s$ 表示分析是否成功返回有效结果。第一版保留完整 RCAIDE 任务级 MDA，使用现有 VLM、重量估算、BEM、电推进与能源网络、任务段分析等模型；暂不引入高保真 CFD/FEA、多保真选择或 Multi-stage BO 调度。

## 2. 领域研究基础

| 研究方向 | 已有能力 | AACBO 拟研究的区别 |
| --- | --- | --- |
| CBO / MCBO | 因果干预、机制概率模型和图上的不确定性传播 | 构型条件化机制与跨构型机制共享 |
| cCBO | 约束因果优化 | 条件变量、工程约束、隐藏仿真失败 |
| BOFN | 中间函数响应建模、函数网络后验传播 | 架构变化下的机制激活及不变性 |
| Partial Evaluation / Multi-stage BO | 部分评估、计算阶段选择 | 后续融合；第一版保留完整 MDA |
| Hierarchical mixed-variable BO | 混合核、层次空间、构型合法性 | 分离变量层次图和物理机制图 |
| Cross-intervention CBO | 干预间信息共享 | 构型变化下的机制共享、差异与负迁移 |
| S-LSBO | 结构化潜空间与混合变量 BO | 从统计构型相似性转向机制级知识迁移 |

重点文献：

1. Aglietti et al. (2020). [Causal Bayesian Optimization](https://proceedings.mlr.press/v108/aglietti20a.html). AISTATS.
2. Sussex, Makarova & Krause (2023). [Model-based Causal Bayesian Optimization](https://arxiv.org/abs/2211.10257). ICLR.
3. Aglietti et al. (2023). [Constrained Causal Bayesian Optimization](https://proceedings.mlr.press/v202/aglietti23a.html). ICML.
4. Astudillo & Frazier (2021). [Bayesian Optimization of Function Networks](https://arxiv.org/abs/2112.15311). NeurIPS.
5. Buathong et al. (2024). [Bayesian Optimization of Function Networks with Partial Evaluations](https://proceedings.mlr.press/v235/buathong24a.html). ICML.
6. Buathong & Frazier (2025). [Fast Bayesian Optimization of Function Networks with Partial Evaluations](https://proceedings.mlr.press/v293/buathong25a.html). AutoML.
7. [Hierarchical system architecture optimization](https://doi.org/10.1007/s10898-024-01443-8).
8. [Hierarchical design space modeling](https://doi.org/10.1007/s00158-026-04249-2).
9. [Partitioned Surrogates and Thompson Sampling for Multidisciplinary Bayesian Optimization](https://arxiv.org/abs/2408.08691). 2024 preprint.
10. [Transferring Information Across Interventions in Causal Bayesian Optimization](https://arxiv.org/abs/2606.01457). 2026 preprint.
11. [RCAIDE: A multidisciplinary analysis toolbox for aircraft design and flight simulation](https://doi.org/10.1016/j.ast.2026.112328).
12. [Multi-stage Bayesian optimisation for dynamic decision-making in self-driving labs](https://doi.org/10.1039/D5DD00572H).

### 新颖性边界

机制 GP、函数网络传播、层次核及跨干预迁移均已有相关工作，不能单独作为首创贡献。AACBO 拟研究的是这些方向在构型依赖物理机制与层次化混合变量航空 MDO 中的交叉问题。物理数据流不自动等价于结构因果模型；若所有设计变量均为可控根节点，设计赋值与根节点干预可能等价。必须通过机制不变性、干预预测、跨构型迁移以及与使用相同中间信息的 BOFN 基线比较，检验独立的因果贡献。若无法证明额外因果价值，应如实定位为构型感知函数网络 BO。正式论文前仍需进一步排查最近邻研究。

## 3. 我们的实现方式

```mermaid
flowchart TD
    A[层次化混合设计空间] --> B[合法构型与激活连续变量]
    B --> C[构型条件化物理机制图]
    C --> D[共享与构型特有机制 GP]
    D --> E[系统级目标与约束后验]
    E --> F[混合变量采集函数优化]
    F --> G[完整 RCAIDE MDA]
    G --> H[中间机制数据与目标约束]
    H --> D
```

### 3.1 两类结构图与数据接口

设计空间层次图 $G_D$ 描述变量激活、合法域与构型约束；物理机制图 $G_C(d)$ 描述当前构型下实际有效的物理模块和依赖关系。离散变量可以作为普通物理输入，也可以控制机制激活或模型切换，并非所有离散变量都改变图拓扑。第一版使用已知机制结构；将具有稳定、可重复收敛解的内部反馈环封装为复合机制，具体依赖必须通过代码审计确认。

| 模块 | 拟记录的中间输出 |
| --- | --- |
| 几何 | 实际几何、构型激活状态 |
| 气动 | 升阻系数、气动力、升阻比 |
| 重量 | 机翼重量、起飞重量、收敛状态 |
| 推进 | 推力、扭矩、效率、轴功率 |
| 能源 | 电功率、电池状态、SOC |
| 任务 | 任务段状态、段能耗、总能耗 |
| 布局修正 | 滑流速度、吹流覆盖、修正量（若可读取） |
| 约束与失败 | 原始约束、仿真有效性、失败原因、耗时 |

第一版不修改物理求解流程，只扩展数据输出接口。已知且低成本的方程优先直接计算，而非无必要地建立 GP。具体字段、单位、激活规则和模块依赖均待代码核查。失败惩罚值不得混入真实物理能耗训练数据。

### 3.2 构型条件化机制与跨构型共享

设第 $j$ 个机制的实际输入为 $u_j$，包括局部设计变量和上游物理响应，构型条件化结构方程为

$$Y_j=f_{j,d}(u_j)+U_j.$$

在确定性分析中不人为添加物理随机扰动，GP 后验主要表达有限样本导致的认知不确定性。对于输入、输出语义可对齐且具备共享依据的机制，拟采用

$$f_{j,d}(u)=f_j^{\mathrm{shared}}(u)+\delta_{j,d}(u).$$

若共享项与差异项的 GP 先验独立，可采用候选混合核

$$k_j((u,d),(u',d'))=k_j^s(u,u')+k_j^r(u,u')k_j^{\mathrm{arch}}(d,d').$$

该分解属于待验证的算法假设。构型特有节点应单独建模；共享程度随物理机制而变化，且需要学习或检验机制不变性并控制负迁移。例如两个推进布局可能共享重量规律，却具有不同布局修正机制。核心研究不是简单拼接混合核，而是建立有物理依据的机制级共享规则。

### 3.3 离散变量与连续变量处理

不强制将离散变量映射为连续潜变量。

| 变量类型 | 建模方式 | 搜索方式 |
| --- | --- | --- |
| 连续 | 局部机制输入，Matérn 等核 | 合法连续子域内优化 |
| 序数 | 保留物理数值及顺序的距离核 | 仅允许离散等级 |
| 类别 | Hamming 核或正半定的类别相关核 | 合法类别选择 |
| 条件变量 | 激活掩码、层次核或统一特征映射 | 仅在激活时搜索 |
| 结构控制变量 | 控制有效机制及共享关系 | 合法构型生成 |

每个机制只输入其实际依赖的变量，核设计需验证正半定性及非激活变量不变性。每轮 BO 联合求解

$$(d^*,x^*)=\arg\max_{d\in\mathcal D_{\mathrm{valid}},\,x\in\Omega_c(d)}\alpha(d,x).$$

实现时采用合法离散构型池生成、连续候选批量筛选、对高分及保留探索构型进行连续精细优化、比较所有保留候选。每轮均可重新选择构型，不是先固定构型再完成尺寸优化。筛选为近似搜索，需检验探索能力及计算开销。

### 3.4 干预与系统级后验传播

设计者可改变构型和有效设计变量，定义合法干预为 $\operatorname{do}(d=d^*,x_{A(d^*)}=x^*)$。气动阻力、机翼重量、功率与 SOC 等内生响应不能被任意指定，应由物理机制产生。在经确认的宏观无环图或收敛复合模块图上，使用后验函数采样和 Monte Carlo 传播，保持共享机制的抽样一致性，得到任务能耗和约束的联合后验。通过合法构型切换检验机制变化及干预效果预测。

### 3.5 约束采集函数

存在已验证可行解时，第一版可使用机制后验诱导的约束期望改进：

$$\alpha_t(d,x)=\mathbb E_t[(E_{\mathrm{best}}-E(d,x))_+\mathbf 1\{g_k(d,x)\leq0,\forall k\}\mathbf 1\{s(d,x)=1\}].$$

尚无可行解时先以可行性或约束违反程度引导搜索。单独建模显式约束和仿真有效性；已失败但部分物理响应有效的数据须经核查后使用。

## 4. 验证体系

| 层级 | 算例 | 验证目的 |
| --- | --- | --- |
| Level 1 | 已知结构方程的混合变量因果算例 | 机制激活、干预真值、共享机制、负迁移 |
| Level 2 | 解析电动飞机模型 | 物理机制与优化能力；人工多模态项单独检验 |
| Level 3 | RCAIDE X-57 任务级 MDA | 真实分析链、混合构型、任务能耗与可行性 |

对照：随机搜索、Mixed-GA、One-hot GP-BO、RF-BO、S-LSBO、层次化 GP-BO、信息匹配的 BOFN、混合变量适配的 MCBO、多任务/迁移 GP-BO。统一合法空间、初始样本、真实评估预算与实验种子，说明基线适配。

指标：最优可行任务能耗及收敛轨迹、可行率、达到目标所需 MDA 次数、适用时的 regret/AUC regret、留出构型和低样本预测误差、干预效应预测误差、机制预测误差、后验校准、负迁移、总运行时间。未知全局最优时不得把经验参考值当成真实最优值。

消融：独立构型机制、完全共享、共享加特有机制、系统级黑箱模型、信息匹配的普通函数网络、移除激活结构、移除独立失败模型。重点验证留出构型与少样本迁移。

## 5. 开发路线

- [ ] Stage 0：精读、复现 MCBO/BOFN，继续排查新颖性。
- [ ] Stage 1：RCAIDE 代码与数据审计，冻结合法域、机制图、数据规范。
- [ ] Stage 2：实现机制级 GP、构型条件化共享及后验传播。
- [ ] Stage 3：实现混合变量候选生成、约束采集与 BO 循环。
- [ ] Stage 4：完成数学、解析飞机和 RCAIDE 三级实验及消融。
- [ ] Stage 5：根据证据凝练算法贡献，完善可复现代码与论文。

第一版独立开发 AACBO，不同时引入新的 VAE、自动因果发现、Multi-stage BO 或高保真仿真。长期目标为 Causal-guided Multi-stage BO for MDO，进一步研究机制信息价值、学科调用及保真度决策，并拓展至复杂飞行器架构级设计。

## 6. 当前状态

该方案尚未完成代码审计、算法实现和实验验证，机制共享、核设计、约束定义、模型计算开销与独立因果贡献均待检验。预计可继承现有 RCAIDE 分析平台，降低仿真平台开发负担，但实际计算收益尚无实测。本文不包含未发表论文原稿、内部仿真数据或私有源代码。
