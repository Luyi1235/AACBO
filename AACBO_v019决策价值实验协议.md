# AACBO v0.19：决策价值感知机制辨识实验协议

## 1. 研究问题

v0.18 表明，证据温度能够改变共享/残差机制的概率评分，但没有带来可辨认的近优速度改善。v0.19 不再搜索一个全局最优温度，而是检验：**一次观测所导致的机制权重变化，是否真的改善剩余候选上的下一步决策？**

本轮只研究已有 EffectFamily 两假设结构（共享趋势、分支残差）。不修改机制 GP 的先验、候选空间、物理趋势、约束、评估预算或基线采集函数。

## 2. 决策价值定义

在时刻 \(t\)，已有数据为 \(D_t\)，当前 shortlist 为 \(A_t\)。考虑评估候选 \(x\)，其完整机制响应为 \(Y_x\)。\(p_{\mathrm{ok}}(x)\) 是现有可用性模型给出的评估成功概率。所有 continuation 值均是在移除已评估候选 \(x\) 后，对剩余 shortlist 的最大下一步主采集值：

\[
V_{\mathrm{full}}(x)=
\mathbb E_{Y_x\sim p_t(Y\mid x)}
\left[
\max_{a\in A_t\setminus\{x\}}\alpha_{t+1}(a;D_t\cup\{(x,Y_x)\})
\right].
\]

构造一个反事实模型：同样用 \(Y_x\) 更新每个假设内部的 GP，但将本轮显式设置 evidence_power 的目标 EffectFamily 混合权重固定在 \(w_t\)，不允许证据重新分配机制概率。由此得到 \(V_{\mathrm{frozen}}(x)\)。无新观测时的参考值为

\[
V_0(x)=\max_{a\in A_t\setminus\{x\}}\alpha_t(a;D_t).
\]

定义三个以“下一步主采集值”为单位的分解量：

\[
\mathrm{VOI}_{\mathrm{data}}(x)
=p_{\mathrm{ok}}(x)[V_{\mathrm{frozen}}(x)-V_0(x)],
\]

\[
\mathrm{VOI}_{\mathrm{mechanism}}(x)
=p_{\mathrm{ok}}(x)[V_{\mathrm{full}}(x)-V_{\mathrm{frozen}}(x)],
\]

\[
\mathrm{VOI}_{\mathrm{total}}(x)
=\mathrm{VOI}_{\mathrm{data}}(x)+\mathrm{VOI}_{\mathrm{mechanism}}(x).
\]

v0.19 的新策略使用

\[
S_{\mathrm{mechanism}}(x)
=\alpha_t(x)+\mathrm{VOI}_{\mathrm{mechanism}}(x).
\]

已有的一步 continuation 策略保留为对照：

\[
S_{\mathrm{lookahead}}(x)
=\alpha_t(x)+p_{\mathrm{ok}}(x)V_{\mathrm{full}}(x)
+[1-p_{\mathrm{ok}}(x)]V_{\mathrm{fail}}(x).
\]

其中 \(V_{\mathrm{fail}}\) 是评估失败、未获得机制响应时的下一步采集值。myopic 对照只使用 \(\alpha_t(x)\)。

### 解释边界

- 这不是互信息、KL 信息增益、nats，也不是完整无限时域的 Bayes-optimal value of information。
- 它是固定 shortlist、固定 fantasy 数和一步视野下的决策价值近似，单位与采集函数一致。
- VOI_mechanism 允许为负：在当前有限 shortlist 和采集目标下，证据重新加权可能降低下一步最优采集值。
- 冻结权重反事实仍会更新每个假设内部的 GP，因此机制价值与普通数据学习价值分离。
- η=0 是负控制：假设权重不随证据变化，机制价值应为数值零。
- 本轮不根据 v0.18 或 v0.19 中间结果调参。

## 3. 实验设计

### 解析任务

六个新任务，采用固定解析响应，不调用 RCAIDE：

1. shared_curvature：两个支路均存在的共享非线性曲率修正。
2. nmc_hotspot_gain：NMC 支路局部效率增益。
3. lfp_hotspot_loss：LFP 支路局部效率损失。
4. branch_slope_split：两个支路方向相反的速度斜率差异。
5. opposite_mass_speed：两个支路方向相反的质量—速度交互。
6. lfp_energy_offset：LFP 支路能耗偏置。

任务 1 是共享控制，其余 5 个任务为异质机制。设计网格为 216 个候选，包含两个电池支路、四个并联数等级、九个速度等级和三个爬升率等级。任务定义、系数和网格均在代码中冻结。

### 配对配置

- 新种子：4300–4311，共 12 个。
- 每个任务/种子块：6 种方法使用完全相同的 4 个初始设计。
- 每条轨迹预算 16 次评估；128 个后验样本。
- Lookahead 使用 4 个共同随机数 fantasy、3 个 shortlist 候选。
- 6 种方法：tau0_myopic、tau1_myopic、tau0_lookahead、tau1_lookahead、tau0_mechanism_voi、tau1_mechanism_voi。
- 总计 72 个配对块、432 条轨迹。
- tau0 使用证据温度 0；tau1 使用标准证据更新温度 1。两者组件 GP 和所有其他设置相同。

### 指标

主要优化指标：首次达到网格最优可行能耗 0.5% 以内的评估次数、精确命中、终点 regret、首次可行、累计命中和选点耗时。

机制诊断：每一步共享/残差后验权重、Brier、Log Loss、选中候选的机制价值、数据价值和总价值，以及每个候选备选项的价值分解。

对比采用同任务、同种子的配对差；95% 区间按种子同步 bootstrap 10,000 次。区间不作多重比较校正，作为探索性区间解释。预测评分不替代优化主指标。

## 4. 验收与失败判据

1. tau0_mechanism_voi 所有候选的 mechanism_value 必须为数值零。
2. total_value = data_value + mechanism_value，且候选分数与对应策略公式逐项一致。
3. checkpoint 续跑不改写已有文件；所有方法共用初始点且每条轨迹不重复候选。
4. 机制价值策略只有在新任务上的优化指标改善时，才有理由继续发展；仅有正机制价值或更好 Brier/Log Loss 不构成成功。
5. 若 tau1_mechanism_voi 不优于 tau1_lookahead 或 tau1_myopic，应记录为负结果，不调参后重报。
6. 本轮任务只有一个共享控制，分组结果用于诊断，不作为广泛泛化证明。

## 5. 工作机执行

GitHub CI 只执行源码编译、CLI 检查和小型单元/续跑测试，不执行完整 72 块实验。

确认工作机没有其他长实验后，同步开发分支，在仓库根目录执行：

```powershell
.\run_v019.cmd check
.\run_v019.cmd all
```

完整输出目录：

results/validation_v019/decision_value/。正式运行会自动写入 run.log。

应回传 manifest.json、summary.json、全部 72 个任务/种子 checkpoint 和完整运行日志。禁止读取 v0.17/v0.18 结果作为输入，禁止调用 RCAIDE、读取历史飞行缓存或访问预留的 320 个正式设计。不要改变任务、种子、温度、预算、fantasy 数、shortlist 或方法配置后混入同一批结果。
