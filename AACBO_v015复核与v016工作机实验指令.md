# AACBO v0.15 复核结论与 v0.16 工作机实验指令

## 一、v0.15 独立复核结论

结果提交：d36f97b244649db2cf4a834db3359a60077808aa。

已检查 v0.15 结果报告、summary、manifest、完整运行日志、checkpoint 目录清单和 GitHub Actions。工作机日志显示：
- 192/192 个航程-种子块完成；
- 960 条新增优化轨迹；
- 192 条原 trend_pair 逐设计索引重复核验；
- 960 条 v0.12 历史方法轨迹作为对照；
- 八航程缓存摘要全部与 v0.12 manifest 一致；
- 逐轨迹重算指标与 summary 一致；
- Windows Anaconda Python 3.12.7、NumPy 1.26.4、SciPy 1.13.1；
- 双低优先级单线程进程，逻辑 CPU 22/30；
- 退出码 0。

主要发现：
1. 原全共享 shared_cv 平均首次近优 5.109 次，trend_pair 为 5.177 次，scaled_pair 为 5.266 次。
2. scaled_pair 相对同尺度 terminal-shared 平均慢 0.073 次，95%区间 [0.010, 0.151]；相对 scaled_full_shared 慢 0.078 次，区间 [0.000, 0.161]。
3. scaled_pair 相对同尺度独立方法快 1.599 次，区间 [-1.807, -1.375]，终点 regret 低 0.003240 kWh。
4. 所有方法 12 次内均达到 0.5%近优；scaled_pair、两种同尺度共享方法均 192/192 精确命中，终点 regret 为0。
5. v0.14 的 domain prior scale 在真实缓存上没有复现合成任务的早期优化优势。其 dh 系数 SD 放大约 7.05–14.74 倍后，scaled_pair 第5次达标 110/192，低于 trend_pair 的120/192和 shared_cv 的124/192。
6. 因此不能继续把 scaled_pair 宣称为所有航空任务的最佳模型。当前缓存更支持完全共享；AACBO 的关键研究问题变成如何可靠识别真实存在的跨分支机制差异，并在没有差异时避免为复杂模型付出代价。

## 二、v0.16 实验目的

本轮不新增 RCAIDE 仿真，也不读取正式预留设计。只用现有 v0.12 八航程开发缓存，并复核 v0.15 checkpoint。

目标是隔离 v0.14 先验尺度修正的影响，避免把先验尺度效应误认为机制部分共享的收益。

### 固定实验变量

- dh 先验标准差倍数：1、2、4、8、12、16；
- 另加入 v0.15 按设计域自动计算的逐航程 domain 倍数（约 7.05–14.74）；
- 每个固定倍数下比较两个模型：pair（shared/residual 两假设）和 terminal_shared（仅共享假设）；
- 两种结构共用相同的其他图节点、候选网格、4个初始点、12次预算、128后验抽样、原一步 CEI 和逐航程留一残差尺度；
- 仅修改 terminal 的 dh 系数先验标准差，截距、dynamic、induced、curvature 系数先验和 nugget 均保持不变；
- 因子1的 pair 直接引用已验证的 v0.12 trend_pair；factor1 terminal_shared 需要新跑；
- domain pair 和 domain terminal_shared 直接引用已验证的 v0.15 checkpoint；
- 新跑 factor1 terminal_shared 及 2/4/8/12/16 倍数下的 pair/shared，共 11 个新增方法；
- 192 个航程-种子块，共 2112 条新增轨迹。

### 必须回答的问题

1. 先验尺度放大多少倍开始损害早期搜索？
2. v0.14 domain 规则的 7–15 倍放大是否过度？
3. 同一尺度下，pair 是否能胜过 terminal_shared？若不能，说明这些真实航程没有提供部分共享优于完全共享的证据。
4. pair 的 residual 假设后验概率是否随数据增加而下降？其变化是否与优化收益相符？
5. 不同航程是否存在不同的最优尺度区间？不得将同一开发集上的最优倍数称为泛化结论。

报告首次近优、4/5/6/8/12次累计命中、精确命中、终点 regret、选点时间、配对种子 bootstrap 95%区间、各航程差异和 residual 后验权重。

## 三、工作机执行

先同步整个分支，不能只复制单个脚本。必须保留：
- results/validation_v012/routes/
- results/validation_v015/routes/
- 对应 manifest、summary 和 192 个 checkpoint；
- 当前工作机原始日志。

目标分支最新代码包含：
- experiments/scale_sweep_v016.py
- tests/test_scale_sweep_v016.py
- run_v016.cmd

GitHub Actions 已通过 61 项测试。CI 不代替工作机真实缓存预检。

在仓库根目录执行：

\`\`\`powershell
.\\run_v016.cmd all
\`\`\`

脚本会先运行两个航程-种子块并验证断点恢复，然后运行完整 192 块。两个低优先级单线程工作进程，沿用物理核心隔离。不得提高并发、启动 RCAIDE 或改变实验配置。

如果任一 v0.12/v0.15 输入哈希、checkpoint 元数据、原 trend_pair 设计索引或共同初始化点校验失败，立即停止并报告。不得清空结果目录、覆盖 v0.12/v0.15 数据、静默跳过失败或重建替代数据。

完成后应生成：
- results/validation_v016/scale_sweep/manifest.json
- results/validation_v016/scale_sweep/summary.json
- results/validation_v016/scale_sweep/<航程>/<种子>.json
- 仓库根目录 AACBO_v016先验尺度敏感性实验结果.md
- 完整 run_v016.log

将上述结果全部提交并推送到本分支，返回最新 commit SHA。保持 PR #1 为 Draft，禁止合并 main。不得读取96、103、107、111 km的320个正式预留设计。

## 四、v0.16 后续决策规则

- 若 pair 在多数尺度下持续慢于 terminal_shared，停止在当前同质开发航程上扩展 pair 复杂度；下一轮转向独立构造、预注册的异质机制任务，验证 AACBO 是否能在确有机制差异时识别并利用 residual。
- 若 pair 只在某个狭窄尺度胜出，不允许直接用同一批缓存选择并宣称最优；必须先冻结规则，再做独立任务验证。
- 若固定尺度优于 domain rule，重新审视“残差标准差/设计域跨度”规则，不能继续默认自动放大。
- 无论结果如何，保留所有失败种子和 checkpoint，不能只报告最佳因子。
