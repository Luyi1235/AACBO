# 实验地图：计划、实际运行与结果

## 哪一版回答哪个问题

| 材料 | 状态与使用范围 |
|---|---|
| [冻结记录](../formal_v1/FREEZE.md)与[早期网格方案](../formal_v1/README.md) | v1.0 核心选型依据。固定翼形、600 m、历史尺度、旧储能差目标。保留用于版本追溯 |
| [P1 论文设计](../paper_smo_20261217/README.md)与[输入](../paper_smo_20261217/inputs/) | 计划及预检；13 方法、8,320 条轨迹为计划量。其 C 组原为固定机翼、电池与分段爬升，已被后续开发路线改动 |
| [九变量四算法](../experiment_c_20261218/complex4.md)与[十组协议](../experiment_c_20261218/complex10.md) | 实际运行依据。机翼几何、电池、速度和单段爬升，FLOPS Complex，最小化包级输出电能，冷启动 |

**A 机制验证（计划）**：共享效率、分支局部损失、速度敏感性反转三组各四项任务，使用独立的分段飞行积分生成真值，检验强制共享的代价。[生成器](../paper_smo_20261217/synthetic.py)与[开发检查](../paper_smo_20261217/development_check.json)不等于正式优化结果。

**B 留出网格（计划）**：96、103、107、111 km，原计划每工况 80 个候选、4 个初始点、16 次预算，检查对旧网格的依赖。原计划涉及旧能量口径，若采用新目标须先改版锁定，不能与 C10 直接合并。

**C 耦合设计（开发验证已完成）**：下面是实际数据。尚未完成按新几何域修订的多工况确认性实验。P1 中基于已知可行网格最优值的 0.5% 达标线不适用于当前连续空间。

## C 组的证据链

| 阶段 | 真实调用 | 目的和材料 |
|---|---:|---|
| [Wing20](../results/experiment_c_wing20/analysis/README.md) | 20 | 面积与展弦比敏感性；[原始数据](../results/experiment_c_wing20/raw.zip) |
| [Diag64](../results/experiment_c_diag64/analysis/README.md) | 64 | 航段、网格、电池与能量边界；另引用前阶段的 12 个参照；[原始数据](../results/experiment_c_diag64/raw.zip) |
| [Space96](../results/experiment_c_space96/analysis/README.md) | 96 | 九变量设计空间及可行性；旧翼重设置；[原始数据](../results/experiment_c_space96/raw.zip) |
| [Complex4](../results/experiment_c_complex4/analysis/README.md) | 156 | 四算法单种子试运行；[原始数据](../results/experiment_c_complex4/raw.zip) |
| [Complex10](../results/experiment_c_complex10/analysis/README.md) | 1,560 | 相同策略、十组新初始化；[原始数据](../results/experiment_c_complex10/AACBO_C10_raw.zip) |

前四阶段不纳入 C10 统计。单次完整任务包括爬升、巡航、备用平飞与下降。C10 航程 102 km 包含 5 km 备用平飞，巡航高度 750 m，载荷 100 kg。速度 55–74 m/s，爬升率 1.8–4 m/s；面积 36–42 m²、展弦比 9–11、梢根比 0.55–1、外翼收缩起点 0–0.5、相对扭转 −5° 至 0°；NMC 115–190 并或 LFP 170–285 并，步长 5。FLOPS Complex 50 积分站，VLM 20×10，航段各 9 控制点。

从 713000 到 722000，间隔 1000。以同种子为配对单位，各方法有相同的 12 个初始点，然后各选 36 次。AACBO 与 Mixed BO 共用候选搜索与采集预算；Mixed BO 对目标和三个约束单独建模，类别相关由当前历史选择。Random 分支均匀；GA 种群 12，二元锦标、均匀交叉、逐基因变异率 1/9，稳态精英保留。BO 与 Random 显式采样矩形及简单梯形，GA 从父代继承翼形；共同预算并不等于先验信息相同。

指标：第 13–24 步累计最佳可行值的均值、各预算截点最佳可行值、主动可行率、首次可行步、失败和预测诊断。看[逐种子表](../results/experiment_c_complex10/analysis/by_seed.csv)与[配对差](../results/experiment_c_complex10/analysis/paired_differences.csv)，差为对照减 AACBO。不可把 1,920 行当成独立样本，也不能把能量差换算成节省的 MDA 次数。

## 共享结构的选择证据

- [共同趋势、独立残差](development/AACBO_共同趋势独立残差消融.md)与[模型选型](development/AACBO_第二层模型选型_20261214.md)含完整端点、单核和自适应对照。开发数据参与选型。
- [固定权重方案](development/AACBO_固定混合权重敏感性实验.md)及[结果](development/AACBO_固定混合权重敏感性结果.md)：26 任务、624 块、5,616 条轨迹。0.4、0.6 相对 0.5 的邻域稳定；0.75 的分组均值更快，完全共享在航空开发集最快，在部分局部异质任务失效。可下载[配对块](../results/fixed_weights/blocks.zip)。
- [旧尺度演示](../results/v1_five/figures/summary.csv)与[冷启动演示](../results/cold_demo/summary.csv)分开。后者航空完全共享 5.229 次、AACBO 5.333；解析独立残差 8.504、AACBO 8.629。见[任务](../results/cold_demo/tasks.csv)、[轨迹](../results/cold_demo/trajectories.csv)、[配对块](../results/cold_demo/blocks.zip)。小网格早达标不代表新设计域同样容易。

## 下一步建议，尚未执行

1. 冻结相同历史与候选，在未参与相应拟合的共同测试点上分别评估能量、SOC 和可行概率。分开报告候选全集和采集前列的偏差，已有轨迹不能提供未求解设计的真实改进。
2. 在同图、同观测、同尺度、同采集下只替换端口为完全共享、共同趋势独立残差、完全独立、等权、均分单核。配合相同中间量的函数网络及适合条件空间的黑箱基线。若单端点足以解释收益，应收窄论文主张。
3. 在新种子与未参与开发的工况之前，固定任务、预算、主要比较、失败处理与统计口径。分别报告数值离散误差、SOC 临界设计、最优解边界、开销及配对区间。禁止在已看过的 C10 上调参后再把同一批数据当作独立确认。
