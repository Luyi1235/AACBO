# V6 离线复算

从完整 Git 仓库根目录执行。参考环境为 Linux、Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、Matplotlib 3.10.8。算法依赖 V2–V5 的代码与存档。所有命令只读取求解器旧记录，或在受控高斯模型上积分。不需要安装 RCAIDE。不要使用 Python 的 -O 选项。

## 快速验证

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
sha256sum -c research_v6/results/*.sha256
python -B -m unittest research_v6.test_v6
python -B -m research_v6.verify
python -B verify.py
python -B -m unittest research_v2.test_v2 research_v3.test_v3 research_v4.test_v4 research_v4.test_risk research_v5.test_v5 research_v6.test_v6 tests.test_frozen_v1
```

新增 19 项测试。本次跨版本共发现 79 项，78 项通过，旧版 BoTorch 适配器的可选测试因未安装依赖跳过。原始 C10 检查复现五张表。verify 检查 640 条两步回放的首点与结算、筛选一致性、支承对照数量、误差区间检查、所有表的 SHA-256 和行数，重算物理配对与汇总。它不为每一行重跑优化器。部分检查按字节比较，库版本与浮点末位差异会导致失败。方案指纹用于内部检查，未作外部预注册。

## 从原始存档重新计算

```bash
D=$(mktemp -d)
P=4
python -B -m research_v6.physics "$D"
python -B -m research_v6.support "$D" "$P"
python -B -m research_v6.calibration "$D" "$P"
python -B -m research_v6.replay "$D" "$P"
python -B -m research_v6.replay "$D" "$P" fit
python -B -m research_v6.change "$D"
python -B -m research_v6.prediction "$D" "$P"
python -B -m research_v6.screen "$D" "$P"
python -B -m research_v6.ceiling "$D" "$P"
python -B -m research_v6.benchmark "$D"
python -B -m research_v6.benchmark "$D" staged
python -B -m research_v6.report "$D"
python -B -m research_v6.plot "$D" "$D/summary.png"
python -B -m research_v6.bundle "$D"
echo "$D"
```

沿用快速验证的单线程环境变量。P 为本地独立进程数，内存受限时降为 1。完美测量的高阶复核最慢。先生成主表，再运行打包工具。它将六张大表分别写入 raw 目录中的单文件 ZIP，核对解压字节后移除对应的未压缩副本。原始表可用标准解压工具查看。对比两个 index.json 时，timings、staged、effort 含实际耗时，值会变化。核对这些表的选点列和计数。

## 表格口径

- 航空的 x、y 为从零起算的有限池序号。随机池按本种子的 Random 13–48 排列。重复池沿用 V5 的 families 顺序，删除 N12 中已有设计，718000 剩 73 个，其他 74 个。每一步都收费，失败后首点不更新，第二步在剩余点中用即期可行改进。几何池事先选取了重复且完整的历史构型，存在选择偏差。
- base 仅预见 J 和 W。A、P 分别只预见一种新增读数，AP 预见两者。proposal 用最强竞争对的一阶近似。Info 最大化 AP 与 base 的差值，Greedy 用单步可行改进。Hidden 与 base 共享首点，后继也不读取 A 和 P。所有方法共用同版本历史模型。flights 中的 delta 为其他方法的最终能量减 AP，正值有利于 AP。change 中的 gap 则按 AP 首点减普通首点的模型期望改进计算。
- 支承模型中 h 为单通道角度编号，−1 表示隐藏。Ordinary 根据只见总柔度的假设规划首点。Gauge 在该首点选仪器，Design 按固定零度仪器规划首点，Reorient 在 Design 选好的首点重选仪器。Variance 在 Ordinary 首点选条件方差最大方向，Info 在全部设计和方向上追求最大条件方差。KG 是同一观测模型下未处理上限的后验均值比较，含已测设计及初始基准，与约束终值的目标有差异。Greedy 用即时收益以及固定方向。这些控制不等于对外部论文算法的完整复现。
- control 的 delta 是 Joint 减其他策略的平均改善量。robustness 的 delta 是固定首点后相对忽略读数的条件改善量。两表中 positive、tied、negative 按环境计数，以 1e-7 为平局容差。harm 是后继的真实条件期望相对忽略读数低于 −1e-10 的样本占比。both 是同一首点上参考两通道的收益，多行复用。coverage 为标称 95% 区间覆盖率。null 是字面模式名，使用 pandas 时保留 keep_default_na=False。
- 默认筛选核验针对激励倒数模型，普通报告积分固定 40/13，额外信号 15×15。screen 的 degree1_kept 是用相同的六阶下界门槛只替换上界。staged 的 survivors 则整轮均用一阶。单次计时仅覆盖前瞻，未计入后验拟合、物理求解和结果核验。
