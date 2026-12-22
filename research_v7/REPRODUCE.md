# 复核与重算

从完整仓库根目录执行。离线环境为 Linux、Python 3.12.16、NumPy 2.3.5、SciPy 1.17.0、pandas 2.2.3、Matplotlib 3.10.8、g++ 支持 C++17。角度扫描在临时目录生成共享库。核验器只需要 NumPy，和其他模块相互独立。没有启动原飞机求解器。

## 最短核验路径

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
python -B research_v7/check.py
python -B -m research_v7.verify
python -B -m unittest research_v7.test_v7
python -B verify.py
python -B -m unittest research_v2.test_v2 research_v3.test_v3 research_v4.test_v4 research_v4.test_risk research_v5.test_v5 research_v6.test_v6 research_v7.test_v7 tests.test_frozen_v1
```

本次核验 128 条离散决策和 120 条连续决策。12 项新测试全通过。跨版本 91 项中 90 项通过，1 项旧版 BoTorch 接口测试因未安装可选依赖跳过。原始五张表可复现。

[记录包](results/raw/readings.npz) 的每组公共键按研究名和工况命名，含 `P,H,L,U,cap,price`。价格是离散总价或两根弹簧各自的单位刚度价格。每条主策略记录按工况和种子命名，每行依次为从 0 开始的候选编号、两个刚度乘数、弧度角、全部实测位移。离散试验的刚度已吸收入 H，乘数为 1。`_decision` 保存输出。连续输出依次为位置对编号、两个刚度、报告区间、容差，−1 表示无解。记录由原始试验表中的动作确定性重放导出，导出时逐次比对原功值。包中没有真实主体刚度或随机场。`check.py` 可单独复制，传入 NPZ 的路径执行。

`results/plan.sha256` 和 `results/sizing.sha256` 用于核对计划及关键源码。`results/pre-rename.sha256` 保留离散验证前的原始指纹。归档时将早期试验的 operator.py 改名为 menu.py，避免直接启动核验器时与 Python 标准库重名。原指纹通过仅还原一条 import 后校验。核验器、绘图、追加对照和数据包为计划之后补充。文件指纹不是外部时间戳。

## 从存档重算汇总表和图

```bash
python -B -m research_v7.report
python -B -m research_v7.witness
```

[留出原始轨迹](results/raw/validation.zip) 包含主试验、采样消融、网格和材料压力测试、降阶对照、连续尺寸及误差实验。[开发轨迹](results/raw/development.zip) 包含固定载荷、支撑反馈和早期策略筛选。`tests` 为首次满足停止条件的单右端次数。`charged` 在此之上对每个有解输出额外计两次加载。无解由全部候选的界判定，不附加装配复测。`rank` 为自由接口加载识别全部相关响应的充分次数。`ordered` 是不共享信息时按价格顺序每个设计测两轴的参考开销。`lower` 在离散表中为离线必要次数参照，在连续表中为最优价格下界。`exact_on_path` 是固定同一加载路径使用精确界时最早可以停止的时刻。

`results/paired.csv` 的节省量按对照减参考计算。按种子配对平均所有重复工况，再以 771 为重采样种子计算 10000 次百分位区间。不同组的样本口径见下表，重复工况不当作独立种子。`fixed` 与 `pair` 在本次记录得到相同的试验次数，第一次已测方向退化后，前者也会转向剩余的独立模态。

| 表 | 种子 | 数据职责 |
|---|---|---|
| pilot、pilot2、coupled、trial | 310000–310007 | 筛选和负结果，不能并入主检验 |
| main | 410000–410031 | 四工况共 128 个，13 策略 |
| bayes | 主试验前 8 个种子 | 32 个重用实例，7 个八样本策略 |
| stress | 510000–510007 | 每种子 4 个工况 × 3 个设置 |
| sizing | 610000–610023 | 五工况，位置与两个连续尺寸 |
| ritz | 710000–710031 | 追加的相同观测降阶对照 |
| uncertainty | 主试验序列 | 128 条序列各 9 个设置 |
| oracle | 连续试验中有正成本的可行实例 | 事后读取真值，仅检查定理 |

## 从头运行有限元与主动策略

以下命令将重新生成数据包，计时、压缩字节和浮点细节可能随平台变化。如需保留原始文件，请在新的检出目录执行。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
D=$(mktemp -d)
P=4
mkdir -p "$D/held"
python -B -m research_v7.study "$D/pilot.csv" "$P"
python -B - "$D" "$P" <<'PY'
from research_v7.study import CASES,save,Path,sys
ms=('gap','axial','scalar','improve','ref_gap','ref_count','ref_ei','ref_axial','ref_improve','ref_scalar','ref_identity')
save(Path(sys.argv[1])/'pilot2.csv',[(c,s,1,.65,ms,12) for c in CASES for s in range(310000,310008)],int(sys.argv[2]))
PY
python -B -m research_v7.assemblies "$D/coupled.csv" "$P"
python -B -m research_v7.experiment "$D" "$P"
python -B -m research_v7.validate "$D/held" "$P" main bayes stress
python -B -m research_v7.continuous "$D/held" "$P"
python -B -m research_v7.ritz "$D/held" "$P"
python -B -m research_v7.uncertain "$D/held" "$P"
python -B -m research_v7.measurements "$D/held"
cp "$D/held/readings.npz" research_v7/results/raw/
python -B -m research_v7.witness
python -B -m research_v7.report "$D/held"
python -B -m research_v7.verify
```

## 力学模型与对照细节

- `problems.py` 采用固定对角线拆分的三节点三角形。平面应力为 44 × 12 方格，宽 4，泊松比 0.3，10 处双分量接口。标量问题为 32 × 24 方格，宽 1，12 处单分量接口。代码中沿用 heat、heat_ends 名称，固定载荷早期试验是热传导，双模态试验按相同离散算子的反平面剪切解释。它们是两类算子各两种边界条件。
- 主试验以平滑高斯场构造 $1+c\tanh(g/\mathrm{std}(g))$，$c=0.65$。压力测试 $c=0.35,0.8$ 或两轴网格翻倍且 $c=0.65$。细网格重新抽取材料场，点载荷与点支撑也依赖离散方式，不能推出网格无关性。
- 两个模式来自均布和线性差分载荷，并在名义柔度内积下正交归一。竖直支撑选择两个不同位置，离散总刚度为 0.5、1、2，等分给两根。平面应力 135 个方案，反平面 198 个。阈值取单位材料上总刚度 1 时的最佳最坏柔度，不用真实材料。连续组沿用相同阈值。
- `truss.py` 中桁架长 6，高度从 1 线性降至 0.4，两弦根节点固定。每跨双斜杆，弦杆、竖杆、斜杆面积分别为 1、0.6、0.5。弹性模量幅度为 0.55，按六个区域叠加杆件扰动。每隔两跨设一个竖向安装自由度，价格按参考尖端柔度缩放。阈值来自单位材料和各安装点局部柔度倒数两倍的参考弹簧。
- 所有试验的实际右端都只经装配矩阵求解一次。后验抽样、界和名义角度计算只需小型接口矩阵。试验结束后另用真实主体的全接口响应复算最优值，后置检查不反馈选点。`uncertain.py` 用主试验动作重放扰动，按装配将主体刚度乘以 $1\pm\eta/1.65$，再按白化读数范数加入指定上界内的方向误差。没有训练抗噪策略。
- `ritz.py` 将既有位移正交化为 $Q$，根据记录求 $KQ$。对每个装配求投影响应 $X=Q[Q^\top(K+B)Q]^{-1}Q^\top P$ 与残差 $R=P-(K+B)X$。柔度矩阵等于 $P^\top X+R^\top(K+B)^{-1}R$。在第二项分别代入初始上下端点，并保留各步最紧的标量上下界。这是使用同样全接口信息构造的基准。精确端点也满足所有该基准的不等式，因此区间不会更宽。
- 数值求解使用双精度及容差。离散可行性为约 $10^{-10}$ 的特征值阈值，主组真实柔度与阈值的最小距离约 $3.59\times10^{-6}$。连续刚性支撑极限临界奇异时实现拒绝判定。扫描忽略极窄扇区。这里提供线性代数证明和独立数值复核，未使用有向舍入的区间算术。
