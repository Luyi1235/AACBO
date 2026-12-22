# 离线复算

以下命令均在仓库根目录运行。没有工作机或物理求解器启动步骤。V4 不修改 V1–V3 的任何文件。解释器为 Python 3.12，数值环境沿用 [V2 锁定依赖](../research_v2/requirements.txt)。包含旧版 BoTorch 测试的完整回归使用 [V3 环境](../research_v3/requirements.txt)。旧包需在相匹配的平台安装，复算未要求导入 RCAIDE。运行前启用 Python 断言，设置单线程 BLAS，避免不同并行规约次序改变近似平局。表格按 LF 和 UTF-8 写出。

## 快速检查

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python -B -m unittest research_v4.test_v4 research_v4.test_risk
python -B -m research_v4.verify
python -B -m research_v4.replay 4
```

verify 在临时目录解开 [结果分块](results/raw/index.json)，核对指纹、初始与候选池、完整方法集合、步号、索引唯一性、真实可行标签、原行动与借用行动的收益、最优值、切换条件，再逐字节比对六个表。检查了 9,902 条六步轨迹、59,412 个行动和额外的 1,404 个相同历史快照。这个数字包含开发、重复池、事后消融，绝非独立飞行求解数。verify 不会重新优化所有方法。replay 用简化代码独立重选全部 170 条 BinarySplit 航空轨迹，核对每一步索引和被选分支的共享标志。第一次回放发现精简实现误用合并尺度，现改为目标分支尺度，并增加回归测试。原始日志未经修订。

要查看逐行原始文件，选空目录。不要把分块单独作为完整的 CSV 打开。

```bash
python -B -m research_v4.bundle unpack /tmp/aacbo-v4-original
python -B -m research_v4.analysis /tmp/aacbo-v4-original /tmp/aacbo-v4-tables dev archive holdout truss next structure history third bars reuse
python -B -m research_v4.plot /tmp/aacbo-v4-evidence.png
```

plot 使用本目录的 paired.csv。不同平台可能因字体和数值库导致图像或末尾小数不同。如需复查所有行动，在新的空目录重做离线搜索。以下脚本不调用任何物理任务，进程数可调。

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
D=$(mktemp -d)
P=4
for k in dev archive holdout; do python -B -m research_v4.bench "$k" "$D" "$P"; done
python -B -m research_v4.truss "$D" "$P"
for k in next structure history; do python -B -m research_v4.follow "$k" "$D" "$P"; done
python -B -m research_v4.shadow "$D" "$D/tables" "$P"
for k in third bars reuse; do python -B -m research_v4.third "$k" "$D" "$P"; done
python -B -m research_v4.minimal "$D" "$P"
python -B - "$D" <<'PY'
import sys
from pathlib import Path
from research_v4.verify import verify,tables,OUT
p=Path(sys.argv[1])
verify(p)
tables(p,p/'tables')
for name in ('fixed','matched','runs','summary','decisions','paired'):
    f=name+'.csv'
    print(f, (p/'tables'/f).read_bytes()==(OUT/f).read_bytes())
print(p)
PY
```

## 实验顺序和口径

| 文件 | 来源和用途 |
|---|---|
| dev、archive | 开发时 4 个旧解析种子，另有旧 C10 随机池。开发池 160 个候选，其他航空解析任务 192 个。 |
| holdout、truss | 第一批 16 个航空、32 个结构种子。[方案](PROTOCOL.md) 与 [三杆定义](TRUSS.md)。 |
| next、structure、history | [第二轮](FOLLOW.md) 的新航空与三杆种子，另有重复 C10。 |
| shadow | 检查第二轮所有 Local 历史上的一步行动。仅使用这些历史和未选候选的设计坐标，完成提名后才读候选标签。 |
| third、bars、reuse | [第三轮](THIRD.md) 的新航空与三杆种子，以及再次复用的 C10。 |
| minimal | 读过第三轮结果后，在原池追加的 BinaryJ、BinarySplit。analysis.source 按种子来源归回 third、bars、reuse。没有替换原方法。 |

各阶段的 sha256 清单记录当时的主要脚本与方案内容。前两组采用先看结果再设计下一轮的顺序，第三轮同样根据前两组调整。指纹仅用于完整性，不能代替有独立时间戳的预注册。影子分析、最简消融、图与本报告均属后续工作。未使用 V3 确认种子。

| 表 | 说明 |
|---|---|
| [matched.csv](results/matched.csv) | 取自 V2 physics.zip，基于原始阻力和积分权重复算。SOC 存为比例。 |
| [runs.csv](results/runs.csv) | 一条轨迹一行。early 仅在 N12 可行时定义。last 仅在 N18 命中时定义。first_improve 是已有可行解后首次严格改进的步号，空值表示没有观察到。 |
| [summary.csv](results/summary.csv) | 单类总数和均值。last 的单组条件均值可能基于不同命中子集，应以 paired 表比较。 |
| [paired.csv](results/paired.csv) | ref 减 other，越小越好。先在种子内平均有效任务，再跨种子计算均值和描述区间。pairs 为场景数，seeds 为有效种子数。绝对差不超过 1e−8 记平。conversion 是 local 与 reverse，aero 是 broken 与 shift，all 还包含 common。 |
| [decisions.csv](results/decisions.csv) | 每个策略沿自己的历史在已有可行解的步骤上记录实际行动相对私有行动的帮助与损害。不同策略历史不同。基础两提名不同时也可能同样没有改进。 |
| [fixed.csv](results/fixed.csv) | 同一 Local 历史下的比较。gain 与 cold 分列。净收益为同历史一步差的和，重复历史可能重复获得同一笔反事实改进，不能解释为航程累计节电。 |

原始 index、private_index 和 transfer_index 是从零开始的初始候选池行号。value 是实际选点的一步收益，local_truth 和 work_truth 是同历史的两端提名收益。名称沿用公共日志格式，J 对照的另一端是直接共享 J，Split 和 Corrected 在第三轮用 Local 与原 Work 两个提名作参考，所选行动可能是第三个点。纯基线不一定有独立的私有提名。before 为空时收益取首次可行指示，否则用原单位非负改进。未评估候选的真值仅用于事后诊断和池最优。weight 对 Binary 和 Margin 是投影位置，二值启用看是否严格大于 0.5，Margin 另看 floor。对最简消融 weight 单列实际二值，projection 为投影位置。Decision 的 margin 是归一化分数，benefit 和 bias 是相应投影的 V 与 D。各方法 weight 的含义不同，不跨方法平均。

## 复查范围

本轮在两套已有虚拟环境之间复核。以下 44 项测试覆盖固定输入、原双假设版本、V2/V3、解析适配、方差恒等式、方向权、约束灵敏度、穷举区间端点、回归缩放、物理加和与最简实现。没有在新操作系统上重跑整个搜索。低预算有限池仍与真实在线连续优化有差异。

```bash
python -B -m unittest research_v2.test_v2 research_v3.test_v3 research_v4.test_v4 research_v4.test_risk tests.test_frozen_v1
```
