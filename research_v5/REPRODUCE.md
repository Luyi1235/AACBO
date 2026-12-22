# 离线复算说明

所有命令在本提交的仓库根目录执行，保留原始目录层级。下列程序使用已归档的结果或数学模型，不会调用 RCAIDE 做新任务。不要用 python -O 关闭断言。参考环境为 Linux、Python 3.12、NumPy 2.4.6、SciPy 1.15.3、pandas 2.2.3、Matplotlib 3.10.8。V5 的依赖沿用 [V2 版本表](../research_v2/requirements.txt)。跨版本完整测试还需 [V3 环境](../research_v3/requirements.txt)，其中 PyTorch 为 CPU 构建。

## 先验算原始记录

```bash
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
sha256sum -c research_v5/results/*.sha256
python -B -m unittest research_v5.test_v5
python -B -m research_v5.verify
```

verify 对照文件指纹与原始压缩包的哈希、行数，重建有限池、费用、部分动作的取最大规则和终值。它重算航段外推、两个首点的积分界、不同测量精度下的换点界和全部 CSV 摘要，并逐字节核对。它使用四个本地进程验证换点界。它没有为每一条记录重新运行策略。跨平台末位浮点数和行尾差异可能导致字节检查失败。文件指纹记录研发阶段版本，不构成外部预注册。

```bash
python -B -m unittest research_v2.test_v2 research_v3.test_v3 research_v4.test_v4 research_v4.test_risk research_v5.test_v5 tests.test_frozen_v1
A=$(mktemp -d)
python -B -m research_v5.bundle unpack "$A"
echo "$A"
```

解压目标目录须为空。动作 x 和 y 为对应候选池内从零计的序号。重复构型池按 field.families 顺序排列，排除初始历史已有的点后编号，flight_actions 表可还原存档路径。check.zip 含敏感性试验及分开随机池回放。原始任务在 C10 和 V2、V3 存档中，V5 的包只保存新增决策与评分。

## 从头重算离线策略

保持上面的线程设置。以下命令只写新建目录。P 是独立进程数，可降为 1。

```bash
D=$(mktemp -d)
T="$D/tables"
mkdir -p "$T"
P=4
for k in dev air bars archive; do
  python -B -m research_v5.study "$k" "$D" "$P"
done
python -B -m research_v5.numerics "$D" "$P"
python -B -m research_v5.controlled "$D" "$P"
python -B -m research_v5.flight_operator "$D" "$P"
python -B -m research_v5.flight_operator "$D" "$P" 32 11
python -B -m research_v5.flight_operator "$D" "$P" 48 15
python -B -m research_v5.disjoint "$D" "$P"
python -B -m research_v5.report "$D" "$T"
python -B -m research_v5.transport "$T"
python -B -m research_v5.field "$T"
python -B -m research_v5.bounds "$T"
python -B -m research_v5.ceiling "$T" "$P"
python -B -c 'import sys; from pathlib import Path; from research_v5.verify import flight_check; flight_check(Path(sys.argv[1]))' "$D"
cp "$D/headroom.csv" "$T/"
for f in research_v5/results/*.csv; do cmp "$f" "$T/$(basename "$f")"; done
python -B -m research_v5.plot "$D/summary.png"
echo "$D"
```

plot 从版本库的结果表重绘。原始研究阶段的 dev、air、bars、archive 分别有 288、2816、1408、100 条策略轨迹，含多种方法对同一环境的重复比较。受控检验的 9216 条评分为 256 个环境、3 种测量条件、12 个候选的组合。不可把动作行数视为独立样本数。

## 结果的方向

- comparisons.csv 是其他方法减 Full 的终值差，只在初始已有可行点时计算，先按种子聚合再做 10000 次配对重采样。performance.csv 同时报告全体可行、失败和命中计数。numerics.csv 使用共同命中子集的逐情形平均。
- reference.csv 是 Full 减其他方法的归一化收益。replay.csv 是其他方法减 JWS 的最终能耗。以上正值都有利于完整规划。
- audit.csv 记录逐配对、逐扰动的跨质量外推，field.csv 按几何组等权。bounds.csv 只界定两个选点的末层积分。ceiling_actions.csv 列出相对普通首点的各个挑战者，ceiling.csv 汇总完美测量与普通首点的差值区间，负上界排除换点。后两表不读候选真实斜率，也不表示实际节省的能耗。
