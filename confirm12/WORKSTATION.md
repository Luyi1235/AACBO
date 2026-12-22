# 给工作机的任务　AACBO V12 架构感知验证

请在独立短路径中解压随附实验包，以包含 confirm12 的目录为根目录。保留已运行的其他作业。使用一套 12 核实验，至多 12 个单线程物理工作进程，系统支持时从每个物理核取一个逻辑 CPU。不要并行启动多份。使用包中固定输入、算法和阈值，既有论文的其他实验都不需要启动。先读研究说明及下面的任务设计。

## 执行

已有兼容的 Python 3.12 环境和干净的 RCAIDE 求解器时，直接运行一条命令。参数可使用绝对路径。Windows 示例在解压根目录的 PowerShell 执行。

```powershell
.\confirm12\Run12.ps1 -Python ..\aacbo-env\Scripts\python.exe -Solver ..\aacbo-solver -OutputDir ..\aacbo-v12-result
```

Linux 示例在解压根目录执行。

```bash
bash confirm12/Run12.sh ../aacbo-env/bin/python ../aacbo-solver ../aacbo-v12-result
```

若 Windows 不允许运行本地脚本，可在解压根目录依次运行下列命令。任一非零退出码应先核查原因。无需更改系统策略。

```powershell
$py = "..\aacbo-env\Scripts\python.exe"
& $py -B -m confirm12.start plan
& $py -B -m unittest -v confirm12.test_run
& $py -B -u -m confirm12.start run --solver ../aacbo-solver --out ../aacbo-v12-result --workers 12
```

缺少环境时，在未占用的同级目录准备下列依赖。已有同版本求解器可复用。不要在工作中的仓库切换版本。非 Windows 系统用 python3.12 和 bin/python 替代对应解释器路径。

```powershell
py -3.12 -m venv ../aacbo-env
& ../aacbo-env/Scripts/python.exe -m pip install -r research_v2/requirements.txt
& ../aacbo-env/Scripts/python.exe -m pip check
git init ../aacbo-solver
git -C ../aacbo-solver config core.autocrlf false
git -C ../aacbo-solver fetch --no-tags --depth=1 https://github.com/leadsgroup/RCAIDE_LEADS.git 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469
git -C ../aacbo-solver checkout --detach FETCH_HEAD
```

## 资源和异常

正式模式先检查可用物理核拓扑。工作机按 12 物理核运行，每核只选一个逻辑 CPU。进程由系统在该集合内调度。脚本支持 Linux、64 位 Windows 单处理器组。若 CPU 拓扑不可读或不足 12 核，程序会停止并提示，先核对进程可用 CPU 与并发冲突。BLAS、OpenMP、Numba 等使用单线程。物理求解结束后，决策回放由主进程完成。机器并发余量或内存不足时先报告。不要中断其他作业。

只想核对环境可使用 check 模式替换 run，沿用同一输出目录。正式模式也会自动先算两个锚点、验证可行标签与能耗、质量、最低 SOC。已有通过验收的结果不再求解。菜单输入与运行程序有校验，输出保存源码版本、CPU、环境和单条摘要。物理不合格及已知数值失败照常计费。其他异常保留同批其余任务，在检查点报错。检查 errors.log 后原命令重启，复用已校验结果，不得删除失败点、补随机点或调整预算。

每批新算 144 架。记录 CHECKED 144、288、432、576 的进度、耗时和峰值内存。首次检查点后以实际耗时估算剩余时间。看到 COMPLETE 后返回输出目录下的 return.zip 和 return.zip.sha256，包含原始求解、全部候选分数、逐步轨迹和汇总。不能将锚点或其他实验的旧标签添加进学习集。

## 预先确定的比较

- 使用同一架电动 Twin Otter 衍生机，沿用 102 km、750 m、载荷 100 kg、质量不超过 5670 kg、最低 SOC 至少 65%、油门在 0 到 1 内。沿用 C10 的包级端电能口径。评估问题限于机翼平面形状与电池方案，不能推断任意系统连接拓扑。
- 固定 12 个独立采样种子 126401 至 126412。每组 8 套连续参数，每套配 3 种机翼类别和 2 类电池，形成 48 架飞机。每组有 3 套等电池质量配对与 5 套分层抽取的并联数。等质量配对为 NMC/LFP 并联数 125/200、150/240、175/280。各组连续参数独立生成，设计范围不变。总共 576 个正式飞机求解任务，另有 2 个锚点。相同输入只结算一次。
- 用前两套连续参数构造六种初始历史，每份只看三种架构组合，三类机翼各出现两次，两类电池均出现。每份初始 6 架，从剩余 42 架中依次再选 4 架，记录 N7 至 N10。初始未观察的组合均保留。首次预测的未见组合中，6 架对应已见连续参数下的部件替换，余下 18 架还改变连续参数。两种外推在 unseen.csv 单列。按组合是否初始出现区分，不把新输入和新组合混淆。
- 8 种策略使用相同的输入、对齐后的电压先验、观测字段和预算。沿用 V12 的 Port 分响应推断、All 全共享、Tied 统一推断、Pair 组合独立残差、State 仅分电池修正储备、Fixed 固定分响应、Graph 限制共享范围和 Robust 最小最坏遗憾。在完成所有求解后逐步揭示标签，所有未购买结果对策略不可用。属于固定候选集回放，不计作八组独立在线实机优化。
- 主对照为 Port 相对 All 在 N10 的已评价最佳可行电耗，辅助对照为 Tied、Pair 以及固定物理规则。N7、N8、N9 是早期曲线。用 paired.csv 中 ref 减 Port 的 kWh 表示降低量，正值为改善。无解各自报告，仅共同可行的配对计算电耗差。每个种子先对其六份历史等权平均，再对 12 个种子配对重抽样 20000 次，报告 95% 描述区间和种子胜平负。六份掩码不是独立重复。共同可行数不足时联合报告覆盖率。performance.csv 的可行率指当步选中点，successful 列指累计已有可行解的轨迹数量。
- 若只胜 Pair，结论限于跨组合共享有价值。若 Port 同时稳定超过 All、Tied 且可行覆盖不降低，才支持不同响应使用不同共享关系的独立收益。若优势集中在第一步，只主张冷启动表现。若无优势，保留原结果，不扩种子寻找有利结论。
