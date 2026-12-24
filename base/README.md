# AACBO V13  ·  12 核 RCAIDE 连续设计实验

目标是考察相同 MDA 预算下，面对全新设计时 V13-B 的可行电耗，以及逐响应共享优于固定共享的条件。主方法在代码中记为 Linked，V13 表示 V13-A。试跑用于检查运行和数值稳定性，完整实验才用于比较。真实 RCAIDE 评价在工作机上执行。

## 直接运行

在求解器目录的上一级打开终端，使用下列命令单独拉取运行代码。保留原仓库和原结果目录。

```bash
git clone --depth 1 --single-branch --branch workstation/v13-12core https://github.com/Luyi1235/AACBO.git AACBO-V13
cd AACBO-V13
git rev-parse HEAD
```

使用原 V12 的工作机 Python 环境和干净的 RCAIDE 仓库，仓库要包含 VnV。Python 3.12，NumPy 2.4.6，SciPy 1.15.3，pandas 2.2.3。求解器固定提交为 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469。默认相对于仓库根目录读取 ../aacbo-solver，写入 ../aacbo-v13-result，支持绝对路径。脚本不会安装包或切换分支。

Windows PowerShell

```powershell
.\v13\Run12.ps1 -Stage pilot
.\v13\Run12.ps1 -Stage full
```

Linux

```bash
bash v13/Run12.sh pilot
bash v13/Run12.sh full
```

第一条执行试跑。检查通过后第二条使用相同目录继续。也可以直接运行 full。求解器位置不同时，PowerShell 增加 -Solver 和 -OutputDir 参数，Linux 在阶段后依次指定求解器和输出目录。如果虚拟环境未激活，PowerShell 用 -Python 指定解释器，Linux 用 PYTHON 环境变量。

## 来源与隔离

本分支已包括实验所需的 AACBO 源码、物理接口、启动脚本与校验清单。克隆完整后，启动脚本直接校验 43 个本地文件，无需另行下载历史数据。第三方依赖和 RCAIDE 沿用 V12 的工作机环境。程序仅在基础文件缺失时才尝试从本地仓库或以下固定版本恢复。两个校验点只用于物理环境检查。

https://github.com/Luyi1235/AACBO/tree/57e1f9e952edcff2387116dc65fadc408138c887

如需分开检查，在仓库根目录依次执行以下命令。前三行无需运行求解器，最后一行仅核验两个物理点。试跑和正式阶段自动包含这些检查。

```
python setup_v13.py --offline
python -B -m v13.machine plan --stage full
python -B -m unittest -v v13.test_machine
python -B -m v13.machine check --solver ../aacbo-solver
```

若依赖哈希不匹配，请保留已有目录，在新目录重新克隆。请勿将输出写入程序或求解器目录。程序禁止关闭断言。

## 固定实验方案

- 102 km、750 m，复杂机翼重量模型，4 航段，目标为最小化任务端电耗。总质量不超过 5670 kg，最低 SOC 不小于 0.65，全程油门在 [0,1]。同一空间和约束用于所有方法。
- 以矩形、梯形和折线翼分别搭配 NMC 或 LFP。设计变量为电池类型、并联数、翼面积、展弦比、梢根比、折点位置、扭转角、速度和爬升率。矩形翼固定折点位置，电池类型决定有效并联数集合。
- 初始 12 点每种子只评价一次，覆盖六类架构，各方法共享结果。后续每条轨迹只看自己已评价的设计。BO 方法每轮至多 512 个候选、两次局部细化、128 条 Sobol 路径。保留联合约束期望改进和求解可用概率。初始无可行解时先追求可行概率。
- 试跑使用前 3 个种子，10 种方法各追加 12 次，共 396 次设计评价和 2 个校验点。完整实验使用 1351000 到 1362000 间隔 1000 的 12 个种子，各方法追加 36 次，共 4464 次设计评价和 2 个校验点。复用试跑时新增 4068 次。试跑与完整实验有重叠。
- 12 个独立物理核，每核允许一个逻辑处理器，最多 12 个子进程，各数值库单线程。先运行两个校验点，再分阶段完成各轨迹。物理或算术失效占用预算。基础设施异常将隔离该轨迹，其他轨迹继续，缺项时不生成完整结论。相同配置和目录重复启动会校验并复用已完成结果，禁止同时写入同一目录。
- 终点主指标是 N48 的已评价最优可行电耗。先报告有可行解的种子数，再对共同可行的种子计算“对照减 Linked”的配对差值。另列 N12、N24、N36，主动选点可行率、失效数和时间。每轮结果写入 raw，汇总在 analysis。试跑回传 return_pilot.zip，完整运行回传 return_full.zip 及相应校验文件。档案不含求解器和程序源码。

| 程序标识 | 对照含义 |
| --- | --- |
| Linked | V13-B，V12 条件物理趋势、逐响应后验共享、质量和电耗逐级传播 |
| Equal | 原 C10，能耗残差按完全共享和分电池独立等权混合 |
| V13 | V13-A，沿 C10 原物理图按响应推断共享方式 |
| LinkedAll | 与 B 相同的先验和传播，所有残差始终跨架构共享 |
| LinkedTied | 与 B 相同，各响应共用同一个随机分区 |
| LinkedPair | 与 B 相同，残差只在同翼型类别与电池组合内共享 |
| Flat | 保留 B 的响应分区推断，以名义父节点计算趋势，保留电耗与 SOC 的代数耦合 |
| MixedBO、GA、Random | 原 C10 的直接混合变量 BO、遗传算法和随机搜索 |

应先比较 Linked 与 MixedBO、GA、Random 和 Equal，再比较 Linked 与 LinkedAll、LinkedTied、LinkedPair 和 Flat。V13-A 与 B 的差值同时含物理趋势和协方差变化，无法单独识别某一个模块。旧 V12 只在固定候选集上选点，没有在线参赛。
