# 复核与运行

所有命令从项目根目录执行。目录名大小写要保持一致。下载包包含冻结的 AACBO 快照和开发目录。RCAIDE 从其项目单独取得。建议在空目录完成解压。请勿开启 Python 的 -O，保留原始换行。

## 1. 先复核已交付的数据

本次用 Linux、CPython 3.12.16、NumPy 2.4.6 和 SciPy 1.15.3。离线检查无需 RCAIDE，在独立虚拟环境执行。以下为 Linux 或 macOS shell 示例。

```bash
python3.12 -m venv ../aacbo-env
source ../aacbo-env/bin/activate
python -m pip install numpy==2.4.6 scipy==1.15.3 threadpoolctl==3.8.0
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
python verify.py
python -m unittest discover -s tests -p test_frozen_v1.py
python -m unittest research_v2.test_v2
python -m research_v2.bundle unpack ../aacbo-raw
python -m research_v2.report ../aacbo-raw ../aacbo-rebuilt
python -m research_v2.check_validation ../aacbo-raw/pools ../aacbo-rebuilt
python -m research_v2.diagnostics ../aacbo-rebuilt
python -m research_v2.replay ../aacbo-raw 2
```

PowerShell 中可使用以下环境准备命令，随后在同一终端执行上面的 python 命令。Windows 还没有做过端到端验证。

```powershell
py -3.12 -m venv ../aacbo-env
../aacbo-env/Scripts/Activate.ps1
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
```

- 根目录的 verify.py 只复核 C10。开发目录的 bundle 检查每个压缩件的 SHA-256 和成员路径，恢复共享的初始化记录。report 按功率和积分权重重算 J、热量，检查状态、SOC、油门、任务输入、选点前的在手最优值、记录得分及候选池标签。原始文件与每条汇总可相互追溯。
- replay 从初始前缀重建每次在线决策，对设计逐项比较，检查分数和预测的绝对误差。无需求解器。平台、BLAS 及浮点库变化可能改变极接近的采集函数排序。出现差异应报告第一处偏离，不能自动接受不同选点。
- 表中空值表示缺失或不适用。没有在手解时不填补一个惩罚电能。early 只在第 13 步已有解时计算，等于 13 至 24 步各步截至当时最佳可行 J 的平均值。early18 对应 13 至 18 步。对不同长度比较使用相同检查点。Brier 只计正常返回的物理评价。online_summary 的 rmse 是逐种子 RMSE 的均值，coverage 是均值上下 1.96 倍标准差命中率。common_scores 在共同目标上按抽样分位数统计 95% 区间和样本 CRPS，两种覆盖率口径有别。
- 运行时间只用于诊断。在线 seconds 是求解耗时，池试验 seconds 是拟合与选点耗时。硬件负载与缓存变化使两者均不适合用于跨算法速度排名。

## 2. 从零重跑物理评价

requirements.txt 固定了实际环境中求解器直接依赖及 llvmlite 的版本，未锁定操作系统、所有传递依赖和 BLAS。需要可获得对应版本的软件源。RCAIDE 必须保留 Git 元数据。选择原项目精确提交并关闭签出时自动改写换行。

```bash
python -m pip install -r research_v2/requirements.txt
git init ../solver
git -C ../solver config core.autocrlf false
git -C ../solver fetch --depth=1 --no-tags https://github.com/leadsgroup/RCAIDE_LEADS.git 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469
git -C ../solver checkout --detach FETCH_HEAD
python -m research_v2.run ../solver ../new/C2 --workers 4
python -c "from pathlib import Path; import shutil; a=Path('../new/C2'); b=a.parent/'controls'; [(q.parent.mkdir(parents=True,exist_ok=True),shutil.copyfile(p,q)) for p in a.glob('*/init_*.json') for q in [b/p.relative_to(a)]]"
python -m research_v2.run ../solver ../new/controls --workers 4 --methods ARD Features Network --until 24
python -m research_v2.extension ../solver ../new/C2 ../new/extension
python -m research_v2.altitude ../solver ../new/altitude
python -m research_v2.physics ../solver ../new/physics
python -m research_v2.trim ../solver ../new/static_trim
python -m research_v2.wing ../solver ../new/wing
python -m research_v2.shortlist ../solver ../new/buffer
```

**共享起点**。交付试验将 C2 的两个种子下共 24 个 init 文件原样复制到 controls 的对应子目录，再启动 controls。重新计算的耗时不同，report 会拒绝字节不同的初始文件。上面的复制命令已经放在两次 run 之间。


主试验本次在相同初值生成器下先算了初始化，再启动 worker。run 同时支持一步完成。所有在线套件共用各自的起点。每种方法历史独立，重复选择相同设计仍各自求解。建议依次运行各套件。多个求解进程池同时启动可能超过内存。高度试验首次并行启动时进程池中断，在首条任务求解记录生成前退出。等待其他试验释放资源后，在相同 manifest 下重新启动。

- run 和 confirm 支持 --until 12 到 48，升高预算后在同一个目录继续。重启会复算已经完成的提议，核对 job、设计、预测明细及源码指纹。每条记录原子写入。进程异常退出遗留 RUNNING.lock 时，先确认没有存活写入者，再只移除该锁。
- 已定义算术异常或求解、平衡失败占用预算，失败无目标，无效响应不进入 GP。接口不一致、未知异常或非有限 JSON 直接停止，供定位后用原前缀恢复。首次可行前按可行概率选点，完整返回不足四次时回退到未访问随机点。飞行接口不尝试从损坏的响应补造物理标签。
- 固定翼重敏感性、配平和候补方案为单独检查，未进入训练。不同脚本使用不同的空输出目录。求解器在进程内应用实验选项，结束即还原。源码不写入外部求解器。

## 3. 重跑有限池与全部统计

```bash
python -m research_v2.pools ../new/pools --workers 2
python -m research_v2.profile_pools ../new/pools
python -m research_v2.validation ../new/pools 2
python -m research_v2.report ../new ../new-tables --replay
python -m research_v2.check_validation ../new/pools ../new-tables
python -m research_v2.diagnostics ../new-tables
```

## 4. 新种子确认入口

confirm 提供可变种子、方法、高度、并发数和断点。下例仅打印预算及配置，不启动求解。正式选定新的种子、样本量和比较范围后去掉 --plan，使用新目录。此通用入口已做预算与模拟返回测试，随附的在线结果由上面的分套件入口生成。

```bash
python -m research_v2.confirm ../solver ../confirmation --seeds 901000 902000 --heights 750 1000 --methods S1 R1 M0 Network ARD --workers 4 --until 48 --plan
```

每个种子、高度和五方法组合消耗 12 + 5 × 36 = 192 次物理评价。不要将相同种子的两种高度当成两个完全独立样本。不要将这次探索中的种子重新标作盲测。正式确认前另存不可变配置和环境清单，预定主指标和失败计费，核定计算预算。
