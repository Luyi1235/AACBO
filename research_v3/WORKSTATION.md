# 交给工作机 LLM 的执行指令

## 任务边界

请运行 AACBO 冻结的确认实验。使用用户传给你的固定提交，先核对 git rev-parse HEAD。原来正在用的仓库、环境、任务和历史数据保持不变。请使用单独工作目录，建议路径短、仅含英文字符。不要修改依赖版本、算法、物理阈值、种子、候选搜索或积分规则。计算使用 CPU。工作机资源紧张时降低并发。无需中断其他程序。

只执行 750 m 主工况。先读同目录 PROTOCOL.md。独立种子 1103000 至 1114000，步长 1000，共 12 组，九方法 S1、M0、M1、R1、P1、Flat、C1、Network、BoTorch。每组只算一次共享的 12 个初始点，此后每种方法独立走到 N48。主实验 4032 次物理评价，另有 2 个跨环境复算点，最终每种方法每组最多再核验 2 个设计，合计上限 4250 条。不要混入上轮开发数据。暂不启动 1000 m、其他基准、额外种子或参数搜索。

## 1. 检查机器，建立干净环境

从新检出的 AACBO 根目录执行。需要 Git、64 位 CPython 3.12、足够的磁盘和运行内存。记录操作系统、CPU、可用内存、Python 版本、磁盘空间、AACBO 和 RCAIDE 的提交号。Windows 建议检查 Git 与 Python 对长路径的支持。不要改变全局配置。已存在的非本次目录请改用新位置。以下命令中的相邻目录只用于本次试验，重新启动时尽量使用同一绝对路径。

Windows PowerShell 中使用独立解释器，不需要激活环境。逐条检查程序退出码。任一步失败时先查原因，禁止跳过失败项继续正式计算。

```powershell
git rev-parse HEAD
git status --short
py -3.12 -m venv ../aacbo-env
$PY = "../aacbo-env/Scripts/python.exe"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MPLBACKEND = "Agg"
& $PY -m pip download --no-deps --dest ../aacbo-wheels --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
& $PY -m pip install --find-links ../aacbo-wheels -r research_v3/requirements.txt
& $PY -m pip check
```

Linux 使用以下准备命令。后续把每条命令开头的 PowerShell 调用符和变量换成双引号括起的 "$PY"。

```bash
set -e
python3.12 -m venv ../aacbo-env
PY=../aacbo-env/bin/python
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
"$PY" -m pip download --no-deps --dest ../aacbo-wheels --index-url https://download.pytorch.org/whl/cpu torch==2.10.0+cpu
"$PY" -m pip install --find-links ../aacbo-wheels -r research_v3/requirements.txt
"$PY" -m pip check
```

单独签出指定的求解器提交。如果已有完全干净的精确版本，可将后面的求解器参数替换为该路径。不要在其他研究的求解器目录操作。

```bash
git init ../aacbo-solver
git -C ../aacbo-solver config core.autocrlf false
git -C ../aacbo-solver fetch --no-tags --depth=1 https://github.com/leadsgroup/RCAIDE_LEADS.git 32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469
git -C ../aacbo-solver checkout --detach FETCH_HEAD
git -C ../aacbo-solver rev-parse HEAD
git -C ../aacbo-solver status --short
```

## 2. 只读核验和两点复算

```powershell
& $PY -B verify.py
& $PY -B -m unittest discover -s tests -p test_frozen_v1.py
& $PY -B -m unittest -v research_v2.test_v2 research_v3.test_v3
& $PY -B -m research_v3.study ../aacbo-solver ../aacbo-confirm750 --plan
& $PY -Bu -m research_v3.study ../aacbo-solver ../aacbo-confirm750 --preflight
```

要求原始 1560 条 C10 校验通过，3 项冻结版测试和 20 项开发测试通过，无跳过。预检应打印 Two frozen solver anchors matched。参考点为 715000 的 AACBO 第 38 步不可行、719000 的 MixedBO 第 46 步可行。预检核验绝对误差上限为电能 0.0001 kWh、最低 SOC 0.000001、质量 0.0001 kg。偏差超过阈值时保留原始输出，先排查版本、换行和环境，不能放松容差。

## 3. 运行正式实验

先检查可用内存与已有作业。建议从 6 个单线程 worker 开始，内存不足时降到 2–4 个。机器空闲且内存充裕时可用 8 至 12 个，最多 12 个。保持单个进程池。不要并行启动多份脚本。使用工作机可持续运行的会话，将标准输出和错误记录到试验目录之外，保留退出状态。

```powershell
& $PY -Bu -m research_v3.study ../aacbo-solver ../aacbo-confirm750 --height 750 --workers 6 --until 48
```

Linux 对应的完整运行命令如下。

```bash
"$PY" -Bu -m research_v3.study ../aacbo-solver ../aacbo-confirm750 --height 750 --workers 6 --until 48
```

脚本按 N12、N16、N24、N36、N48 自动推进。看到 CHECKED 才算该节点已完整核验。累计飞行评价数应依次为 144、576、1440、2736、4032。提前结束某一方法、选择性补种子或跳过物理确认都会破坏这个试验。请勿使用 --sandbox、--skip-checks 或 Python -O。直到出现 COMPLETE 并检查归档后再报告全部完成。无需每个节点等待用户批准。

- 每个节点记录实际运行时间、成功和失败数、已完成轨迹、内存和估计剩余时间。N24、N48 额外报告平均累计最佳值、每个种子的最佳可行 J、配对胜平负和主动可行率。中途只记录，不能依据结果调参。
- 物理不可行与数值失败均占预算。遇到未知错误先保留同一批次其余任务。查看 errors_*.json、logs 和最后一个完整检查点。确认没有写入进程后才可清理确认为失效的 RUNNING.lock。以完全相同命令重启，必要时降低 worker 数。不要删除已有有效评价。若收据或代码指纹不一致，停止自动修复，保留日志并报告首个冲突文件。
- 默认最终核验采用 28×14 网格加假设升降舵静态纵向配平。只核验 750 m 各组首选和存在时的独立候补，不反馈到搜索。报告首选通过率、考虑候补后的有效组数和核验电能。不得把物理复核结果覆盖名义优化成绩。

## 4. 回传

检查 ../aacbo-confirm750/results.zip 与 results.zip.sha256。将结果保存在工作机并给用户文件位置、校验值、运行概况及异常清单。优先回传完整压缩包。若只能回传小文件，先给 manifest.json、preflight.json、N48 下的 summary.csv、runs.csv、paired.csv、verified.csv 和 N24 下的 runs.csv。保留所有原始分段数据，供独立重放。未经用户另行授权，不推送 GitHub、不代发外部消息。
