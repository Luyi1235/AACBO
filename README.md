# AACBO V14 · 12 核 RCAIDE 飞行器设计优化

本分支是从共同初始设计出发的独立验证。一次克隆即包含 V14、九种方法所需的模型和原工作机调度代码。固定基础代码来自 [AACBO fda359b3](https://github.com/Luyi1235/AACBO/tree/fda359b395163e8281155f1037a576b74866e874)，保存在 base，含 43 项文件校验。只运行根目录的 run14.py。不要执行 base 中的 V13 启动脚本。无需历史实验归档。

## 配置与启动

可复用 V13 的工作机环境。要求 Git、Python 3.12，NumPy 2.4.6、SciPy 1.15.3、pandas 2.2.3，以及带 VnV 的干净 [RCAIDE_LEADS 固定提交](https://github.com/leadsgroup/RCAIDE_LEADS/tree/32a9bb151816f8a9dbcd70f6c340fe9fbb8d4469)。如需新建 Python 环境，在独立虚拟环境内执行 `python -m pip install --only-binary=:all: -r base/research_v2/requirements.txt`。不要使用 Python -O。

在新目录执行下列命令。核对 HEAD 与实验负责人提供的固定 SHA 相同后再运行。已有检出及中断实验请复用原始输出目录。相对路径以仓库根目录为准。将 ../aacbo-solver 替换为本机真实路径。原求解器版本不同或工作树有改动时请另建固定版本的工作树，避免覆盖已有工作。

```bash
git clone --depth 1 --single-branch --branch workstation/v14-12core https://github.com/Luyi1235/AACBO.git AACBO-V14
cd AACBO-V14
git rev-parse HEAD
python -B -u run14.py plan
python -B -u run14.py all --solver ../aacbo-solver --out ../aacbo-v14-result --workers 12 --export
```

all 按顺序检查源文件和 9 种选点路径，以真实求解器复核 2 个物理校验点，先试跑再全量，对每个阶段核验清单、逐条哈希、轨迹父链、求解输出、约束、四航段电耗和归档一致性。选点路径自检的模拟数据只在内存中使用。模式 check 仅做自检与物理校验，pilot 停在试跑核验完成后，verify 仅在已有完整本地结果目录上复核。可用 --export 导出核验后的结果，脚本本身不推送 Git。

- Windows 或 Linux，12 个进程。进程树限制在 12 个不同物理核心上，每核选一个逻辑处理器，底层数值库单线程。不要再并行启动另一份同目录实验。
- 试跑用前 3 个种子，9 种方法，预算 24，27 条轨迹，360 次设计评价。全量使用 12 个种子，9 种方法，预算 48，108 条轨迹，4,032 次设计评价。两个物理校验点另计。全量包含试跑，两阶段复用同一输出目录。
- 每个种子共享 12 个初始点，随后各方法独立求解 36 个新点。种子为 1451000 至 1462000，步长 1000。每轮比较 406 个候选。检查点为 N12、N24、N36、N48。
- 求解器明确返回的允许失败计入评价预算。基础环境或记录校验错误应查明原因，保留现场，不要删除历史或篡改代码继续。中断后在相同环境、相同提交及相同输出目录重跑原命令。若已存在完整阶段归档和校验文件，程序先核验再复用。

## 实验问题

任务为 C10 电动飞机 102 km 航程、750 m 高度的四航段任务。目标是降低端电耗，约束为质量不超过 5670 kg、最低 SOC 不低于 65%、油门在 [0, 1]。不加载既往试验标签。

| 方法 | 用途 |
|---|---|
| V14 | 逐响应共享、分架构细化、并联数投影和条件积分 |
| V13B | 原候选与原联合抽样评分 |
| Local | 保留全局覆盖，局部细化只围绕当前最优与全局领先点 |
| Within | 保留架构名额，各架构只从本架构领先点细化 |
| All | 所有响应残差全共享 |
| State | 仅放电修正残差按化学体系划分 |
| Neighbor | 直接检查相邻并联数 |
| PoolOnly | 新候选生成配原联合抽样评分 |
| IntegralOnly | 原候选集仅在最终排序使用条件积分 |

主终点为 N48 最优可行端电耗。先报告找到可行解的种子数，再按共同可比较种子报告平均值、配对差、95% 重采样区间、胜平负和主动评价可行率。差值按对照减 V14 计算，单位 kWh。Local、Within、All、State 直接检验架构感知的不同作用。

## 结果回传

成功后只提交 results/workstation_v14/。该目录含两阶段原始结果归档、SHA-256、运行清单、核验摘要和各检查点的可读统计表。优先阅读 analysis/s12_N48/summary.csv、paired.csv、by_seed.csv。保留机上原始输出目录。检查公开范围及意外日志中的私有路径，不提交环境、求解器、凭据和临时文件。

新结果分支首次发布可用以下命令。若同名远端分支已经存在，先核对远端结果和提交，禁止强制推送。

```bash
git add -- results/workstation_v14/
git diff --cached --stat
git commit -m "Record verified AACBO V14 pilot and full RCAIDE results"
git push origin HEAD:refs/heads/results/v14-12core
git rev-parse HEAD
git ls-remote origin refs/heads/results/v14-12core
```
