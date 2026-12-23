# AACBO V12 · 工作机返回结果

[完整原始返回包](return.zip) · [SHA-256](return.zip.sha256) · [预定协议](../../confirm12/WORKSTATION.md) · [固定输入](../../confirm12/inputs.json) · [回放及统计代码](../../confirm12/analyze.py)

代码基准 `workstation/v12-12core`，提交 `6f9daeaad0d77618480465c3452b228af0e89291`。本结果分支沿用该提交的算法、输入和阈值。原始 `return.zip` 未重新打包，包含两份锚点、576 份正式评价、逐条摘要与日志、输入、环境清单和八张 CSV。

## 主对照

同一电动 Twin Otter 衍生机的 102 km 任务，12 个种子各 48 种候选。每组 6 份初始历史，先观测 6 个设计，再逐步选取 4 个。8 种策略在固定候选集上逐步揭示结果，实际求解次数不随回放方法数增加。统计按种子配对，每个种子内六份历史等权。

**第 10 次评价后，Port 和完全共享 All 的累计最佳可行电能在 72 对历史上逐对相同**，两者均值均为 75.286974 kWh。两者在这一步有 31 对选了不同设计，故终点持平不代表策略相同。该工况和预算未显示 Port 相对 All 的终点增益，不能据此推断普遍等效。

| 评价次数 | All 减 Port（kWh） | 种子级 95% 描述区间 | Port 胜 / 平 / 负 |
|---|---:|---:|---:|
| 7 | 0.420557 | [0, 1.261670] | 1 / 11 / 0 |
| 8 | 0.005351 | [0, 0.013880] | 2 / 10 / 0 |
| 9 | 0.003540 | [−0.000669, 0.011288] | 1 / 10 / 1 |
| 10 | 0 | [0, 0] | 0 / 12 / 0 |

正值表示 Port 节约电能。N7 均值差来自一个种子。辅助对照 N10 的 Pair 减 Port 为 0.072010 kWh，描述区间 [0.006550, 0.151637]，6 胜、5 平、1 负。该对照不足以证明分响应推断优于完全共享。

## 文件与核验

| 内容 | 可直接阅读的文件 |
|---|---|
| 576 次正式 MDA，328 个可行、248 个物理不可行、0 个数值失败 | [bank.csv](analysis/bank.csv) |
| 2,304 次主动选择和 93,312 行候选评分 | [steps.csv](analysis/steps.csv) · [scores.csv](analysis/scores.csv) |
| 各方法表现、种子级差值和配对汇总 | [performance.csv](analysis/performance.csv) · [by_seed.csv](analysis/by_seed.csv) · [paired.csv](analysis/paired.csv) |
| 未见组合预测及决策诊断 | [unseen.csv](analysis/unseen.csv) · [bounds.csv](analysis/bounds.csv) |
| 运行环境、源码摘要、核数及各批累计耗时 | [manifest.json](manifest.json) · [run.json](run.json) · [checkpoints.json](checkpoints.json) |

12 个物理核，每核一个单线程工作进程。两锚点验收通过，均未加入正式样本。144、288、432、576 四次检查均完成，主进程正常退出。启动器记录总耗时约 759 秒，进程树工作集采样峰值 7,197 MiB。已核对 22 个源文件与输入指纹、全部 578 个原始 JSON 摘要、候选评分最大值和选中索引。复核 ZIP 时，在本目录运行：

```powershell
(Get-FileHash .\return.zip -Algorithm SHA256).Hash -eq (Get-Content .\return.zip.sha256).Split(' ')[0]
```

完整日志和原始航段在包内的 `anchors/` 与 `raw/`。`analysis/` 中的 CSV 与包内同名文件逐字节一致。`checkpoints.json` 是从本机启动器单独导出的资源记录。
