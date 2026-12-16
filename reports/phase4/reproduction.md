# Phase 4 复现记录（2026-12-16 UTC）

## 第 6 版（提交 2ee7940，审计报告第 6 版：第四轮（最终）意见）

判定方式与第 3–5 版相同。新增进入比对范围：第三轮复核数字的仓库复算（`review_check_bootstrap.csv`，`run_phase4_review_check.py`，公司整群 bootstrap 50 万次）、加入这张表后的 post hoc 比较计数（`posthoc_comparison_count.csv`）、写明 p 值算法的 `table_significance.tex` 标题。没有新的推理或训练。

| 环境 | 起点 | logits 最大偏差：主模型 / 冷启动 k = 4、5 / 冷启动曲线 / 冷启动 k = 7、9 | 重写的表格 | 结果 | 用时 |
| --- | --- | --- | --- | --- | --- |
| Mac Studio（Apple M4 Max），只用 CPU | **全新克隆**提交 2ee7940（临时目录 /tmp）→ `uv sync` → 下载并按 SHA-256 校验原始数据 → `run_phase0.py` → 复现脚本 | 2.24e-05 / 0 / 0 / 1.35e-05 | 57 个：逐位一致 25，数值等价 32，失败 0 | 退出码 0 | 全流程 131 秒（复现脚本 103 秒） |
| Windows 笔记本（x86），只用 CPU | 工作目录原地运行，提交 2ee7940 | 0 / 9.78e-06 / 1.80e-05 / 0 | 58 个：逐位一致 47，数值等价 11，失败 0 | 退出码 0 | 698 秒 |

- Mac 上数值等价表格的最大绝对偏差 3.6e-4（`coldstart_curve_company_metrics.csv`）；笔记本上 2.7e-4（`coldstart_company_metrics.csv`、`coldstart_curve_company_metrics.csv`）。
- 新表 `review_check_bootstrap.csv`：笔记本逐位一致；Mac 数值等价（最大绝对偏差 6.5e-10），因为它的输入 `company_metrics.csv` 在 Mac 上重新打分后只差最后几位。`posthoc_comparison_count.csv` 和 `table_significance.tex` 两边都逐位一致。
- 笔记本比 Mac 多重写 `baseline_quantiles.csv`（逐位一致）。笔记本用时较长：运行期间 Mac 的复现和我在笔记本上的其他工作同时进行。
- Mac 第一次尝试时 SSH 连接超时（网络暂时不通），约 5 分钟后连上，再从头运行，上表是这次的结果。
- 运行后笔记本工作目录中重写的文件已用 `git checkout` 恢复；Mac 的临时克隆在核对后删除（Mac 上另一个会话的工作目录 `~/ReservingPFN-bench` 未动）。

## 第 5 版（提交 00315dc，审计报告第 5 版：第三轮审稿）

判定方式与第 3、4 版相同。新增进入比对范围：冷启动 k = 4、5 的 Holm 列和统一后的冷启动区间、BF 变体的相对变化和逐三角形 CRPS、区间端点的蒙特卡洛精度（`run_phase4_coldstart_bootstrap_mc.py`）、post hoc 比较计数（`run_phase4_comparison_count.py`）、主表和边界表新增的区间宽度与 `n_mdape` 列、论文新表 `table_main_intervals.tex`。没有新的推理或训练。

| 环境 | 起点 | logits 最大偏差：主模型 / 冷启动 k = 4、5 / 冷启动曲线 / 冷启动 k = 7、9 | 重写的表格 | 结果 | 用时 |
| --- | --- | --- | --- | --- | --- |
| Mac Studio（Apple M4 Max），只用 CPU | **全新克隆**提交 00315dc（临时目录 /tmp）→ `uv sync` → 下载并按 SHA-256 校验原始数据 → `run_phase0.py` → 复现脚本 | 2.24e-05 / 0 / 0 / 1.35e-05 | 56 个：逐位一致 25，数值等价 31，失败 0 | 退出码 0 | 全流程 126 秒（复现脚本 100 秒） |
| Windows 笔记本（x86），只用 CPU | 工作目录原地运行，提交 00315dc | 0 / 9.78e-06 / 1.80e-05 / 0 | 57 个：逐位一致 46，数值等价 11，失败 0 | 退出码 0 | 382 秒 |

- Mac 上数值等价表格的最大绝对偏差 3.6e-4（`coldstart_curve_company_metrics.csv`）；笔记本上 2.7e-4（`coldstart_company_metrics.csv`、`coldstart_curve_company_metrics.csv`）。
- 新表：`posthoc_comparison_count.csv`、`table_main_intervals.tex` 两边逐位一致；`coldstart_bootstrap_mc.csv` 两边数值等价（最大绝对偏差 Mac 1.3e-08，笔记本 1.7e-09），`coldstart_bf_sensitivity_crps.csv` 两边数值等价（7.2e-07、1.8e-07）。
- 笔记本比 Mac 多重写 `baseline_quantiles.csv`（逐位一致）。
- 运行后笔记本工作目录中重写的文件已用 `git checkout` 恢复；Mac 的临时克隆在核对后删除。

## 第 4 版（提交 8ffc3bd，审计报告第 4 版：500 万种子复核）

判定方式与第 3 版相同。新增：复现脚本用 `run_phase4_ablations_eval.py --retable` 从提交的逐三角形消融指标重建 `table_ablations.csv`（含 500 万的三个种子），所以它和配对检验 `ablation_significance.csv` 都在比对范围内；逐三角形评测本身需要不在仓库里的 checkpoint，仍不在复现范围内。

| 环境 | 起点 | logits 最大偏差：主模型 / 冷启动 k = 4、5 / 冷启动曲线 / 冷启动 k = 7、9 | 重写的表格 | 结果 | 用时 |
| --- | --- | --- | --- | --- | --- |
| Mac Studio（Apple M4 Max），只用 CPU | **全新克隆**提交 8ffc3bd（临时目录 /tmp）→ `uv sync` → 下载并按 SHA-256 校验原始数据 → `run_phase0.py` → 复现脚本 | 2.24e-05 / 0 / 0 / 1.35e-05 | 52 个：逐位一致 23，数值等价 29，失败 0 | 退出码 0 | 全流程 102 秒（复现脚本 70 秒） |
| Windows 笔记本（x86），只用 CPU | 工作目录原地运行，提交 8ffc3bd | 0 / 9.78e-06 / 1.80e-05 / 0 | 53 个：逐位一致 44，数值等价 9，失败 0 | 退出码 0 | 229 秒 |

- Mac 上数值等价表格的最大绝对偏差 3.6e-4（`coldstart_curve_company_metrics.csv`）；笔记本上 2.7e-4（`coldstart_company_metrics.csv`、`coldstart_curve_company_metrics.csv`）。
- `table_ablations.csv` 两边逐位一致；`ablation_significance.csv` Mac 逐位一致，笔记本数值等价（最大相对偏差 3.3e-15）。
- 笔记本比 Mac 多重写 `baseline_quantiles.csv`（逐位一致）。
- 运行后笔记本工作目录中重写的文件已用 `git checkout` 恢复；Mac 的临时克隆在核对后删除。

## 第 3 版（提交 c057c55，审计报告第 3 版，第二轮审稿 P0-3）

判定方式改为三类，并且推理超差会让脚本失败：

- 逐位一致：字节完全相同（忽略换行符差异）。
- 数值等价：行、列和文本相同，每个数字满足 |a − b| ≤ 1e-6 + 1e-3 × max(|a|, |b|)。
- 失败：其他情况。
- 任何一组 logits 最大偏差超过 1e-4，或任何表格失败，脚本以退出码 1 结束。
- 表格由提交的预测文件打分；新推理只用来证明它能复现这些文件。不在复现范围内的步骤（训练、Phase 1 基准预测、通胀注入重跑、PIC 测试集运行、消融等模型的评测、解析后验检验）在运行结束时逐项列出。

| 环境 | 起点 | logits 最大偏差：主模型 / 冷启动 k = 4、5 / 冷启动曲线 | 重写的表格 | 结果 | 用时 |
| --- | --- | --- | --- | --- | --- |
| Mac Studio（Apple M4 Max），只用 CPU | **全新克隆**提交 c057c55 → `uv sync` → 下载并按 SHA-256 校验原始数据 → `run_phase0.py` → 复现脚本 | 2.24e-05 / 0 / 0 | 46 个：逐位一致 25，数值等价 21，失败 0 | 退出码 0 | 全流程 74 秒 |
| Windows 笔记本（x86），只用 CPU | 工作目录原地运行，提交 050ea23（表格与 c057c55 相同） | 0 / 9.78e-06 / 1.80e-05 | 47 个：逐位一致 39，数值等价 8，失败 0 | 退出码 0 | 177 秒 |

- Mac 上数值等价表格的最大绝对偏差 1.7e-4（`company_metrics.csv`）；笔记本上 3.6e-4（`coldstart_curve_company_metrics.csv`）。有几个表格只在最后几位二进制上不同（约 1e-16），按新口径归为数值等价。
- 第 2 版及以前的“完全一致”按旧口径（先减 1e-6 绝对误差、相对偏差 ≤ 1e-9）判定，其中包含了现在归为数值等价的表格。

## 第 2 版（提交 12e8319，审计报告第 2 版）

本版起，复现脚本还会重算冷启动完整曲线（`run_phase4_coldstart_curve.py --rescore`），并且只统计本次运行实际重写的表格（第 1 版把没有重算的表格也算作一致）。

| 环境 | 起点 | logits 最大偏差：主模型 / 冷启动 k = 4、5 / 冷启动曲线 | 重写的表格 | 用时 |
| --- | --- | --- | --- | --- |
| Mac Studio（Apple M4 Max），只用 CPU | **全新克隆**提交 12e8319 → `uv sync` → 下载并按 SHA-256 校验原始数据 → `run_phase0.py` → 复现脚本 | 2.24e-05 / 0 / 0 | 43 个：37 个完全一致，6 个只有 float32 级差异（最大相对偏差 1.5e-4），不一致 0 个 | 全流程 71 秒 |
| Windows 笔记本（x86），只用 CPU | 工作目录原地运行 | 0 / 9.78e-06 / 1.80e-05 | 44 个：41 个完全一致，3 个只有 float32 级差异（最大相对偏差 2.8e-4），不一致 0 个 | 170 秒 |

- 冷启动曲线的提交预测是在 Mac CPU 上算的，所以在 Mac 上逐位一致，在笔记本上只有 float32 级差异；主模型正好相反。
- 不在一键复现范围内：所有模型的训练、消融模型的评测（需要不在仓库里的 checkpoint）、PIC 的测试集运行、解析后验检验、通胀注入的基准重跑。复现脚本使用这些步骤提交的结果文件。

## 第 1 版

命令：`python scripts/reproduce_paper.py`。脚本在 CPU 上重新推理主模型和冷启动扩展模型，重新计算全部表格（主结果、边界条件、冷启动、消融检验、整群 bootstrap、事后分析、稀疏诊断、论文 LaTeX 表格），再与 git HEAD 中的提交版本逐个比较。

| 环境 | 起点 | 主模型 logits 最大偏差 | 冷启动模型 logits 最大偏差 | 44 个表格的比对结果 | 用时 |
| --- | --- | --- | --- | --- | --- |
| Mac Studio（Apple M4 Max，macOS 26.5.1），只用 CPU | **全新克隆**提交 c48d1f4 → `uv sync` → `scripts/download_schedule_p.py`（按 SHA-256 校验原始数据）→ `scripts/run_phase0.py` → 复现脚本 | 2.24e-05 | 0 | 38 个完全一致；6 个只有 float32 级别的差异（最大相对偏差 1.5e-4）；不一致 0 个 | 全流程 67 秒 |
| Windows 笔记本（x86，只用 CPU） | 工作目录原地运行 | 0 | 9.78e-06 | 42 个完全一致；2 个只有 float32 级别的差异（最大相对偏差 8.8e-5）；不一致 0 个 | 136 秒 |

- 主模型的提交预测是在笔记本 CPU 上算的，冷启动模型的提交预测是在 Mac CPU 上算的，所以各自在“本机”上逐位一致，跨 CPU 架构时只有 float32 级别的差异。差异集中在 99.5% 区间宽度和 0.9975 分位 pinball 等极端分位数上。
- 判定口径：先减去 1e-6 的绝对误差，再算相对偏差；不超过 1e-9 算完全一致，不超过 1e-3 算 float32 级别，超过 1e-3 算不一致。
- 消融模型、冷启动模型与通胀注入的重新训练和重跑不在一键复现范围内（需要 Mac Studio 的 MPS，或笔记本上约 2.3 小时）。复现脚本使用这些步骤提交的逐公司结果文件。
- 真正独立的复现（另一个人、另一台机器、不看本线程）和跨模型审计需要由负责人完成。
