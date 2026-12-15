# Phase 0 阶段交付与审计报告

- 日期：2026-12-15
- 阶段：Phase 0（数据契约、清洗与防泄露管线）
- 状态：**HARD STOP，等待项目负责人审核**。没有编写任何 Phase 1 代码，`src/baselines/`、`src/prior_engine/`、`src/model/`、`src/eval/` 只有空的 `__init__.py`。
- 代码版本：本地 git `07cffb6`（全部代码）；之后的提交只添加生成的报告、冻结划分和本审计报告。没有推送到 GitHub。

## 1. 自动化门禁

| 门禁 | 结果 |
| --- | --- |
| `pytest tests/test_no_leakage.py` | **24 / 24 通过** |
| 全部测试 `pytest` | **53 / 53 通过**（约 16 秒） |
| `reports/phase0_data_summary.md` | 已生成：6 个险种的有效公司数、保费分位数、负增量公司占比、上下三角缺失统计 |

复现命令（在 `D:\ReservingPFN` 下）：

```powershell
python -m uv run python scripts/download_schedule_p.py --verify-only
python -m uv run python scripts/run_phase0.py
python -m uv run pytest tests/test_no_leakage.py -v
```

## 2. 交付物

| 文件 | 内容 |
| --- | --- |
| `src/data/schedule_p.py` | 读取两版 CAS 文件、10×10 矩阵、上下三角隔离、EP 归一化特征、F1/F2 过滤、公司划分 |
| `src/data/pipeline.py` | 组装流程；`observed/` 与 `targets/` 分目录落盘；只读上三角的 `load_observed` |
| `src/data/phase0_report.py` | 生成数据摘要、剔除清单、人工抽查样本 |
| `src/utils/device.py` | 设备自动检测 cuda → mps → cpu，张量一律 float32 |
| `src/utils/seed.py`、`src/utils/run_record.py` | 全局种子；每次运行落盘配置、git commit、环境、日志、输出文件 SHA-256 |
| `configs/phase0_data.yaml` | 数据契约，过滤规则与划分标为 FROZEN |
| `scripts/download_schedule_p.py`、`scripts/run_phase0.py` | 下载并校验原始数据；Phase 0 一键运行 |
| `tests/test_no_leakage.py`、`tests/test_schedule_p.py`、`tests/test_device.py` | 金丝雀防泄露测试、公式与规则测试、设备测试 |
| `reports/phase0_data_summary.md` | 数据摘要（门禁要求的报告） |
| `reports/phase0_exclusions.csv` | 公开剔除清单，逐家公司列出规则与诊断值（666 条公司-险种记录） |
| `reports/phase0_audit_samples.md` | 3 家真实公司的原始值、处理后矩阵、特征与 R_i 逐项对照 |
| `data/splits/company_split.csv` | 冻结的 GRCODE → validation / test 划分 |
| `data/raw/SHA256SUMS.txt` | 12 个原始 CSV 的 SHA-256（CSV 本身不进 git，可重新下载并校验） |

## 3. 主要结果（主数据集 1988–1997）

| 险种 | 原始 | F1 剔除 | F2 剔除 | 保留 | 验证折 | 测试集 |
| --- | --- | --- | --- | --- | --- | --- |
| ppauto | 146 | 54 | 0 | 92 | 14 | 78 |
| comauto | 158 | 66 | 0 | 92 | 14 | 78 |
| wkcomp | 132 | 67 | 1 | 64 | 10 | 54 |
| medmal | 34 | 20 | 0 | 14 | 2 | 12 |
| othliab | 239 | 83 | 4 | 152 | 23 | 129 |
| prodliab | 70 | 36 | 4 | 30 | 4 | 26 |
| **合计** | 779 | 326 | 9 | 444 | 67 | 377 |

1998–2007 版按同样规则处理：772 → 441 保留（验证 68，测试 373）。全部保留公司的上三角与下三角都完整（无缺行格点），目标 R_i 全部有限。

## 4. 我替你做的决定（请逐条确认或否决）

**决定 1：上三角缺失率阈值 F2 = 50%。** 剔除条件是 55 个上三角格点中“空格点”超过一半（≥ 28 格）。空格点定义为原始文件缺这一行，或累计已付、Part 2 已发生、bulk & IBNR 三者同时为 0。理由如下。

- CAS 1988–1997 文件里每家公司都是完整的 100 行，所谓“缺失”实际表现为整格全 0。通过 F1 的公司中，空格点占比的分布集中在 0，长尾稀疏，没有天然断点，所以我用最容易解释的“多数格点为空”作为界线。
- 阈值敏感性（主数据集，通过 F1 后会被剔除的公司数）：阈值 0% 剔除 43 家，10% 剔除 30 家，25% 剔除 18 家，50% 剔除 9 家，75% 剔除 5 家。低于 50% 的阈值主要会剔除 othliab 和 prodliab 里业务稀疏但真实的小型互助保险公司。这类公司正是边界 5（公司体量分层）需要的样本，我不想误杀。
- 被 F2 剔除的 9 家（主数据集）空格点占比在 53% 到 100% 之间，其中 3 家 100% 或 98% 为空（German Mut prodliab、Keystone wkcomp、Vermont Mut prodliab），属于典型的空壳记录。
- 只用上三角与保费判断，金丝雀测试证明下三角取任何值都不改变剔除结果。

**决定 2：已发生口径用案件已发生（IncurLoss − BulkLoss）。** Schedule P Part 2 的已发生包含公司自己计提的 bulk 与 IBNR。如果直接用它，`case_reserve_lr` 实际上是公司自己的总准备金估计，模型可以学会“抄公司答案”，零样本结论会被削弱。Meyers（2012，CAS E-Forum）用的也是 Part 2 减 Part 4。配置里保留了 `incurred_definition: total` 选项，供以后做消融。

**决定 3：r_total 的分母是 10 个事故年全部 EP 之和。** r_total = Σ_{i=2..10} R_i / Σ_{i=1..10} EP_i，与契约中的 |R̂ − R| / Σ EP_i 一致。规格书没有写明分母是否含事故年 1，请确认。

**决定 4：1998–2007 版的用途。** CAS 在 2025 年 12 月发布了 1998–2007 新版数据（页面更新于 2026-03），我一并下载并用完全相同的规则处理。我的建议是只把它当作**样本外时间检验集**，单独汇报，从不用于调参。注意一个时间重叠：1998–2007 版的上三角（日历年 1998–2007）正好落在 1988–1997 版下三角的日历年区间里，所以任何在 1988–1997 上评测的东西都绝不能用 1998–2007 的数据拟合或调参。请决定：(a) 作为第二测试集；(b) 暂不使用。

**已执行的你的决定：** 15% 验证 / 85% 测试，划分单位是 GRCODE，在所有险种、两个数据集之间统一，同一家公司不会在一个险种里做验证、在另一个险种里做测试。按险种分层后，每个险种的验证占比在 13.3% 到 15.6% 之间（1998–2007 版 prodliab 为 20.8%，只有 24 家）。medmal 主数据集只有 14 家，验证折只有 2 家，诊断时样本很小，Phase 3A 规格书建议的 MVP 险种 comauto 有 14 家验证公司。

## 5. 如实记录的数据问题

1. **F1 剔除比例高（主数据集 326 / 779 = 42%）。** 这是规格书写死的规则：任一事故年净已赚保费 ≤ 0 就剔除。被剔除的公司大多是前几个事故年没有保费（新进入者）或最后几年没有保费（退出者），只有部分事故年数据，不属于“完整 10 年账簿”。保留下来的长尾险种公司和含负增量的公司都没有被这条规则误杀（见第 6 节负增量统计）。
2. **1998–2007 版 wkcomp 的源数据缺陷。** 有 22 家正常经营的公司，只有事故年 2001 的直接、分出、净保费三个字段全部为 0，而该年赔付正常（例如 MO Employers Mut：2000 年 EP 84,697，2001 年 EP 0，2001 年首期已发生 79,496）。F1 因此剔除了它们，1998–2007 版 wkcomp 只保留 48 家。我没有插补保费，因为插补本身是一个建模选择，需要你决定。这只影响扩展数据集。
3. **负增量与非单调普遍存在，全部保留。** 主数据集保留公司中，含负已付增量的公司占 45%（wkcomp）到 86%（medmal）；含负案件已发生增量的公司超过 95%。累计已付为负的公司有 25 家，案件准备金为负（案件已发生 < 已付）的公司有 144 家。这些都没有清洗。
4. **下三角里的负准备金。** 主数据集中 4 家公司总准备金为负，122 家至少有一个事故年 R_i < 0（多为车险的追偿与残值回收）。这会影响 Phase 1 的 ODP Bootstrap，届时需要如实记录失败与回退。
5. **数据结构核查通过。** 两版文件都没有重复行；DevelopmentYear = AccidentYear + Lag − 1 全部成立；同一事故年的 EP 在各进展期完全相同；保留公司没有任何缺行格点。

## 6. 防泄露设计（审计时请重点看这里）

- 只有 `CompanyRecord` 持有下三角。估计器只能拿到 `ObservedTriangle`，它由 `observe()` 复制上三角生成，下三角强制为 NaN，构造时会检查，数组只读。
- `extract_features`、`incurred_cum`、`upper_empty_cells`、`exclusion_reason` 只接受 `ObservedTriangle`，传入完整记录会直接报 TypeError。
- 唯一读取下三角的函数是 `reserve_targets`，结果写入单独的 `targets/` 目录。`load_observed` 读取时会再检查一次下三角是否全为 NaN。
- 归一化只有一种：第 i 行除以自己的 EP_i。没有任何跨格点、跨事故年或跨公司的均值、标准差、最大值缩放。
- 事故年属性（EP、Single、Posted Reserve）只从上三角的行读取。
- 金丝雀测试覆盖三层：
  1. 合成三角形：200 个三角形 × 4 种金丝雀（1e9、−1e9、NaN、inf）× 2 种已发生口径，外加随机噪声，断言特征、剔除决定、空格点统计逐位相同。
  2. 真实数据端到端：把两个数据集所有下三角行（超过 5 万行）的全部数值列（赔付、保费、Posted Reserve、Single）改成 1e9 或 NaN，重新跑完整流程，断言公司诊断表、剔除结果、公司划分、上三角数组、特征、落盘的 `observed/` 文件全部逐位相同。
  3. 阳性对照：同样的篡改必须改变目标 R_i；一个故意用全矩阵最大值缩放的“泄露版”归一化必须被同一检查抓到。两项都通过，说明金丝雀测试是真实有效的。

## 7. 环境与偏离规格书之处

- 机器：Windows 11 笔记本，Intel Core Ultra 9 285H（16 核），32 GB 内存，没有 NVIDIA GPU，所以自动检测结果为 CPU。
- 环境：uv 管理的 Python 3.12.16，PyTorch 2.15.0（CPU 版），NumPy 2.5.5，pandas 3.1.2，chainladder 0.10.1，statsmodels 0.15.0。精确版本锁在 `uv.lock`。
- 与规格书的差异：
  - 规则 4 原文针对 Mac Studio 的 MPS。按你的指示改为自动检测 cuda → mps → cpu，float32 不变。NumPy 预处理用 float64 做精确算术，在特征输出处转为 float32；进入任何张量的数据都是 float32。
  - 项目根目录是 `D:\ReservingPFN`，规格书文件保持原名 `reservingpfn_agents.md`，没有改名为 `AGENTS.md`。
  - 原始 CSV 与 `data/processed/` 不进 git，靠下载脚本和 SHA-256 保证可复现。以后推到 GitHub 时如需附带数据，可以再改。

## 8. 必须由你亲自复核的审计项

- [ ] **审计数据泄露**：打开 `src/data/schedule_p.py`（重点：`observe` 第 255 行、`reserve_targets` 第 268 行、`extract_features` 第 323 行、`exclusion_reason` 第 391 行）和 `tests/test_no_leakage.py`（重点：第 186 行真实数据端到端金丝雀、第 141 和 150 行两个阳性对照）。确认没有任何代码用全矩阵均值或标准差缩放，且金丝雀测试真实有效。
- [ ] **审计精算口径**：打开 `reports/phase0_audit_samples.md`，对照原始 CSV 抽查 3 家公司：ppauto GRCODE 10022（Agway Ins Co）、wkcomp GRCODE 3240（NC Farm Bureau Ins Grp）、medmal GRCODE 33111（MHA Ins Co）。手动核对 `paid_cum_lr`、`incurred_cum_lr`、`case_reserve_lr` 和 R_i = Paid_{i,10} − Paid_{i,11−i}。
- [ ] **审计过滤透明度**：查看 `reports/phase0_exclusions.csv` 和数据摘要第 3.1 至 3.3 节，确认剔除比例合理，没有把长尾或含负增量的正常公司误杀。请特别看第 4 节决定 1 的 9 家 F2 剔除公司，以及第 5 节第 2 条的 wkcomp 保费缺陷。
- [ ] **确认第 4 节的 4 个决定**：F2 阈值 50%；案件已发生口径；r_total 分母；1998–2007 版的用途。

**放行指令**：审核通过后请回复 `APPROVE PHASE 0 -> START PHASE 1`。如有问题，我会在 Phase 0 内修复并重新提交审核。

## 9. 审核结论（2026-12-15，项目负责人 Jingxi）

- 放行：`APPROVE PHASE 0 -> START PHASE 1`。三项核查（数据泄露、精算口径、过滤透明度）全部通过；负责人用独立脚本重算了 3 家抽查公司和剔除清单，结果一致。
- 冻结确认：`incurred_definition = case`（IncurLoss − BulkLoss）；F1、F2（50%）规则不变；不插补 1998–2007 版 wkcomp 2001 事故年保费缺陷，并在论文数据章节透明说明。
- r_total 分母（10 个事故年 EP 之和）：负责人按此口径重算样本并确认一致。
- 数据集角色：`cas_1988_1997` 为主基准集（对齐 Meyers & Shi、DeepTriangle 等文献）；`cas_1998_2007` 为跨年代时间外推基准集（out-of-time / regime-shift test）。Phase 1 起所有基准在两套数据上分别汇报。
