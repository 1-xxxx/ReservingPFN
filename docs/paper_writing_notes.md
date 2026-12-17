# 论文写作约定（第二轮审稿 P2，2026-12-16；第三、四轮审稿更新；补充基准比较 A1–A3）

本文件记录写论文时必须遵守的口径与措辞，来源是第二轮审稿意见的 P2 部分、第三轮审稿意见（审计报告 §11.2）和第四轮（最终）意见（§11.3）。这些“审稿意见”都来自 AI 辅助复核，不是期刊审稿或独立的同行评审（见 §5）。审计报告（`reports/phase4_audit_report.md`）是内部记录，可以出现审批与流程用语；论文正文、图表标题和补充材料不可以。

## 1. 标题与定位

- 工作标题（采纳审稿建议）：**Actuarially Informed Amortized Bayesian Inference for Probabilistic Loss Reserving under Data Scarcity**。
- 方法名仍为 ReservingPFN。正文把它定位为“以精算结构先验做摊销贝叶斯推断的概率准备金方法”，不定位为“通用基础模型”，也不把效果归功于 Transformer 结构（§5.2 的 MLP 对照没有发现差异）。

## 2. 术语与口径

| 概念 | 论文中的写法 | 说明 |
| --- | --- | --- |
| 最终赔付（ultimate） | cumulative paid losses at development year 10 | 本研究没有尾部因子；“ultimate”只表示累计已付到第 10 个进展年。第一次出现时定义，表 `table_main_test.tex` 的标题已写明。 |
| 总准备金（目标） | ultimate minus the latest paid diagonal, divided by the triangle's net earned premium | 所有方法、所有表格同一口径。 |
| Phase 2 的先验检查 | prior predictive checks | 引用 Box (1980)、Gabry et al. (2019)。不写 “Phase 2 checks” 或 “PPC 审计”。 |
| 零样本版本 | ReservingPFN (zero-shot) | 只在合成三角形上预训练，不做任何公司层面的微调。不写“结构上不可能泄露”。 |
| 校准版本 | ReservingPFN with validation calibration | 一个区间放宽系数 s = 1.43，在测试集打开前用 135 个验证集三角形拟合并预先登记。正文不用 “R8”，预登记规则编号只出现在附录。 |
| 冷启动模型 | extension model (variable-length cold-start version) | 与主模型同一先验，只用合成数据训练。冷启动结果是截断成熟公司得到的模拟，是真实新公司表现的乐观估计。 |
| k = 1 | 只观测到最近一个事故年的第一个进展期 | 写“最终赔付中大部分尚未支付，其中一部分尚未报案”。**不要写**“几乎所有赔款都还没发生”。 |
| 无显著差异 | not shown to differ / no significant difference was found | 不写 “equivalent” 或 “equal”。区间宽度要同时给出。 |
| 跨期校准 | 只有用单一数据期拟合 s、在另一数据期评估的那两行是跨期的 | 先验设计看过两期的验证集公司，预先登记的 s = 1.43 也用了两期，二者都不是跨期的。 |
| Solvency II | 不声称满足 | SCR 对应一年期基本自有资金（basic own funds）的 99.5% VaR（Directive 2009/138/EC Article 101），是全部风险模块汇总后的资本要求。一年期 CDR 是准备金风险评估中常用的一年期口径，不是 SCR 本身，**不要把两者等同**。本文评估到最终赔付的分布。一年期 CDR 写入论文的 Future work，不补做（2026-12-16 用户决定）。 |
| p 值 | p-values as computed (normal approximation) | 不写 “exact p-values”。DM：损失差均值除以标准误，双侧正态 p。Wilcoxon：scipy 默认，N > 50 正态近似（不做连续性校正），N ≤ 50 且无零差值和并列值时精确分布（只有 medmal、prodliab 两个险种子集）。 |
| 冷启动校准 | s = 1.21, fitted on validation triangles truncated to k = 4 and 5 by the procedure specified before the cold-start evaluation | 程序是预先规定的，数值是在评测运行中读取目标值后只用验证集算出的。不写“预先登记的数值”或 “pre-registered value”；写明测试真值没有参与拟合。 |
| 训练量的多次运行 | independent training runs, paired on the same test triangles | 每次运行的初始化种子和数据种子都不同。不写 “same seed” 或“同一种子编号配对”；运行编号只是标签。 |
| 冷启动的 BF 变体 | BF with parameter and process risk | 不写 “the strongest BF”：k = 2、3 时预先规定的 BF 更好。 |
| 边界性结果 | borderline: the interval end lies within Monte Carlo error of zero | 冷启动 k = 8 对预先规定 BF 的公司等权区间（以及 k = 6、7、8 的 s = 1.21 版各一个端点）。不写成显著，也不当作“没有差异”的证据；报告 50 万次重抽的端点和蒙特卡洛误差（`coldstart_bootstrap_mc.csv`）。 |
| MdAPE | median APE over the 733 triangles with a non-zero true reserve | 750 个测试三角形中 17 个真实准备金为 0，APE 无定义；表注写明。 |
| 区间宽度 | mean width of the central 75 %, 90 %, 95 % and 99.5 % intervals | 预登记要求四个水平都报告（`table_main_intervals.tex`）。平均宽度受少数三角形支配（ODP、Bayes CSR 的 99.5% 宽度），正文同时提中位数宽度。 |
| 测试集推理次数 | the pre-registered model was evaluated on the test set once, with predictions saved before targets were read | 只指预登记主模型的首次正式评测。冷启动、消融、多次运行、容量、PIC 等测试集推理都在之后，写作 post hoc。 |

## 3. 因果表述：先验偏差只作假设

- 写法：“The under-coverage on real data is **consistent with** a gap between the synthetic prior and real triangles.” 不写 “is caused by” 或 “can only come from”。
- 支持这一假设的三条证据，逐条列出、各自注明局限：
  1. 解析后验检验中没有过度锐化（标准差反而平均高估 22.2%，99.5% 分位平均高 0.723 个后验标准差）；局限：共轭先验比冻结先验简单得多。
  2. 训练越充分，合成验证损失越低，真实数据上的覆盖率越低（各 3 次独立运行的 95% 覆盖：50 万 95.1%–96.4%，200 万 84.8%–86.3%，500 万 81.5%–83.1%）；局限：200 万到 500 万的降幅只有约 3 个百分点，我们没有对覆盖率做配对检验，只是三次运行的范围不重叠（审稿人的整群区间见下）。
  3. 一个验证集拟合的放宽系数就能恢复覆盖率；局限：这只说明偏差主要表现为区间宽度，不说明来源。
- 同样，缩放与容量对照只写“在当前先验下，增加训练量、模型大小或改变结构都没有观察到真实数据上 CRPS 的稳定改善”，不写“瓶颈一定是先验”。训练量部分写“超过 50 万后未观察到稳定改善”（no consistent improvement was observed beyond 500,000 triangles；三档各 3 次独立运行），不写“训练越多越差”，也不写“属于种子噪声”：原版 CRPS 的三次运行平均略升（0.0332、0.0343、0.0352），但按运行配对的 6 组中没有一组在所有口径上一致显著；第 1 版“50 万优于 200 万”在另两组配对中没有重现，只有三次运行，不能断定它的来源。
- 覆盖率随训练量下降：仓库脚本 `scripts/run_phase4_review_check.py` 的公司整群 bootstrap（50 万次，三角形等权，`reports/phase4/review_check_bootstrap.csv`，在一键复现范围内）给出三次运行平均的 95% 覆盖率差，500 万相对 50 万 −13.42 个百分点 [−15.70, −11.20]，相对 200 万 −3.20 个百分点 [−4.67, −1.78]；审稿人的独立估计与此一致。论文引用仓库的数字，并写明区间只含测试三角形的抽样不确定性，不含重新训练的不确定性，也不是预先登记的检验。
- 主模型的稳健性：同配置另两次独立运行的测试集 CRPS 为 0.0345 和 0.0363（主模型 0.0348），可在正文或补充材料中说明主结果不依赖某一次运行；主结果仍只报告预先选定的主模型。

## 4. 多重比较的范围

- **预先登记的确认性分析**：全测试集（750 个三角形）上 ReservingPFN（零样本）对 6 个基准比较（Mack、ODP bootstrap、BF、Bayes CSR、Bayes CSR 加 R4 处理、DeepTriangle）的 CRPS，主指标；报告 Wilcoxon 与 DM 实际算出的 p 值（N = 750，两者都是正态近似，见 §2 的 p 值一行），Holm 在这 6 个比较内校正。
- **预先登记的次要分析**：RRE、校准版本、按数据期和险种的分组（`significance.csv`），Holm 只在同一模型、同一损失、同一分组的 6 个比较内校正，各分组之间不再校正。
- **稀疏分层只有描述统计**（第四轮更正：此前把稀疏层也写成 `significance.csv` 的分组，不对）。R3 要求每个评测报告全样本和稀疏/非稀疏分层的均值与中位数，这是描述性的：`table_test_r3.csv`（分层均值、中位数和覆盖率）和 `sparse_diagnostic.csv`（15 个稀疏三角形的逐个结果与先验占比）。没有对稀疏层（15 个三角形）做任何显著性检验，它也不在任何 Holm 族里。论文中只能写描述性比较（例如“在 15 个稀疏三角形上 CRPS 均值高于 BF 和 DeepTriangle”），不能写“显著更差”。
- **测试集打开后增加的分析（post hoc，探索性）**：公司整群 bootstrap、只用已付对照、冷启动曲线与 BF 敏感性、消融与多次运行、PIC 及其阈值敏感性、尾部指标、一致性、解析后验检验，以及补充基准比较 A1–A3（§7）。
  - 计数方法（第三轮审稿更正，第四轮加入复核复算表）：最初 8 张结果表共 392 行（`cluster_bootstrap.csv` 156、`coldstart_vs_bf.csv` 80、`coldstart_curve_significance.csv` 64、`ablation_significance.csv` 34、`pic_ok_significance.csv` 28、`coldstart_significance.csv` 16、`pic_significance.csv` 8、`pic_threshold_sensitivity.csv` 6）。392 是行数，不是不同比较的个数。`scripts/run_phase4_comparison_count.py` 把每一行映射为（模型 A、模型 B、损失、三角形集合）再去重：`coldstart_vs_bf.csv` 中对预先规定 BF 的 20 行与冷启动显著性表是同一比较，`pic_threshold_sensitivity.csv` 中预先定义阈值的一行与 `pic_significance.csv` 是同一比较（重新拟合 PIC），共 21 行重复。第四轮新增 `review_check_bootstrap.csv`（6 行，复算审稿人的 50 万次 bootstrap）：其中 PFN − BF 和 PFN − DeepTriangle 两行与 `cluster_bootstrap.csv` 是同一比较，另 4 行（R8 − 原版、三次运行平均的 CRPS 差和两个覆盖率差）是新的。
  - 结果（`reports/phase4/posthoc_comparison_count.csv`，在一键复现范围内）：11 张表共 454 行，36 行重复，**去重后 418 个不同的比较**；其中 72 个是对预登记比较（`significance.csv` 中 PFN 对 6 个基准，全测试集和两个数据期，CRPS 与 RRE）补算的公司整群区间，**新的 post hoc 比较 346 个**。论文修订（`docs/paper_revision_plan.md`）加入了 case reserve 口径消融的 6 个配对比较（`ablation_significance.csv`，三对 × 原版与 R8 版）和 `reports/paper_revision/revision_comparisons.csv` 的 24 行：其中 12 行公司聚类稳健 t 检验与 `cluster_bootstrap.csv` 是同一比较、CCL 全测试集一行与 A2 是同一比较，共 13 行重复；新的 11 个是 CCL 的 3 个收敛子集、去掉最极端三角形的 TabPFN、case reserve 三对平均差，以及 3 个 expected 口径模型各对 BF 和 DeepTriangle。已包含冷启动 k = 7、9 和 500 万的新运行，以及补充基准比较 A1–A3 的 26 个比较（`reports/paper_benchmarks/benchmarks_significance.csv`：A1 为 7 个校准后的基准 × 2 个模型，CRPS；A2 为 CCL × 2 个模型 × CRPS 与 RRE；A3 为 TabPFN 两种框架 × 2 个模型 × CRPS 与 RRE；与已有比较无重复）。CCL 的实现核对和诊断性重拟合（`reports/paper_benchmarks/ccl_check.md`）只是对 CCL 本身的描述性诊断，不是方法间比较，不计入。阈值 5.0 与不设上限两行结果相同，但定义不同，分别计数。第 5 版报告的 371 和 299 是加入复核复算表之前的数字，375 和 303 是加入 A1–A3 之前的数字，401 和 329 是加入论文修订的比较之前的数字。
  - `paid_only_comparison.csv` 是 `cluster_bootstrap.csv` 的子集，`coldstart_bootstrap_mc.csv` 只是重新估计已有区间的精度，都不增加比较。
  - 论文中明确写：这些比较不做全族校正，只报告未校正的 p 值和 95% 区间。例外有两处，都只在很小的检验族内做 Holm（第四轮按代码核实）：
    1. 冷启动：每个 k、每种损失（CRPS、RRE）、每个模型（原版、s = 1.21）内，对 2 个基准（BF、链梯法加同业尾部）做 Holm（`coldstart_significance.csv`、`coldstart_curve_significance.csv`）。
    2. 只用已付的 PFN（原版和 R8 版）对 5 个只用已付的基准（Mack、ODP bootstrap、BF、Bayes CSR、Bayes CSR 加 R4 处理）做 Holm；族按（子集：全测试集或单个数据期，损失，模型）划分，表中 DeepTriangle 那一行只作参考，不在族内（`paid_only_comparison.csv`，`scripts/run_phase4_cluster_bootstrap.py`）。
    - 其他 post hoc 比较（整群区间、消融、多次运行、容量、PIC、蒙特卡洛精度、复核复算、补充基准比较 A1–A3）都不做 Holm。结论以区间方向和多个口径是否一致为准，不以单个 p < 0.05 为准；区间端点离 0 不到蒙特卡洛误差的，写作边界性结果。

## 5. 论文中不出现的内容

- 审批与流程：APPROVE、HARD STOP、Phase 编号、“应审稿意见”、“负责人决定”、提交哈希、机器名（Mac Studio、笔记本）。
- 复核的性质：本项目各轮“审稿意见”来自 AI 辅助复核，不是期刊审稿，也不是独立的同行评审。论文（含致谢、投稿信、回复信和补充材料）中不得称为外部同行评审（external peer review），也不要写成“已经过独立审阅”。外部独立复现尚未完成，不能声称结果已被独立复现。
- 内部规则编号 R1–R9：正文改用描述（例如“预先登记的失败规则”），编号只在预登记附录中出现。
- 开发过程中的调试与勘误记录：只在补充材料的复现说明中概括为“所有表格可由公开脚本一键重算”。
- 图表标题已按此清理（`scripts/make_paper_outputs.py`）。

## 7. 补充基准比较 A1–A3（post hoc，2026-12-16 加入）

来源：登记 `docs/paper_benchmarks_plan.md`（测试集打开后、三项运行前提交），结果 `reports/paper_benchmarks/summary.md`，CCL 核对 `reports/paper_benchmarks/ccl_check.md`，表 `reports/paper_tables/table_benchmarks_{a1,new,tests}.tex`。三项都是测试集打开后补做的，共 26 个比较（§4），不做 Holm，报告未校正的 p 值（实际算出的正态近似）和公司整群区间（三角形等权与公司等权）。正文和表注都写 post hoc，不写成预先登记的分析。下面引号里的英文是论文用句，数字可按最终表格的舍入调整。

**A1：所有基准按同一程序做验证集校准**

- 结论不变：用 ReservingPFN 的程序（在 135 个验证三角形上拟合一个以中位数为中心的放宽系数，原样用于测试集）校准全部 7 个基准后，ReservingPFN（零样本版和校准版）的测试 CRPS 均值仍低于每个校准后的基准，28 个整群区间（7 个基准 × 2 个模型 × 2 种加权）都不含 0。用句："Applying the same validation-fold calibration to every benchmark leaves the conclusions unchanged; the closest calibrated benchmarks are BF (difference in mean CRPS −0.0095, 95% company-cluster interval [−0.0144, −0.0048]) and DeepTriangle (−0.0124 [−0.0179, −0.0067])."
- 必须写明 BF 和 DeepTriangle 的放宽系数是样本内拟合：二者在第一阶段用验证集公司的上三角拟合（BF 的先验 ELR 与进展模式、DeepTriangle 的网络），系数又在同一批公司上拟合，对它们有利。用句："For BF and DeepTriangle the factor is an in-sample calibration, because both models were fitted on the upper triangles of the validation companies." Mack、ODP、Bayes CSR、PIC 只用三角形本身。
- 可以写：ODP、BF、Bayes CSR 和 DeepTriangle 的 CRPS 最优系数小于 1，测试 95% 覆盖率随之下降，所以以中位数为中心的放宽不能让这些基准校准（位置误差不能靠放宽修复）。不要写“校准后的基准都已校准良好”。

**A2：Meyers (2015) 的相关链梯法（CCL）**

- 表中的 CCL 是带分层水平先验的版本，换先验是事先登记的规则触发的：验证集上专著先验（α_w ~ N(log P_w + logelr, √10)）在 6 个不规则三角形上给出超过 10 的预测均值 r_total（最大 145.7），按规则对全部三角形改用分层先验。用句："Following a rule fixed before the test run, Meyers' prior on the accident-year levels was replaced by a hierarchical prior, because on irregular validation triangles the monograph prior produced explosive predictive means. We report this version (CCL with a hierarchical level prior)."
- 实现验证放附录：用专著先验在 Meyers 的 200 个三角形（四条线各 50 个，1988–1997 年数据）上重拟合，复现了他公布的校准（合计 K-S D = 7.9，专著 7.4、第二版 10.8，临界值 9.6）和示例保险人 353 的结果（预测标准差 1,909，专著 1,901；结果值的百分位 73.6，专著 73.72）。这是对 CCL 本身的描述性诊断，不是方法间比较，不计入比较数。用句："With the monograph prior, our implementation reproduces Meyers' validation on his 200 triangles (K-S D = 7.9 against 7.4 reported) and his illustrative insurer (predictive standard deviation 1,909 against 1,901)."
- 必须写明表中 CCL 不代表专著先验下 CCL 的校准水平：在 Meyers 的口径上，分层先验版本偏窄（同一 200 个三角形上 D = 17.6，95% 区间覆盖 83.5%），中位数偏高约 0.7%。用句："On Meyers' own validation the hierarchical-prior version is too narrow (K-S D = 17.6 against a critical value of 9.6) and its median is about 0.7% higher, so the CCL results in our tables do not represent the calibration that CCL achieves with the monograph prior on regular triangles."
- 目标口径：CCL 预测第 10 年累计已报案赔款，本文目标是累计已付。主版本 (b) 按险种乘验证集上的已付/已报案比（只有工伤不等于 1），版本 (a) 是敏感性分析。第 10 年仍未决的个案准备金只占测试集平均高估（+0.12）的约 7%（0.009）；其余来自 CCL 对已报案赔款本身的高估，主要是预测分布的右尾（改用预测中位数作点估计时，这部分从 0.114 降到 0.060），集中在其他责任、产品责任和 15 个稀疏三角形。
- 收敛告警：884 个拟合中 468 个有告警（测试集 750 个中 400 个），几乎都是发散比例略超 1%（中位数 1.1%）；R-hat > 1.05 的有 26 个。告警只计数、不剔除；有告警的三角形测试 CRPS 反而更低。专著先验下重拟合的 200 个中只有 31 个告警，说明发散主要与分层先验有关。
- 结果：CCL 测试 CRPS 均值 0.0785，ReservingPFN 0.0348（差 −0.0437，三角形等权 [−0.0552, −0.0338]，公司等权 [−0.0785, −0.0444]）；RRE 0.1499 对 0.0463；95% 覆盖 79.3%。

**A3：通用 TabPFN（零样本）**

- 软件与署名：tabpfn 10.4.0（代码 Apache 2.0），TabPFN v2 回归权重（tabpfn-v2-regressor.ckpt，Prior Labs License 1.1）。按许可在论文中写 "Built with PriorLabs-TabPFN"，并注明 "tabpfn 10.4.0, TabPFN v2 regressor weights"，引用 Hollmann et al. (2025)。需要另行接受许可的更新权重（TabPFN 2.5 及以后）没有使用。
- F-A（单个三角形内，与 ReservingPFN 掌握的信息相同）：通用先验明显落后（CRPS 中位数 0.0352 对 0.0160，ReservingPFN 在 76% 的三角形上更好）。可以写 ReservingPFN 优于只看单个三角形的通用表格基础模型。
- F-B（跨三角形）用到了估值日还不存在的信息：上下文是 135 个验证三角形及其实现的准备金（同样的事故年和数据期），超参数也是用这些标签交叉验证选出的。论文只能写：ReservingPFN 不用任何真实标签，就达到了通用先验加 135 个带真实准备金的上下文的水平，平均 CRPS 未发现显著差异。用句："Without any real labels, ReservingPFN reaches the level of a generic tabular prior that is given 135 real triangles with their realised reserves as context; no significant difference in mean CRPS was found (difference −0.0020, triangle-weighted interval [−0.0068, 0.0027]; company-weighted +0.0002 [−0.0058, 0.0067])." 区间宽度要同时给出（§2）。
- 同时如实报告另外两点，不能只挑一面：ReservingPFN 在 61% 的三角形上 CRPS 更低（Wilcoxon p = 4.0 × 10⁻⁵，post hoc、未校正），中位数也更低（0.0160 对 0.0183）；F-B 在产品责任、工伤和 15 个稀疏三角形上平均 CRPS 更低。所以“未发现显著差异”只指平均 CRPS。
- 不能写 ReservingPFN 胜过（outperforms）通用表格基础模型，也不能写两者等价（equivalent）。零样本版完全不用真实标签；校准版只用了一个验证集拟合的系数 s = 1.43。

## 6. 文献（已核对卷期页码）

**概率准备金与经典方法**

- Mack, T. (1993). Distribution-free calculation of the standard error of chain ladder reserve estimates. *ASTIN Bulletin* 23(2), 213–225.
- England, P. D. and Verrall, R. J. (2002). Stochastic claims reserving in general insurance. *British Actuarial Journal* 8(3), 443–518.
- Wüthrich, M. V. and Merz, M. (2008). *Stochastic Claims Reserving Methods in Insurance*. Wiley.
- Merz, M. and Wüthrich, M. V. (2010). Paid–incurred chain claims reserving method. *Insurance: Mathematics and Economics* 46(3), 568–579. doi:10.1016/j.insmatheco.2010.02.004
- Meyers, G. (2015). *Stochastic Loss Reserving Using Bayesian MCMC Models*. CAS Monograph No. 1.
- Meyers, G. (2019). *Stochastic Loss Reserving Using Bayesian MCMC Models*, 2nd edition. CAS Monograph No. 8. ISBN 978-1-7370028-0-2.（附录中 CCL 实现验证引用它的 CAY 模型结果。）
- Zhang, Y., Dukic, V. and Guszcza, J. (2012). A Bayesian non-linear model for forecasting insurance loss payments. *Journal of the Royal Statistical Society A* 175(3), 637–656.

**机器学习准备金**

- Kuo, K. (2019). DeepTriangle: a deep learning approach to loss reserving. *Risks* 7(3), 97. doi:10.3390/risks7030097
- Gabrielli, A., Richman, R. and Wüthrich, M. V. (2020). Neural network embedding of the over-dispersed Poisson reserving model. *Scandinavian Actuarial Journal* 2020(1), 1–29. doi:10.1080/03461238.2019.1633394
- Al-Mudafer, M. T., Avanzi, B., Taylor, G. and Wong, B. (2022). Stochastic loss reserving with mixture density neural networks. *Insurance: Mathematics and Economics* 105, 144–174. doi:10.1016/j.insmatheco.2022.03.010

**合成数据与模拟器**

- Avanzi, B., Taylor, G., Wang, M. and Wong, B. (2021). SynthETIC: an individual insurance claim simulator with feature control. *Insurance: Mathematics and Economics* 100, 296–308. doi:10.1016/j.insmatheco.2021.06.004
- Gabrielli, A. and Wüthrich, M. V. (2018). An individual claims history simulation machine. *Risks* 6(2), 29.

**摊销贝叶斯推断与先验拟合网络**

- Müller, S., Hollmann, N., Pineda Arango, S., Grabocka, J. and Hutter, F. (2022). Transformers can do Bayesian inference. *ICLR 2022*.
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T. and Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637(8045), 319–326. doi:10.1038/s41586-024-08328-6（A3 的 TabPFN v2；软件署名见 §7）
- Radev, S. T., Mertens, U. K., Voss, A., Ardizzone, L. and Köthe, U. (2022). BayesFlow: learning complex stochastic models with invertible neural networks. *IEEE Transactions on Neural Networks and Learning Systems* 33(4), 1452–1466. doi:10.1109/TNNLS.2020.3042395
- Cranmer, K., Brehmer, J. and Louppe, G. (2020). The frontier of simulation-based inference. *PNAS* 117(48), 30055–30062.

**评估与检验**

- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association* 102(477), 359–378.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253–263.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
- Box, G. E. P. (1980). Sampling and Bayes' inference in scientific modelling and robustness. *Journal of the Royal Statistical Society A* 143(4), 383–430.
- Gabry, J., Simpson, D., Vehtari, A., Betancourt, M. and Gelman, A. (2019). Visualization in Bayesian workflow. *Journal of the Royal Statistical Society A* 182(2), 389–402.

核对来源（2026-12-16 检索）：SynthETIC、Al-Mudafer 等、Merz–Wüthrich 的卷期页码来自 EconPapers/RePEc；Hollmann 等来自 PubMed（PMID 39780007）；BayesFlow 来自海德堡大学图书馆记录；DeepTriangle 来自 MDPI；Gabrielli 等来自 IDEAS/RePEc。其余为本领域标准文献，投稿前用 Crossref 再统一核对一次 DOI。
