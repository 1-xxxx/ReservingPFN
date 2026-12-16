# 论文写作约定（第二轮审稿 P2，2026-12-16）

本文件记录写论文时必须遵守的口径与措辞，来源是第二轮审稿意见的 P2 部分。审计报告（`reports/phase4_audit_report.md`）是内部记录，可以出现审批与流程用语；论文正文、图表标题和补充材料不可以。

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
| Solvency II | 不声称满足 | Solvency II 是一年期 99.5% VaR；本文评估到最终赔付的分布。一年期 CDR 写入后续工作。 |

## 3. 因果表述：先验偏差只作假设

- 写法：“The under-coverage on real data is **consistent with** a gap between the synthetic prior and real triangles.” 不写 “is caused by” 或 “can only come from”。
- 支持这一假设的三条证据，逐条列出、各自注明局限：
  1. 解析后验检验中没有过度锐化（标准差反而平均高估 22.2%，99.5% 分位平均高 0.723 个后验标准差）；局限：共轭先验比冻结先验简单得多。
  2. 训练越充分，合成验证损失越低，真实数据上的覆盖率越低（各 3 个种子的 95% 覆盖：50 万 95.1%–96.4%，200 万 84.8%–86.3%，500 万 81.5%–83.1%）；局限：200 万到 500 万的降幅只有约 3 个百分点，覆盖率没有做配对检验，只是三个种子的范围不重叠。
  3. 一个验证集拟合的放宽系数就能恢复覆盖率；局限：这只说明偏差主要表现为区间宽度，不说明来源。
- 同样，缩放与容量对照只写“在当前先验下，增加训练量、模型大小或改变结构都没有改善真实数据上的 CRPS”，不写“瓶颈一定是先验”。训练量部分写“超过 50 万后不再改善”（三档各 3 个种子），不写“训练越多越差”：原版 CRPS 的种子平均略升（0.0332、0.0343、0.0352），但同种子配对没有一组在所有口径上一致显著。
- 主模型的稳健性：同配置另两个种子的测试集 CRPS 为 0.0345 和 0.0363（主模型 0.0348），可在正文或补充材料中说明主结果不依赖种子；主结果仍只报告预先选定的主模型。

## 4. 多重比较的范围

- **预先登记的确认性分析**：全测试集（750 个三角形）上 ReservingPFN（零样本）对 6 个基准比较（Mack、ODP bootstrap、BF、Bayes CSR、Bayes CSR 加 R4 处理、DeepTriangle）的 CRPS，主指标；Wilcoxon 与 DM 精确 p 值，Holm 在这 6 个比较内校正。
- **预先登记的次要分析**：RRE、校准版本、按数据期、险种和稀疏层的分组（`significance.csv`），Holm 只在同一模型、同一损失、同一分组的 6 个比较内校正，各分组之间不再校正。
- **测试集打开后增加的分析（post hoc，探索性）**：公司整群 bootstrap、只用已付对照、冷启动曲线与 BF 敏感性、消融与种子、PIC 及其阈值敏感性、尾部指标、一致性、解析后验检验。合计 392 个比较（`cluster_bootstrap.csv` 156、`coldstart_vs_bf.csv` 80、`coldstart_curve_significance.csv` 64、`ablation_significance.csv` 34、`pic_ok_significance.csv` 28、`coldstart_significance.csv` 16、`pic_significance.csv` 8、`pic_threshold_sensitivity.csv` 6），已包含冷启动 k = 7、9 和 500 万的种子复核；`paid_only_comparison.csv` 是 `cluster_bootstrap.csv` 的子集，不重复计数。
  - 论文中明确写：这些比较不做全族校正，只报告未校正的 p 值和 95% 区间，唯一的例外是冷启动每个 k 内对 2 个基准的 Holm；结论以区间方向和多个口径是否一致为准，不以单个 p < 0.05 为准。

## 5. 论文中不出现的内容

- 审批与流程：APPROVE、HARD STOP、Phase 编号、“应审稿意见”、“负责人决定”、提交哈希、机器名（Mac Studio、笔记本）。
- 内部规则编号 R1–R9：正文改用描述（例如“预先登记的失败规则”），编号只在预登记附录中出现。
- 开发过程中的调试与勘误记录：只在补充材料的复现说明中概括为“所有表格可由公开脚本一键重算”。
- 图表标题已按此清理（`scripts/make_paper_outputs.py`）。

## 6. 文献（已核对卷期页码）

**概率准备金与经典方法**

- Mack, T. (1993). Distribution-free calculation of the standard error of chain ladder reserve estimates. *ASTIN Bulletin* 23(2), 213–225.
- England, P. D. and Verrall, R. J. (2002). Stochastic claims reserving in general insurance. *British Actuarial Journal* 8(3), 443–518.
- Wüthrich, M. V. and Merz, M. (2008). *Stochastic Claims Reserving Methods in Insurance*. Wiley.
- Merz, M. and Wüthrich, M. V. (2010). Paid–incurred chain claims reserving method. *Insurance: Mathematics and Economics* 46(3), 568–579. doi:10.1016/j.insmatheco.2010.02.004
- Meyers, G. (2015). *Stochastic Loss Reserving Using Bayesian MCMC Models*. CAS Monograph No. 1.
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
- Hollmann, N., Müller, S., Purucker, L., Krishnakumar, A., Körfer, M., Hoo, S. B., Schirrmeister, R. T. and Hutter, F. (2025). Accurate predictions on small data with a tabular foundation model. *Nature* 637(8045), 319–326. doi:10.1038/s41586-024-08328-6
- Radev, S. T., Mertens, U. K., Voss, A., Ardizzone, L. and Köthe, U. (2022). BayesFlow: learning complex stochastic models with invertible neural networks. *IEEE Transactions on Neural Networks and Learning Systems* 33(4), 1452–1466. doi:10.1109/TNNLS.2020.3042395
- Cranmer, K., Brehmer, J. and Louppe, G. (2020). The frontier of simulation-based inference. *PNAS* 117(48), 30055–30062.

**评估与检验**

- Gneiting, T. and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association* 102(477), 359–378.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business & Economic Statistics* 13(3), 253–263.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics* 6(2), 65–70.
- Box, G. E. P. (1980). Sampling and Bayes' inference in scientific modelling and robustness. *Journal of the Royal Statistical Society A* 143(4), 383–430.
- Gabry, J., Simpson, D., Vehtari, A., Betancourt, M. and Gelman, A. (2019). Visualization in Bayesian workflow. *Journal of the Royal Statistical Society A* 182(2), 389–402.

核对来源（2026-12-16 检索）：SynthETIC、Al-Mudafer 等、Merz–Wüthrich 的卷期页码来自 EconPapers/RePEc；Hollmann 等来自 PubMed（PMID 39780007）；BayesFlow 来自海德堡大学图书馆记录；DeepTriangle 来自 MDPI；Gabrielli 等来自 IDEAS/RePEc。其余为本领域标准文献，投稿前用 Crossref 再统一核对一次 DOI。
