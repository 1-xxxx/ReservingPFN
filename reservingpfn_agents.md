# ReservingPFN 项目执行与审计规格书（AGENTS.md）

本项目旨在从零构建 **ReservingPFN（Prior-Data Fitted Network for Non-Life Loss Reserving）**——一种面向非寿险 IBNR 准备金评估的先验拟合基础模型，利用大规模精算结构先验合成数据进行摊销贝叶斯预训练，在真实 **CAS / NAIC Schedule P** 数据集上实现零样本（Zero-shot）后验准备金分布推理，并达到可向 *ASTIN Bulletin*、*Insurance: Mathematics and Economics (IME)*、*North American Actuarial Journal (NAAJ)* 或 *CAS Variance* 投稿的实证与方法论水准。

## 0. 最高协作铁律：阶段门禁与人类主导权（MANDATORY）

1. **严禁擅自跨阶段推进**：本项目严格划分为 **Phase 0 → Phase 4** 五个阶段。AI Agent 在完成当前阶段的所有开发与自动化测试后，必须**立即硬性停止（HARD STOP）**，严禁提前编写或修改下一阶段的代码。
2. **强制触发“架构师 + 审计员”人工审核**：每次 HARD STOP 时，Agent 必须向人类项目负责人提交一份结构化的《阶段交付与审计报告》，并**逐条列出当前阶段必须由人类亲自复核的审计项**。
3. **唯一放行机制**：只有当人类负责人明确回复放行口令（例如 `APPROVE PHASE 0 -> START PHASE 1`）后，Agent 才被允许进入下一阶段。若人类指出问题或要求返工，必须在当前阶段闭环修复并重新触发审核。
4. **严禁篡改评测标准与隐藏异常**：当模型表现不达预期时，严禁通过放宽过滤条件、剔除难样本、修改真实测试集或调整评估口径来“美化数字”。所有失败或退化结果必须如实记录并汇报。

## 1. 结果界限与实验完整性宪章（Result Boundaries & Integrity）

### 1.1 科学声明边界（明确“什么算成功”与“绝不夸大什么”）

| 维度 | 合理且可发表的目标界限（Target Claim） | 严禁出现的过度宣称（Red Flags） |
| :--- | :--- | :--- |
| **点估计精度** | 在全量 6 险种真实数据上，保费归一化准备金误差不劣于（持平或优于）Mack / ODP / BF，且在小样本与通胀突变子集上显著胜出。 | 宣称“在每一个公司、每一个险种上都全面碾压所有传统模型”。 |
| **分布与尾部校准** | 在 **CRPS**、分位数 **Pinball Loss** 以及 **90% / 95% / 99.5% 经验覆盖率**上，显著优于静态 Mack / ODP Bootstrap，且区间宽度（Sharpness）合理，并通过 Wilcoxon / Diebold-Mariano 显著性检验（$p < 0.05$）。 | 只汇报 RMSE/MAPE 而不汇报分布校准与区间宽度；或靠无脑拉宽区间换取高覆盖率。 |
| **计算效率** | 单三角形零样本后验推理在普通 CPU 上耗时 `< 50 ms`（相比 MCMC / 1000次 ODP Bootstrap 实现数量级加速），且导出的 ONNX 模型体积 `< 60 MB`。 | 在未统计数据生成时间的情况下夸大训练速度。 |
| **失败止损界限** | 若 Phase 3 在单险种真实测试集上的 CRPS 持续劣于 ODP Bootstrap 超过 5%，必须停止调参，回退至 Phase 2 重新诊断先验支撑集（Prior Predictive Check）。 | 在真实测试集上反复调模型超参或网络层数直到刷出高分（等价于测试集过拟合）。 |

### 1.2 实验完整性五条不可违背红线

1. **上下三角绝对物理隔离（防数据泄露）**：对任意 10×10 流量三角形（事故年 $i \in \{1,\dots,10\}$，进展期 $j \in \{1,\dots,10\}$），上三角观测区严格定义为 $i + j \le 11$，下三角真值区定义为 $i + j > 11$。任何归一化统计量、缺失值填充、特征工程和模型推理，**绝对禁止接触任何 $i + j > 11$ 的格点**。
2. **禁止真实测试集参与超参调优**：ReservingPFN 的架构超参、学习率、分箱数和早停策略，只能基于**合成验证集**或**严格留出的独立真实公司验证折（Company-level Holdout Validation）**决定；最终报告的 6 险种全量指标必须是**零样本、一次性冻结推理结果**。
3. **全量数据与透明过滤（防 Cherry-picking）**：必须纳入 NAIC Schedule P 全部 6 个险种（Private Passenger Auto, Commercial Auto, Workers' Compensation, Medical Malpractice, Other Liability, Product Liability）。数据清洗规则（如剔除已赚保费 $\text{EP}_i \le 0$ 或上三角缺失率超过阈值的异常壳公司）必须在 Phase 0 写死并公开剔除清单，后续阶段不得更改。
4. **统一硬件与数值精度纪律（Mac Studio MPS 适配）**：开发训练环境为 Apple Silicon Mac Studio（PyTorch `mps` + 多核 CPU），全链路张量严格使用 **`float32`**（禁止在 MPS 张量上使用 `float64`）；先验生成器必须批量向量化，禁止 Python 嵌套 `for` 循环拖慢 GPU；最终推理导出纯 CPU / ONNX 格式以保证低门槛复现。
5. **全流程可复现性**：所有实验由 `configs/*.yaml` 驱动，全局固定随机种子（Python / NumPy / PyTorch），每次运行自动落盘配置文件、Git commit hash、运行日志与原始预测数组（`.parquet` / `.npz`）。

## 2. 推荐项目目录结构与数据契约

```text
reserving-pfn/
├── AGENTS.md                  # 本规格书（Agent 行为约束）
├── configs/                   # 各阶段 YAML 配置文件（固定随机种子与超参）
├── data/
│   ├── raw/                   # 原始 CAS NAIC Schedule P 6 个险种 CSV（只读）
│   └── processed/             # Phase 0 生成的标准隔离数据集与公司元信息
├── src/
│   ├── data/                  # 数据加载、严格上下三角切分、保费无量纲归一化
│   ├── baselines/             # Chain Ladder/Mack, ODP Bootstrap, BF, Bayesian, DeepTriangle
│   ├── prior_engine/          # 混合精算结构先验生成器（向量化）与先验预测检验
│   ├── model/                 # ReservingPFN Transformer + Riemann 分布头 + 训练/ONNX导出
│   └── eval/                  # 指标计算、5 大边界条件分组评测、显著性检验与画图
├── tests/                     # pytest 单元测试（含强制防泄露断言与数值稳定性测试）
└── reports/                   # 自动生成的图表、审计报告与 LaTeX 汇总表
```

### 核心数据张量契约（Phase 0 起全项目锁死）
* **无量纲赔付率口径**：对每家公司的第 $i$ 个事故年，所有已付增量/累计赔付和已发生增量/累计赔付均严格除以该事故年的已赚保费 $\text{EP}_i$（单位化为无量纲 Loss Ratio），评估最终准备金误差时按统一口径还原或保持 $|\hat{R} - R| / \sum \text{EP}_i$。
* **输入观测集合**：每个上三角格点 $(i, j)$（满足 $i + j \le 11$）构成 1 个观测 token，共 55 个观测 tokens，特征维度为 8：`[i/10, j/10, (i+j)/20, paid_inc_lr, paid_cum_lr, incurred_inc_lr, incurred_cum_lr, case_reserve_lr]`（其中 `case_reserve_lr = incurred_cum_lr - paid_cum_lr`）。
* **预测目标**：10 个事故年各自对应的未来未决已付赔付率 $r_i = R_i / \text{EP}_i$（$i=2,\dots,10$，以及全事故年汇总总准备金率 $r_{\text{total}} = \sum_i R_i / \sum_i \text{EP}_i$），模型输出完整的概率密度分布而非仅输出点估计。

## 3. 分阶段开发、验收门禁与人工审计流程

### Phase 0：数据契约、清洗与防泄露管线

**Agent 执行任务**
1. 搭建项目脚手架与依赖环境（PyTorch MPS、NumPy、Pandas、SciPy、Chainladder/Statsmodels、Pytest、PyYAML）。
2. 编写 `src/data/schedule_p.py`，下载/读取 CAS NAIC Schedule P 全部 6 个险种 CSV，提取 Part 1（Earned Premium）、Part 2（Incurred Net Loss）与 Part 3（Paid Net Loss），构建标准 10×10 矩阵。
3. 实施透明过滤规则（记录原始公司数、每条过滤规则剔除的公司数及最终保留公司数），按 `company_id` 划分独立的验证折（例如 15% 公司仅用于必要校准与诊断）和全量零样本测试集（85% 公司，或按公司做 5 折交叉验证以覆盖全量公司）。
4. 编写 `tests/test_no_leakage.py`：构造“金丝雀测试（Canary Test）”——把下三角所有数值替换为 `1e9` 或 `NaN`，断言所有特征提取与归一化函数的输出完全不变。

**自动化验收门禁**
* `pytest tests/test_no_leakage.py` 100% 通过。
* 输出 `reports/phase0_data_summary.md`，列出 6 个险种的有效公司数、保费分位数、负增量公司占比、以及上/下三角缺失统计。

**HARD STOP — 必须提醒人类完成的“架构师 + 审计员”核查**
* [ ] **审计数据泄露**：亲自打开 `src/data/schedule_p.py` 和 `tests/test_no_leakage.py`，确认没有任何代码用全矩阵均值/标准差做缩放，且金丝雀测试真实有效。
* [ ] **审计精算口径**：抽查 3 家真实公司的原始 CSV 与处理后张量，手动核对 `paid_cum_lr`、`incurred_cum_lr`、`case_reserve_lr` 以及下三角真实准备金 $R_i = \text{Paid}_{i,10} - \text{Paid}_{i, 11-i}$ 的计算公式完全无误。
* [ ] **审计过滤透明度**：确认剔除比例合理，没有把长尾或含负增量的正常公司误杀。
* **放行指令**：审核通过后，向 Agent 回复 `APPROVE PHASE 0 -> START PHASE 1`。

### Phase 1：硬核精算基准套件（Baselines）

**Agent 执行任务**
1. 在 `src/baselines/` 中实现统一接口的 5 个精算基准模型（统一输出：点预测均值 + 分位数/采样分布，以便计算 CRPS 和覆盖率）：
   * `mack_cl.py`：Volume-weighted Chain Ladder + Mack 解析方差（输出对数正态/正态近似分布）。
   * `odp_bootstrap.py`：Over-Dispersed Poisson Bootstrap（1000 次重采样，支持多进程加速，并明确记录无法收敛或因负增量报错的样本数及回退策略）。
   * `bf.py`：Bornhuetter-Ferguson（使用同险种留出训练集的中位先验赔付率，严禁使用测试公司自身未来数据）。
   * `bayesian_reserving.py`：经典分层/Log-Normal 贝叶斯准备金基线（可用快速变分推理或轻量 MCMC 实现，作为贝叶斯速度与精度参照）。
   * `deep_triangle.py`：DeepTriangle 风格的经典神经网络准备金基线（在同险种真实训练集上监督训练，用于对比“传统深度学习 vs. PFN 零样本范式”）。
2. 在 Phase 0 锁定的全量 6 险种数据上跑完所有基准，记录单三角形平均推理耗时，生成 `reports/phase1_baselines_summary.csv` 与 `reports/phase1_baselines_report.md`。

**自动化验收门禁**
* 5 个基准在统一评测脚本下全部跑通，零未捕获异常。
* 对每个险种输出 Relative Reserve Error、MdAPE、CRPS、75%/90%/95%/99.5% 经验覆盖率、平均区间宽度和单三角形耗时。

**HARD STOP — 必须提醒人类完成的“架构师 + 审计员”核查**
* [ ] **审计“草人基准”风险**：核对 Mack 与 ODP Bootstrap 的误差和覆盖率是否在精算文献合理区间内（例如车险 Relative Error 远低于医疗责任；95% 区间在真实数据上往往出现一定程度的欠覆盖）。若传统基准表现异常离谱，说明实现有 bug，必须立刻打回修复。
* [ ] **审计 DeepTriangle 防泄露**：确认监督学习基线绝对没有在测试公司上训练或偷看下三角。
* [ ] **审计负增量处理**：确认报告中如实记录了 ODP Bootstrap 在含负增量公司上的失败率/截断处理方式。
* **放行指令**：审核通过后，向 Agent 回复 `APPROVE PHASE 1 -> START PHASE 2`。

### Phase 2：精算结构先验生成器（Prior Engine — 核心创新）

**Agent 执行任务**
1. 在 `src/prior_engine/` 中构建全向量化的混合精算数据生成过程（Mixture of Actuarial Priors），单次调用可批量生成 `B=256~1024` 个合成 10×10 双通道（Paid + Incurred）三角形，严格使用 `float32`。
2. 每次采样随机抽取并组合以下四类结构机制（确保参数分布宽广且物理自洽）：
   * **机制 A（基础发展形态）**：随机采样发展曲线族（短尾指数衰减、长尾幂律衰减、S 型延迟赔付）与随机方差结构（ODP / 复合泊松-伽马 / Log-Normal）。
   * **机制 B（日历年通胀与结构突变）**：在日历年 $c = i + j$ 维度叠加 AR(1) 通胀漂移或马尔可夫区制切换（含突发 +5% 至 +15% 社会通胀冲击）。
   * **机制 C（Paid-Incurred 联动与负增量）**：显式生成案均估损偏差（Case Reserve Over/Under-estimation）与后续结案释放过程，自然生成合理比例的负增量与非单调发展路径。
   * **机制 D（重尾大案与巨灾休克）**：按随机概率在特定事故年或日历年注入广义帕累托（GPD）/重尾对数正态跳跃项。
3. 编写 `src/prior_engine/ppc.py` 执行**先验预测检验（Prior Predictive Check, PPC）**：抽取 10,000 个合成三角形，与真实 NAIC Schedule P 上三角（严禁使用下三角！）进行分布对比，生成对比图表（各进展期进展因子分位数、累计赔付率分布、负增量比例、偏度与峰度）。
4. 编写吞吐量基准脚本，测试在 Mac Studio 上每秒可生成的合成三角形数量（目标 `>= 2,000 triangles/sec`，确保不拖慢 GPU 训练）。

**自动化验收门禁**
* `pytest tests/test_prior_engine.py` 通过（无 `NaN`/`Inf`、张量维度符合契约、吞吐量达标）。
* 输出 `reports/phase2_ppc_plots/` 对比图与统计摘要表。

**HARD STOP — 必须提醒人类完成的“架构师 + 审计员”核查**
* [ ] **审计先验支撑集（最关键一步）**：亲自查看 `reports/phase2_ppc_plots/` 里的所有分布对比图，确认真实 Schedule P 6 大险种的上三角统计特征**完全落在合成先验分布的覆盖范围内**（既不能太窄漏掉真实长尾/负增量，也不能太宽导致 90% 合成样本都是毫无精算意义的极端噪音）。
* [ ] **审计物理一致性**：随机抽查 5 个合成三角形的数值矩阵，凭精算直觉判断它“像不像一家真实保险公司的流量三角形”。
* [ ] **审计零下三角泄露**：确认 PPC 脚本只读取了真实数据的上三角，绝未偷看下三角来拟合先验参数。
* **放行指令**：审核通过后，向 Agent 回复 `APPROVE PHASE 2 -> START PHASE 3`。

### Phase 3：ReservingPFN 架构设计、预训练与 MVP 验证

**Agent 执行任务**
1. 在 `src/model/reserving_pfn.py` 中实现 ReservingPFN：
   * **Token 嵌入与二维结构编码**：对 55 个上三角观测 tokens 和 10–11 个待预测查询 tokens（各事故年未决率 + 总准备金率）进行线性投影与位置编码（显式编码事故年 $i$、进展期 $j$ 和日历年 $c=i+j$）。
   * **Transformer 主干**：6–8 层双向 Transformer Encoder（`d_model=256`，`n_heads=8`，Pre-LN，GELU，总参数量控制在 5M–15M），全面适配 Mac Studio PyTorch `mps` 后端（`float32`）。
   * **黎曼分布输出头（Riemann / Bar Distribution）**：基于合成先验的目标准备金率分位数划分 $K=100\text{–}200$ 个自适应区间，两端配置半无限重尾密度（Half-Normal 或 Pareto 尾），使用精确的负对数似然损失训练；提供解析计算均值、CRPS、Pinball Loss 和任意分位数（75%/90%/95%/99.5%）的接口。
   * **可选扩展开关**：支持传入同险种历史成熟三角形摘要作为额外上下文 tokens（用于消融实验检验跨公司 In-Context Learning 增益）。
2. **两步走训练策略**：
   * **Step 3A（最小闭环 MVP）**：流式在线生成 100,000–200,000 个合成三角形训练轻量版模型，在 1 个代表性险种（如 Commercial Auto）的真实数据验证折上快速验证收敛性与 CRPS 表现。
   * **Step 3B（全量主模型预训练）**：MVP 通过后，流式在线训练 2,000,000–5,000,000 个合成三角形（每个 batch 实时生成，零样本重复），保存冻结权重。
3. **ONNX 导出与纯 CPU 推理基准**：将冻结模型导出为 ONNX，测试纯 CPU 推理精度一致性（最大数值偏差 `< 1e-4`）与单三角形耗时。

**自动化验收门禁**
* `pytest tests/test_model_and_loss.py` 通过（Riemann 分布积分恒等于 1、梯度无 NaN、ONNX 导出误差达标）。
* 输出训练损失曲线、合成验证集校准图，以及 Step 3A MVP 在真实数据验证折上与 Phase 1 基准的初步对比表。

**HARD STOP — 必须提醒人类完成的“架构师 + 审计员”核查**
* [ ] **审计 Step 3A 止损界限**：查看 MVP 在真实数据上的 CRPS 与覆盖率。若明显劣于 ODP Bootstrap，**严禁继续放大算力硬训**，必须暂停并联合诊断是先验问题还是分箱边界截断问题。
* [ ] **审计精算直觉（Sanity Check）**：对同一家真实公司手动调高最新日历年对角线上的一个大案赔付，检查 ReservingPFN 输出的后验均值和 95% VaR 是否平滑、单调上升。
* [ ] **审计无测试集污染**：确认整个训练与早停过程从未读取过真实测试集标签。
* **放行指令**：Step 3A 确认通过后回复 `APPROVE PHASE 3A -> RUN FULL PRETRAINING`；全量模型冻结且 ONNX 验毕后回复 `APPROVE PHASE 3 -> START PHASE 4`。

### Phase 4：全量评测、边界条件压力测试与消融实验

**Agent 执行任务**
1. **全量 6 险种冻结评测**：用 Phase 3 冻结的 ReservingPFN 对 NAIC Schedule P 全部 6 大险种执行零样本推理，汇总对比全部 5 个 Phase 1 基准（含 Relative Reserve Error、MdAPE、CRPS、Pinball Loss、75%/90%/95%/99.5% 经验覆盖率与区间宽度，以及 Wilcoxon / Diebold-Mariano 检验 $p$ 值）。
2. **五大边界条件专项评测**：自动按以下 5 组切片输出分组对比表与可视化图表：
   * **边界 1（冷启动小样本）**：截断上三角至前 4–5 年观测；
   * **边界 2（日历年通胀突变）**：真实高趋势变化公司子集 + 半合成注入 +5%/+10% 日历年通胀阶跃压力测试；
   * **边界 3（长尾重尾险种）**：Medical Malpractice 与 Workers' Comp 专项拆解；
   * **边界 4（负增量与非单调发展）**：含负增量公司专项对比（重点对比 ODP Bootstrap 失效场景）；
   * **边界 5（公司体量分层）**：按已赚保费三分位（小、中、大公司）分层表现。
3. **三组必做消融实验（Ablation Studies）**：
   * 消融 1（先验结构）：纯 ODP 先验 vs. 加入通胀先验 vs. 完整 4 机制混合先验；
   * 消融 2（信息通道）：仅 Paid 单通道 vs. Paid + Incurred 双通道；
   * 消融 3（缩放律 Scaling Law）：10 万 vs. 50 万 vs. 200 万+ 合成样本的真实数据 CRPS 演进曲线（可选附加：有无保形校准后处理对比）。
4. **发表级交付输出**：生成所有高清矢量图（PIT 校准直方图、覆盖率-宽度帕累托前沿图、Scaling Law 曲线、边界条件雷达/柱状图）与可直接粘贴进论文的 LaTeX 表格（`reports/paper_tables/`）。

**自动化验收门禁**
* 全量评测脚本一键端到端复现，所有表格数值与原始 `.npz`/`.parquet` 预测文件完全一致。
* 所有显著性检验标注精确 $p$ 值与样本量 $N$。

**HARD STOP — 最终“架构师 + 审计员”发表级总审**
* [ ] **审计统计诚实性**：逐表检查是否存在未解释的异常值、遗漏险种或样本量对不上的情况；诚实总结 ReservingPFN 表现不及传统模型的子场景并分析机理（精算顶刊极看重对局限性的坦诚讨论）。
* [ ] **审计跨模型交叉复核**：使用与主力开发模型**不同的独立大模型**对 `src/data/`、`src/eval/` 和核心统计检验脚本做一次对抗式代码审计，确认零数据泄露、零公式错误。
* [ ] **审计复现闭环**：在干净的虚拟环境中从头运行一次推理脚本，确认外部评审人或精算师在普通笔记本纯 CPU 上可直接复现论文主表。

## 4. 推荐多模型协同分工策略（供开发参考）

* **主力开发 Agent（架构落地 + 代码编写）**：优先使用 **Claude Fable 5.2**（复杂数据工程、多文件架构与数学实现稳健）或 **Claude Opus 5.5**（长会话代码质量高、性价比均衡）。
* **独立对抗审计员（每个 Phase 结束时的 Code Review）**：使用 **Gemini 4 Carbon**（长程上下文与深层漏洞/逻辑缺陷排查极强）或 **GPT-6.3 Astra**，专门审查主力模型写的数据切分、防泄露测试与数学公式实现，避免同一模型“自己审自己”产生盲区。
* **本地辅助模型（Mac Studio 离线免费跑）**：用 **Qwen3.5-122B-A10B**（MoE 架构仅激活 10B 参数，在 Mac Studio 统一内存上速度较快）处理文档整理、常规画图脚本、LaTeX 表格排版和简单单元测试补全，把云端旗舰额度集中在 Phase 2 先验设计和 Phase 3 核心模型调试上。
