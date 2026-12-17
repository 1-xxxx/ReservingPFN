# 论文修订：case reserve 生成口径消融（训练前登记）

- 登记日期：2026-12-17。批准：Jingxi（在论文大修审稿意见后选择“只做 case reserve 消融”）。
- 性质：事后、探索性。测试集已在 Phase 4（提交 `55e1311`）打开；本实验不用于任何模型选择，不替换主模型、R8 系数或任何主分析结果。
- 本文件在任何训练开始之前提交；训练、评测与配对检验的提交号在结果出来后追加在文末，旧内容不改。

## 1. 动机（审稿意见 Major 2）

冻结的 Phase 2 先验中，普通赔案的 case reserve 为

    C_ij = A_ij · w_ij · (P^att_{i,10} − P^att_{ij} + T_i)_+ ,   w_ij = (H_i(j) − G_i(j)) / (1 − G_i(j))

其中 `P^att_{i,10} − P^att_{ij}` 是**已实现的**未来 attritional 已付赔款（`src/prior_engine/generator.py`，case reserve 段），A_ij 是对数正态的充足度因子。已实现的未来已付包含未来的过程噪声、未来的日历年通胀和日历年冲击。联合模拟本身在概率上没有问题，也不涉及真实测试数据，但合成数据里的 case reserve 可能比真实的 case reserve 携带更多关于未来随机冲击的信息。网络可能因此过度依赖 case-incurred 信息，这会影响对主结果来源和区间偏窄的解释。

## 2. 变体定义（`case_basis: expected`）

把已实现的未来已付换成给定事故年参数、按该单元格所在日历年成本水平计算的期望：

    C_ij = A_ij · ELR_i · (H_i(j) − G_i(j)) · I_ij

I_ij 是从事故年到该单元格日历年的累计通胀（在该单元格的日期已知）。这个口径不含未来的过程噪声、未来通胀和日历年冲击。其余一切不变：充足度因子 A_ij 的全部成分、开放赔案为零时 case reserve 为零的规则、大额赔案的 case reserve、no-case 概率、数据伪影。该分支不消耗随机数，所以在同一种子下，除 case reserve（以及由它算出的 incurred 特征）外，合成三角形逐位相同；见 `tests/test_prior_case_basis.py`。冻结先验的默认值仍是 `realized`，所有已有结果不受影响。

## 3. 训练

| 运行 | init_seed | data_seed | 配对对象 |
| --- | --- | --- | --- |
| `case_exp_5m` | 20261222 | 20261223 | `full_5m_main`（主模型） |
| `case_exp_5m_s2` | 20261277 | 20261287 | `full_5m_s2` |
| `case_exp_5m_s3` | 20261278 | 20261288 | `full_5m_s3` |

网络结构、500 万个三角形、批大小、学习率、权重衰减、分箱边界（`configs/phase3_borders.npz`，不重建，因为已付和目标的分布不变）、检查点选择规则（该先验下固定的合成验证集）都与主模型相同。Mac Studio MPS，每次约 47 分钟，三次顺序运行。命令：

    uv run python scripts/train_pfn.py --ablation case_exp_5m
    uv run python scripts/train_pfn.py --ablation case_exp_5m_s2
    uv run python scripts/train_pfn.py --ablation case_exp_5m_s3

## 4. 评测与检验（沿用已有消融的脚本，不新增口径）

1. `scripts/run_phase4_ablations_eval.py --append --runs <三个运行目录>`：135 个验证三角形和 750 个测试三角形；原版（raw）和各自按 R8 程序在验证集上拟合放宽系数的版本（r8_own）；r_total 的 CRPS 均值与中位数、90% 和 95% 覆盖率、95% 区间宽度。
2. `scripts/run_phase4_ablation_tests.py`：三对配对比较（expected 减 realized），DM 检验、Wilcoxon 检验、公司聚类 bootstrap 区间（三角形等权与公司等权，10,000 次重抽样）。

## 5. 预先写下的解读规则

1. 主要量：三对的 raw CRPS 均值差（expected − realized）及其平均；raw 95% 覆盖率之差。
2. 如果 expected 版本不比 realized 差（三对平均差 ≤ 0，或三对中至少两对的三角形等权聚类区间包含 0），论文写：主结果不依赖合成 case reserve 中的未来已实现赔款信息。
3. 如果 expected 版本明显更差（三对平均差 > 0，且至少两对的三角形等权聚类区间不含 0），论文写：一部分优势依赖合成 case reserve 携带的未来信息，并把它列为主要局限。主模型与主结果不替换。
4. 覆盖率只作描述：如果 expected 版本的 raw 95% 覆盖率更接近 95%，报告为“区间偏窄部分来自 case reserve 信息”的证据，但不据此下因果结论。
5. 结果无论好坏都写进论文；不会根据结果修改变体、追加训练或换种子。

## 6. 合成数据诊断（不训练）

在 2 万个合成三角形上，比较两种口径下最新对角线 case reserve 与真实未来已付的秩相关（排除大额赔案、无 case reserve 和伪影三角形）。只作描述，用来说明两种口径的信息差异有多大。

## 7. 防泄露

训练只读合成数据（R1、R2）。检查点只按合成验证集选择。评测用与其他消融相同的脚本，对冻结的检查点推理一次并评分，不做任何选择或调整。

## 8. 运行记录（训练完成后追加）

| 运行 | 运行目录 | 训练所用提交 | 开始（UTC） | 结束（UTC） |
| --- | --- | --- | --- | --- |
| `case_exp_5m` | `runs/phase4_ablation_case_exp_5m_20261217T033302Z` | `1c30826d6d0179e8ff6d02a16826eb2c8fedb153`（dirty: false） | 2026-12-17T03:33:01Z | 2026-12-17T04:20:50Z |
| `case_exp_5m_s2` | `runs/phase4_ablation_case_exp_5m_s2_20261217T042051Z` | `1c30826d6d0179e8ff6d02a16826eb2c8fedb153`（dirty: false） | 2026-12-17T04:20:50Z | 2026-12-17T05:08:34Z |
| `case_exp_5m_s3` | `runs/phase4_ablation_case_exp_5m_s3_20261217T050835Z` | `1c30826d6d0179e8ff6d02a16826eb2c8fedb153`（dirty: false） | 2026-12-17T05:08:34Z | 2026-12-17T05:56:20Z |

开始与结束时间取自驱动日志 `runs/case_exp_driver.log` 的 START/DONE 行；提交与 dirty 标记取自各运行目录的 `run_meta.json`。

评测与配对检验由 `scripts/run_phase4_ablations_eval.py --append --runs <上述三个运行目录>` 和 `scripts/run_phase4_ablation_tests.py` 产生（2026-12-17T05:56:20Z 至 05:56:29Z），未改动第 2–5 节登记的变体、种子或解读规则。

## 9. 结果出来之后补充的分析（post hoc，不训练）

以下分析都在看到第 8 节的结果之后加入，属于探索性分析，不改变第 5 节的判定。它们只用已提交的逐三角形指标和预测文件，由 `scripts/run_paper_revision_analyses.py` 计算（已纳入 `scripts/reproduce_paper.py`），输出到 `reports/paper_revision/`：

1. 公司聚类稳健 t 检验（CR1，自由度 G − 1 = 240）：ReservingPFN（零样本和 R8）对 6 个预登记基准的 CRPS，三角形加权和公司加权，各自在 6 个基准内做 Holm。与 `cluster_bootstrap.csv` 是同一组比较，只是另一种推断。
2. CCL 收敛子集：全部测试三角形、R̂ ≤ 1.05、发散比例 ≤ 5%、无任何警告。
3. TabPFN（单三角形框架）去掉 CRPS 最极端的一个测试三角形。
4. case reserve 口径消融的两个汇总：三对差的平均值（公司聚类 bootstrap 区间，10,000 次），用来界定可能的最大性能损失；三个 expected 口径模型各自对 BF 和 DeepTriangle 的比较，用来检查主要结论是否保留。
5. 描述性数字（`revision_descriptive.csv`，不是比较）：命题 3 的分箱内误差界在测试预测上的分布、没有收敛诊断的 CCL 拟合、六个 500 万模型的原始覆盖率与区间宽度。

新增的 11 个比较已计入 `reports/phase4/posthoc_comparison_count.csv`（去重后共 418 个，其中新的 post hoc 比较 346 个）。

