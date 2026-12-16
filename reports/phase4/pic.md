# Merz–Wüthrich 已付–已报案链梯法（PIC）基准（测试集打开后应审稿意见增加，事后分析）

- 实现：`src/baselines/pic.py`（对数正态贝叶斯 PIC，方差参数用插入估计，弱先验）。点估计为预测均值，分布为 4000 次抽样。
- 失败（按 R4 方式退回链梯法点质量）：56 个三角形。

## 汇总

| split | method | n | rre_mean | rre_median | crps_mean | crps_median | cover_90 | cover_95 | width_95 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | pfn | 750 | 0.0463 | 0.0226 | 0.0348 | 0.0160 | 0.7387 | 0.8307 | 0.1782 |
| validation | pfn | 135 | 0.0408 | 0.0242 | 0.0306 | 0.0158 | 0.7407 | 0.8148 | 0.1607 |
| test | pfn_r8 | 750 | 0.0463 | 0.0226 | 0.0337 | 0.0163 | 0.8840 | 0.9400 | 0.2548 |
| validation | pfn_r8 | 135 | 0.0408 | 0.0242 | 0.0299 | 0.0174 | 0.8741 | 0.9259 | 0.2298 |
| test | mack | 750 | 0.1486 | 0.0307 | 0.0970 | 0.0223 | 0.6333 | 0.7027 | 0.4834 |
| validation | mack | 135 | 0.1343 | 0.0279 | 0.0522 | 0.0182 | 0.6593 | 0.7778 | 0.7376 |
| test | odp_bootstrap | 750 | 0.1486 | 0.0307 | 0.0956 | 0.0229 | 0.7227 | 0.7893 | 1.3246 |
| validation | odp_bootstrap | 135 | 0.1343 | 0.0279 | 0.0525 | 0.0198 | 0.7778 | 0.8519 | 0.9910 |
| test | bf | 750 | 0.0563 | 0.0290 | 0.0448 | 0.0271 | 0.8560 | 0.8933 | 0.4476 |
| validation | bf | 135 | 0.0638 | 0.0317 | 0.0454 | 0.0277 | 0.8222 | 0.8667 | 0.5199 |
| test | bayes_csr | 750 | 0.3618 | 0.0352 | 0.0953 | 0.0237 | 0.8000 | 0.8680 | 2.0439 |
| validation | bayes_csr | 135 | 0.0822 | 0.0314 | 0.0483 | 0.0250 | 0.8074 | 0.8519 | 0.5178 |
| test | deep_triangle | 750 | 0.0642 | 0.0450 | 0.0475 | 0.0319 | 0.9227 | 0.9520 | 0.3347 |
| validation | deep_triangle | 135 | 0.0668 | 0.0435 | 0.0490 | 0.0282 | 0.8741 | 0.9037 | 0.3238 |
| test | bayes_csr_r4 | 750 | 0.2098 | 0.0352 | 0.0886 | 0.0236 | 0.8013 | 0.8693 | 1.0569 |
| validation | bayes_csr_r4 | 135 | 0.0822 | 0.0314 | 0.0483 | 0.0250 | 0.8074 | 0.8519 | 0.5178 |
| test | pic | 750 | 0.2227 | 0.0248 | 0.1290 | 0.0180 | 0.6160 | 0.6747 | 0.8648 |
| validation | pic | 135 | 0.1451 | 0.0290 | 0.1165 | 0.0176 | 0.6222 | 0.7259 | 0.2733 |

## ReservingPFN 对比 PIC（Δ = 模型 − PIC，公司整群 bootstrap 1 万次）

| split | model | loss | n | mean_model | mean_pic | share_model_better | p_wilcoxon | p_dm | delta_tri | lo_tri | hi_tri | lo_com | hi_com |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| test | pfn | crps | 750 | 0.0348 | 0.1290 | 0.5507 | 0.0000 | 0.0070 | -0.0941 | -0.1703 | -0.0367 | -0.2488 | -0.0449 |
| test | pfn | rre | 750 | 0.0463 | 0.2227 | 0.5707 | 0.0000 | 0.0197 | -0.1764 | -0.3375 | -0.0591 | -0.3274 | -0.0829 |
| test | pfn_r8 | crps | 750 | 0.0337 | 0.1290 | 0.5373 | 0.0000 | 0.0063 | -0.0952 | -0.1693 | -0.0373 | -0.2460 | -0.0460 |
| test | pfn_r8 | rre | 750 | 0.0463 | 0.2227 | 0.5707 | 0.0000 | 0.0197 | -0.1764 | -0.3440 | -0.0594 | -0.3286 | -0.0840 |
| validation | pfn | crps | 135 | 0.0306 | 0.1165 | 0.5259 | 0.2098 | 0.2252 | -0.0859 | -0.2602 | -0.0047 | -0.2078 | -0.0059 |
| validation | pfn | rre | 135 | 0.0408 | 0.1451 | 0.5185 | 0.0968 | 0.1453 | -0.1043 | -0.2805 | -0.0151 | -0.2529 | -0.0158 |
| validation | pfn_r8 | crps | 135 | 0.0299 | 0.1165 | 0.5185 | 0.2074 | 0.2215 | -0.0865 | -0.2535 | -0.0057 | -0.2062 | -0.0062 |
| validation | pfn_r8 | rre | 135 | 0.0408 | 0.1451 | 0.5185 | 0.0968 | 0.1453 | -0.1043 | -0.2715 | -0.0146 | -0.2483 | -0.0155 |

## 失败清单

| vintage | line | grcode | split | note |
| --- | --- | --- | --- | --- |
| cas_1988_1997 | comauto | 13420 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | comauto | 17884 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | comauto | 28886 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | wkcomp | 3000 | test | fewer than 5 positive paid or incurred cells |
| cas_1988_1997 | wkcomp | 10022 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | wkcomp | 13943 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | wkcomp | 41580 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 669 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 3085 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 10020 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 10022 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 10083 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 10380 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 14010 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 14753 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 17124 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 17299 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 18791 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 24830 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 26433 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 27766 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 33111 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 36013 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | othliab | 36340 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | prodliab | 833 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | prodliab | 6459 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | prodliab | 7625 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | prodliab | 9571 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | prodliab | 15792 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1988_1997 | prodliab | 28258 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | comauto | 29297 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | wkcomp | 26956 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | wkcomp | 41580 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | wkcomp | 43915 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | medmal | 10393 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | medmal | 33111 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 7080 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 10048 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 16888 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 16985 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 17329 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 17450 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 18791 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 22020 | validation | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 27278 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 30449 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 33111 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 35866 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 36234 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 37206 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 42552 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 42927 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | othliab | 43842 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | prodliab | 9571 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | prodliab | 10308 | test | predictive log-sd above 2: parameters not identified by the data |
| cas_1998_2007 | prodliab | 37206 | test | predictive log-sd above 2: parameters not identified by the data |
