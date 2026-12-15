# PPC 摘要（all companies）

- 运行目录：`runs/phase2_ppc_final_20261215T171712Z`；合成样本 10000 个；真实上三角 885 个
- 最近邻检验：真实三角形落在合成样本 99% 距离之外的比例 = 0.034（理想约 0.01）；真实/合成最近邻距离中位数之比 = 1.30（理想约 1）
- 分组的最近邻超界比例（R3 稀疏分层、折别、险种）：R3 sparse (<=27) 0.412，R3 non-sparse (>27) 0.026，split validation 0.037，split test 0.033，ppauto 0.000，comauto 0.015，wkcomp 0.036，medmal 0.000，othliab 0.056，prodliab 0.111
- R3 分层样本量：稀疏 17，非稀疏 868
- 机制启用比例：settlement_change 0.49，inflation 0.70，regime 0.30，recovery 0.90，no_case 0.05，heavy 0.40，ay_cat 0.10，cal_shock 0.10，artefact 0.03

## 支撑集表

real_inside_syn_1_99：真实统计量落在合成分布 1%–99% 区间内的比例（低 = 先验太窄）；syn_outside_real_range：合成统计量超出真实数据全范围的比例（高 = 先验太宽）。

| scope | statistic | n_real | real_inside_syn_1_99 | syn_outside_real_range | real_below_syn_p5 | real_above_syn_p95 |
| --- | --- | --- | --- | --- | --- | --- |
| all lines | paid_lr_lag1 | 885 | 0.997 | 0.005 | 0.045 | 0.010 |
| all lines | paid_lr_latest_ay1 | 885 | 0.923 | 0.000 | 0.112 | 0.041 |
| all lines | paid_ata_1 | 876 | 0.992 | 0.001 | 0.051 | 0.026 |
| all lines | paid_ata_2 | 881 | 0.981 | 0.000 | 0.081 | 0.043 |
| all lines | paid_ata_4 | 884 | 0.982 | 0.000 | 0.005 | 0.036 |
| all lines | paid_ata_7 | 881 | 0.994 | 0.002 | 0.026 | 0.010 |
| all lines | inc_ata_1 | 883 | 0.972 | 0.000 | 0.069 | 0.034 |
| all lines | inc_ata_4 | 884 | 0.971 | 0.001 | 0.070 | 0.029 |
| all lines | paid_to_inc_lag1 | 883 | 0.999 | 0.000 | 0.029 | 0.016 |
| all lines | paid_to_inc_lag5 | 884 | 0.992 | 0.000 | 0.008 | 0.003 |
| all lines | inc_to_paid_ay1_lag10 | 858 | 0.983 | 0.000 | 0.016 | 0.006 |
| all lines | neg_paid_rate | 885 | 0.990 | 0.000 | 0.000 | 0.033 |
| all lines | neg_inc_rate | 885 | 0.981 | 0.000 | 0.019 | 0.060 |
| all lines | paid_inc_skew | 884 | 0.974 | 0.000 | 0.035 | 0.057 |
| all lines | paid_inc_kurt | 884 | 0.972 | 0.001 | 0.079 | 0.054 |
| R3 sparse (<=27) | paid_lr_lag1 | 17 | 1.000 | 0.827 | 0.941 | 0.000 |
| R3 sparse (<=27) | paid_lr_latest_ay1 | 17 | 0.294 | 0.000 | 0.706 | 0.235 |
| R3 sparse (<=27) | paid_ata_1 | 11 | 0.818 | 0.003 | 0.364 | 0.091 |
| R3 sparse (<=27) | paid_ata_2 | 13 | 0.769 | 0.002 | 0.385 | 0.308 |
| R3 sparse (<=27) | paid_ata_4 | 16 | 0.688 | 0.000 | 0.062 | 0.312 |
| R3 sparse (<=27) | paid_ata_7 | 15 | 0.933 | 0.045 | 0.000 | 0.067 |
| R3 sparse (<=27) | inc_ata_1 | 16 | 0.625 | 0.012 | 0.438 | 0.188 |
| R3 sparse (<=27) | inc_ata_4 | 16 | 0.500 | 0.001 | 0.250 | 0.312 |
| R3 sparse (<=27) | paid_to_inc_lag1 | 16 | 1.000 | 0.000 | 0.562 | 0.062 |
| R3 sparse (<=27) | paid_to_inc_lag5 | 16 | 0.875 | 0.000 | 0.188 | 0.000 |
| R3 sparse (<=27) | inc_to_paid_ay1_lag10 | 10 | 1.000 | 0.278 | 0.000 | 0.000 |
| R3 sparse (<=27) | neg_paid_rate | 17 | 1.000 | 0.028 | 0.000 | 0.059 |
| R3 sparse (<=27) | neg_inc_rate | 17 | 1.000 | 0.309 | 0.059 | 0.000 |
| R3 sparse (<=27) | paid_inc_skew | 16 | 0.875 | 0.581 | 0.000 | 0.375 |
| R3 sparse (<=27) | paid_inc_kurt | 16 | 0.875 | 0.813 | 0.000 | 0.312 |
| R3 non-sparse (>27) | paid_lr_lag1 | 868 | 0.997 | 0.005 | 0.028 | 0.010 |
| R3 non-sparse (>27) | paid_lr_latest_ay1 | 868 | 0.935 | 0.000 | 0.100 | 0.037 |
| R3 non-sparse (>27) | paid_ata_1 | 865 | 0.994 | 0.002 | 0.047 | 0.025 |
| R3 non-sparse (>27) | paid_ata_2 | 868 | 0.984 | 0.000 | 0.076 | 0.039 |
| R3 non-sparse (>27) | paid_ata_4 | 868 | 0.987 | 0.005 | 0.003 | 0.031 |
| R3 non-sparse (>27) | paid_ata_7 | 866 | 0.995 | 0.002 | 0.027 | 0.009 |
| R3 non-sparse (>27) | inc_ata_1 | 867 | 0.978 | 0.001 | 0.062 | 0.031 |
| R3 non-sparse (>27) | inc_ata_4 | 868 | 0.979 | 0.001 | 0.067 | 0.024 |
| R3 non-sparse (>27) | paid_to_inc_lag1 | 867 | 0.999 | 0.000 | 0.020 | 0.015 |
| R3 non-sparse (>27) | paid_to_inc_lag5 | 868 | 0.994 | 0.005 | 0.005 | 0.003 |
| R3 non-sparse (>27) | inc_to_paid_ay1_lag10 | 848 | 0.982 | 0.000 | 0.017 | 0.006 |
| R3 non-sparse (>27) | neg_paid_rate | 868 | 0.990 | 0.000 | 0.000 | 0.032 |
| R3 non-sparse (>27) | neg_inc_rate | 868 | 0.980 | 0.000 | 0.018 | 0.061 |
| R3 non-sparse (>27) | paid_inc_skew | 868 | 0.976 | 0.004 | 0.036 | 0.051 |
| R3 non-sparse (>27) | paid_inc_kurt | 868 | 0.974 | 0.005 | 0.081 | 0.050 |
| split validation | paid_lr_lag1 | 135 | 0.985 | 0.005 | 0.037 | 0.030 |
| split validation | paid_lr_latest_ay1 | 135 | 0.933 | 0.022 | 0.096 | 0.007 |
| split validation | paid_ata_1 | 133 | 0.992 | 0.002 | 0.053 | 0.023 |
| split validation | paid_ata_2 | 134 | 0.993 | 0.019 | 0.090 | 0.030 |
| split validation | paid_ata_4 | 135 | 0.978 | 0.006 | 0.007 | 0.059 |
| split validation | paid_ata_7 | 134 | 0.993 | 0.024 | 0.030 | 0.015 |
| split validation | inc_ata_1 | 135 | 0.978 | 0.045 | 0.059 | 0.022 |
| split validation | inc_ata_4 | 135 | 0.970 | 0.004 | 0.096 | 0.022 |
| split validation | paid_to_inc_lag1 | 135 | 1.000 | 0.000 | 0.037 | 0.044 |
| split validation | paid_to_inc_lag5 | 135 | 0.993 | 0.105 | 0.000 | 0.007 |
| split validation | inc_to_paid_ay1_lag10 | 130 | 0.992 | 0.085 | 0.008 | 0.000 |
| split validation | neg_paid_rate | 135 | 0.993 | 0.004 | 0.000 | 0.044 |
| split validation | neg_inc_rate | 135 | 0.978 | 0.000 | 0.015 | 0.089 |
| split validation | paid_inc_skew | 135 | 0.970 | 0.013 | 0.052 | 0.030 |
| split validation | paid_inc_kurt | 135 | 0.970 | 0.018 | 0.089 | 0.052 |
| split test | paid_lr_lag1 | 750 | 0.999 | 0.017 | 0.047 | 0.007 |
| split test | paid_lr_latest_ay1 | 750 | 0.921 | 0.000 | 0.115 | 0.047 |
| split test | paid_ata_1 | 743 | 0.992 | 0.001 | 0.051 | 0.027 |
| split test | paid_ata_2 | 747 | 0.979 | 0.000 | 0.079 | 0.046 |
| split test | paid_ata_4 | 749 | 0.983 | 0.000 | 0.004 | 0.032 |
| split test | paid_ata_7 | 747 | 0.995 | 0.002 | 0.025 | 0.009 |
| split test | inc_ata_1 | 748 | 0.971 | 0.000 | 0.071 | 0.036 |
| split test | inc_ata_4 | 749 | 0.971 | 0.001 | 0.065 | 0.031 |
| split test | paid_to_inc_lag1 | 748 | 0.999 | 0.000 | 0.028 | 0.011 |
| split test | paid_to_inc_lag5 | 749 | 0.992 | 0.000 | 0.009 | 0.003 |
| split test | inc_to_paid_ay1_lag10 | 728 | 0.981 | 0.000 | 0.018 | 0.007 |
| split test | neg_paid_rate | 750 | 0.989 | 0.000 | 0.000 | 0.031 |
| split test | neg_inc_rate | 750 | 0.981 | 0.000 | 0.020 | 0.055 |
| split test | paid_inc_skew | 749 | 0.975 | 0.000 | 0.032 | 0.061 |
| split test | paid_inc_kurt | 749 | 0.972 | 0.001 | 0.077 | 0.055 |
| ppauto | paid_lr_lag1 | 191 | 1.000 | 0.431 | 0.000 | 0.016 |
| ppauto | paid_lr_latest_ay1 | 191 | 0.995 | 0.021 | 0.010 | 0.031 |
| ppauto | paid_ata_1 | 191 | 1.000 | 0.158 | 0.010 | 0.000 |
| ppauto | paid_ata_2 | 191 | 1.000 | 0.318 | 0.010 | 0.000 |
| ppauto | paid_ata_4 | 191 | 0.995 | 0.170 | 0.005 | 0.000 |
| ppauto | paid_ata_7 | 191 | 1.000 | 0.341 | 0.058 | 0.000 |
| ppauto | inc_ata_1 | 191 | 1.000 | 0.062 | 0.052 | 0.005 |
| ppauto | inc_ata_4 | 191 | 1.000 | 0.298 | 0.026 | 0.000 |
| ppauto | paid_to_inc_lag1 | 191 | 1.000 | 0.252 | 0.000 | 0.010 |
| ppauto | paid_to_inc_lag5 | 191 | 1.000 | 0.241 | 0.000 | 0.000 |
| ppauto | inc_to_paid_ay1_lag10 | 191 | 0.979 | 0.016 | 0.021 | 0.005 |
| ppauto | neg_paid_rate | 191 | 0.979 | 0.002 | 0.000 | 0.042 |
| ppauto | neg_inc_rate | 191 | 0.942 | 0.000 | 0.016 | 0.131 |
| ppauto | paid_inc_skew | 191 | 0.984 | 0.011 | 0.016 | 0.005 |
| ppauto | paid_inc_kurt | 191 | 0.937 | 0.008 | 0.188 | 0.005 |
| comauto | paid_lr_lag1 | 196 | 0.995 | 0.016 | 0.010 | 0.010 |
| comauto | paid_lr_latest_ay1 | 196 | 0.964 | 0.042 | 0.051 | 0.005 |
| comauto | paid_ata_1 | 196 | 1.000 | 0.077 | 0.020 | 0.000 |
| comauto | paid_ata_2 | 196 | 1.000 | 0.022 | 0.036 | 0.005 |
| comauto | paid_ata_4 | 196 | 0.995 | 0.027 | 0.005 | 0.005 |
| comauto | paid_ata_7 | 196 | 1.000 | 0.188 | 0.010 | 0.000 |
| comauto | inc_ata_1 | 196 | 1.000 | 0.036 | 0.077 | 0.010 |
| comauto | inc_ata_4 | 196 | 0.990 | 0.030 | 0.046 | 0.005 |
| comauto | paid_to_inc_lag1 | 196 | 0.995 | 0.000 | 0.015 | 0.010 |
| comauto | paid_to_inc_lag5 | 196 | 0.995 | 0.105 | 0.000 | 0.005 |
| comauto | inc_to_paid_ay1_lag10 | 192 | 0.979 | 0.078 | 0.021 | 0.000 |
| comauto | neg_paid_rate | 196 | 0.995 | 0.001 | 0.000 | 0.010 |
| comauto | neg_inc_rate | 196 | 0.995 | 0.001 | 0.026 | 0.026 |
| comauto | paid_inc_skew | 196 | 0.974 | 0.011 | 0.061 | 0.015 |
| comauto | paid_inc_kurt | 196 | 0.974 | 0.013 | 0.112 | 0.020 |
| wkcomp | paid_lr_lag1 | 112 | 0.991 | 0.005 | 0.071 | 0.009 |
| wkcomp | paid_lr_latest_ay1 | 112 | 0.955 | 0.015 | 0.054 | 0.036 |
| wkcomp | paid_ata_1 | 109 | 1.000 | 0.017 | 0.037 | 0.009 |
| wkcomp | paid_ata_2 | 109 | 1.000 | 0.045 | 0.037 | 0.009 |
| wkcomp | paid_ata_4 | 111 | 0.973 | 0.000 | 0.009 | 0.036 |
| wkcomp | paid_ata_7 | 111 | 0.991 | 0.043 | 0.009 | 0.009 |
| wkcomp | inc_ata_1 | 111 | 0.991 | 0.062 | 0.027 | 0.000 |
| wkcomp | inc_ata_4 | 111 | 0.991 | 0.041 | 0.009 | 0.009 |
| wkcomp | paid_to_inc_lag1 | 111 | 1.000 | 0.000 | 0.063 | 0.009 |
| wkcomp | paid_to_inc_lag5 | 111 | 0.991 | 0.103 | 0.000 | 0.009 |
| wkcomp | inc_to_paid_ay1_lag10 | 107 | 0.972 | 0.049 | 0.028 | 0.009 |
| wkcomp | neg_paid_rate | 112 | 1.000 | 0.008 | 0.000 | 0.018 |
| wkcomp | neg_inc_rate | 112 | 0.991 | 0.000 | 0.071 | 0.062 |
| wkcomp | paid_inc_skew | 111 | 0.991 | 0.048 | 0.009 | 0.009 |
| wkcomp | paid_inc_kurt | 111 | 0.973 | 0.063 | 0.081 | 0.000 |
| medmal | paid_lr_lag1 | 29 | 1.000 | 0.582 | 0.000 | 0.000 |
| medmal | paid_lr_latest_ay1 | 29 | 0.931 | 0.028 | 0.069 | 0.138 |
| medmal | paid_ata_1 | 29 | 0.966 | 0.823 | 0.000 | 0.310 |
| medmal | paid_ata_2 | 29 | 0.828 | 0.778 | 0.000 | 0.379 |
| medmal | paid_ata_4 | 29 | 0.931 | 0.182 | 0.000 | 0.172 |
| medmal | paid_ata_7 | 29 | 1.000 | 0.112 | 0.000 | 0.000 |
| medmal | inc_ata_1 | 29 | 0.897 | 0.021 | 0.034 | 0.310 |
| medmal | inc_ata_4 | 29 | 0.862 | 0.011 | 0.276 | 0.103 |
| medmal | paid_to_inc_lag1 | 29 | 1.000 | 0.810 | 0.069 | 0.000 |
| medmal | paid_to_inc_lag5 | 29 | 0.931 | 0.005 | 0.138 | 0.000 |
| medmal | inc_to_paid_ay1_lag10 | 29 | 1.000 | 0.044 | 0.000 | 0.034 |
| medmal | neg_paid_rate | 29 | 1.000 | 0.070 | 0.000 | 0.000 |
| medmal | neg_inc_rate | 29 | 0.862 | 0.364 | 0.000 | 0.207 |
| medmal | paid_inc_skew | 29 | 0.897 | 0.004 | 0.069 | 0.103 |
| medmal | paid_inc_kurt | 29 | 0.966 | 0.158 | 0.000 | 0.103 |
| othliab | paid_lr_lag1 | 303 | 0.997 | 0.006 | 0.066 | 0.007 |
| othliab | paid_lr_latest_ay1 | 303 | 0.865 | 0.000 | 0.195 | 0.050 |
| othliab | paid_ata_1 | 298 | 0.987 | 0.002 | 0.101 | 0.037 |
| othliab | paid_ata_2 | 302 | 0.970 | 0.000 | 0.156 | 0.076 |
| othliab | paid_ata_4 | 303 | 0.977 | 0.005 | 0.003 | 0.053 |
| othliab | paid_ata_7 | 300 | 0.993 | 0.002 | 0.030 | 0.017 |
| othliab | inc_ata_1 | 302 | 0.950 | 0.000 | 0.076 | 0.046 |
| othliab | inc_ata_4 | 303 | 0.964 | 0.001 | 0.119 | 0.036 |
| othliab | paid_to_inc_lag1 | 302 | 1.000 | 0.000 | 0.040 | 0.023 |
| othliab | paid_to_inc_lag5 | 303 | 0.993 | 0.000 | 0.010 | 0.000 |
| othliab | inc_to_paid_ay1_lag10 | 287 | 0.986 | 0.000 | 0.010 | 0.007 |
| othliab | neg_paid_rate | 303 | 0.987 | 0.000 | 0.000 | 0.050 |
| othliab | neg_inc_rate | 303 | 1.000 | 0.017 | 0.003 | 0.033 |
| othliab | paid_inc_skew | 303 | 0.967 | 0.000 | 0.040 | 0.125 |
| othliab | paid_inc_kurt | 303 | 0.990 | 0.024 | 0.010 | 0.116 |
| prodliab | paid_lr_lag1 | 54 | 1.000 | 0.017 | 0.185 | 0.019 |
| prodliab | paid_lr_latest_ay1 | 54 | 0.778 | 0.000 | 0.370 | 0.111 |
| prodliab | paid_ata_1 | 53 | 0.962 | 0.008 | 0.094 | 0.038 |
| prodliab | paid_ata_2 | 54 | 0.944 | 0.000 | 0.204 | 0.037 |
| prodliab | paid_ata_4 | 54 | 0.963 | 0.011 | 0.000 | 0.111 |
| prodliab | paid_ata_7 | 54 | 0.963 | 0.038 | 0.000 | 0.056 |
| prodliab | inc_ata_1 | 54 | 0.889 | 0.007 | 0.167 | 0.074 |
| prodliab | inc_ata_4 | 54 | 0.852 | 0.002 | 0.056 | 0.185 |
| prodliab | paid_to_inc_lag1 | 54 | 1.000 | 0.000 | 0.037 | 0.037 |
| prodliab | paid_to_inc_lag5 | 54 | 0.981 | 0.056 | 0.000 | 0.019 |
| prodliab | inc_to_paid_ay1_lag10 | 52 | 1.000 | 0.053 | 0.000 | 0.000 |
| prodliab | neg_paid_rate | 54 | 1.000 | 0.028 | 0.000 | 0.037 |
| prodliab | neg_inc_rate | 54 | 1.000 | 0.166 | 0.000 | 0.000 |
| prodliab | paid_inc_skew | 54 | 0.981 | 0.031 | 0.019 | 0.074 |
| prodliab | paid_inc_kurt | 54 | 0.981 | 0.244 | 0.000 | 0.093 |
