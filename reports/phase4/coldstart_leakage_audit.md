# 冷启动截断的泄露审计（验证集公司，测试集打开后应审稿意见增加）

做法：把被截掉的事故年（除最近 k 个以外）的已付、已报案、IBNR 与保费全部改成离谱的数值，检查各方法用到的东西是否完全不变；再改动一个保留的事故年作为阳性对照，扩展模型的输出必须改变。

**结论：通过。**

| k | n_triangles | max_diff_logits | max_diff_retained_features | max_diff_rel_premium | max_diff_comparators | max_diff_target | positive_control_logit_change |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 135 | 0 | 0 | 0 | 0 | 0 | 10.3 |
| 2 | 135 | 0 | 0 | 0 | 0 | 0 | 10.8 |
| 3 | 135 | 0 | 0 | 0 | 0 | 0 | 11.4 |
| 4 | 135 | 0 | 0 | 0 | 0 | 0 | 12.2 |
| 5 | 135 | 0 | 0 | 0 | 0 | 0 | 11.3 |
| 6 | 135 | 0 | 0 | 0 | 0 | 0 | 11.5 |
| 7 | 135 | 0 | 0 | 0 | 0 | 0 | 11.6 |
| 8 | 135 | 0 | 0 | 0 | 0 | 0 | 12 |
| 9 | 135 | 0 | 0 | 0 | 0 | 0 | 11.4 |
| 10 | 135 | 0 | 0 | 0 | 0 | 0 | 10.9 |

比较方法所用同业（进展因子与 BF 的 ELR）：

| vintage | line | n_peers | all_validation | any_test | all_observed_triangles |
| --- | --- | --- | --- | --- | --- |
| cas_1988_1997 | ppauto | 14 | True | False | True |
| cas_1988_1997 | comauto | 14 | True | False | True |
| cas_1988_1997 | wkcomp | 10 | True | False | True |
| cas_1988_1997 | medmal | 2 | True | False | True |
| cas_1988_1997 | othliab | 23 | True | False | True |
| cas_1988_1997 | prodliab | 4 | True | False | True |
| cas_1998_2007 | ppauto | 15 | True | False | True |
| cas_1998_2007 | comauto | 16 | True | False | True |
| cas_1998_2007 | wkcomp | 7 | True | False | True |
| cas_1998_2007 | medmal | 2 | True | False | True |
| cas_1998_2007 | othliab | 23 | True | False | True |
| cas_1998_2007 | prodliab | 5 | True | False | True |
