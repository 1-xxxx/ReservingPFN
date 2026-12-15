# R5 附录：链梯法 0 单元格口径敏感性（测试集，事后敏感性分析，不替换主结果）

| stratum | method | n | rre_mean | rre_median | bias | mdape |
| --- | --- | --- | --- | --- | --- | --- |
| all | CL textbook (main) | 750 | 0.1486 | 0.0307 | 0.0384 | 32.9478 |
| all | CL zero as missing (R5) | 750 | 0.0980 | 0.0304 | 0.0392 | 32.6890 |
| all | ReservingPFN | 750 | 0.0463 | 0.0226 | 0.0059 | 21.9105 |
| non_sparse | CL textbook (main) | 735 | 0.1092 | 0.0300 | 0.0503 | 32.1195 |
| non_sparse | CL zero as missing (R5) | 735 | 0.0967 | 0.0295 | 0.0385 | 31.8540 |
| non_sparse | ReservingPFN | 735 | 0.0417 | 0.0224 | 0.0014 | 21.5539 |
| sparse | CL textbook (main) | 15 | 2.0802 | 0.0785 | -0.5429 | 97.0044 |
| sparse | CL zero as missing (R5) | 15 | 0.1613 | 0.0666 | 0.0745 | 97.3607 |
| sparse | ReservingPFN | 15 | 0.2701 | 0.0954 | 0.2276 | 100.3163 |
