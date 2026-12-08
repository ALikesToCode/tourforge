Run on 2026-12-08 04:13 UTC with `tourforge bench --set large --time 30 --seeds 2 --markdown benchmarks/large.md --json benchmarks/large.json`.

Machine: Intel(R) Core(TM) Ultra 9 285HX, 24 logical CPUs, single-threaded run; load average at the end [47.1, 44.6, 42.6]. Python 3.12.13, NumPy 2.5.5, Numba 0.68.1, tourforge 0.1.0.

Gap is the percentage above the published optimal tour length. "Local search" is the gap after greedy construction plus 2-opt and Or-opt, before any iterated local search (seed 0).

| Instance | n | Distance | Optimum | Local search | Best | Mean | Worst | Optimal runs | Mean ILS rounds |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| u1060 | 1060 | EUC_2D | 224094 | 3.36% | 0.105% | 0.166% | 0.227% | 0/2 | 641,264 |
| vm1084 | 1084 | EUC_2D | 239297 | 7.31% | 0.147% | 0.275% | 0.404% | 0/2 | 770,608 |
| pcb1173 | 1173 | EUC_2D | 56892 | 5.53% | 0.049% | 0.457% | 0.865% | 0/2 | 835,696 |
| d1291 | 1291 | EUC_2D | 50801 | 9.87% | 3.335% | 3.372% | 3.409% | 0/2 | 980,336 |
| nrw1379 | 1379 | EUC_2D | 56638 | 5.69% | 0.134% | 0.154% | 0.175% | 0/2 | 799,376 |
| u1432 | 1432 | EUC_2D | 152970 | 8.42% | 0.234% | 0.239% | 0.243% | 0/2 | 993,456 |
| d1655 | 1655 | EUC_2D | 62128 | 9.72% | 0.901% | 1.276% | 1.651% | 0/2 | 948,320 |
| u2152 | 2152 | EUC_2D | 64253 | 7.29% | 0.683% | 0.764% | 0.845% | 0/2 | 1,060,080 |
| pr2392 | 2392 | EUC_2D | 378032 | 5.95% | 0.590% | 0.601% | 0.612% | 0/2 | 884,592 |
| pcb3038 | 3038 | EUC_2D | 137694 | 5.24% | 0.479% | 0.528% | 0.576% | 0/2 | 779,888 |
| fnl4461 | 4461 | EUC_2D | 182566 | 3.48% | 0.401% | 0.401% | 0.402% | 0/2 | 729,712 |
| rl5915 | 5915 | EUC_2D | 565530 | 8.01% | 0.898% | 0.947% | 0.996% | 0/2 | 1,015,728 |

Over 12 instances: mean gap 0.765%, largest mean gap 3.372%, optimum reached in at least one run on 0 and in every run on 0.
