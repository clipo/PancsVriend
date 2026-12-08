# Segregation Ranking by Scenario (qwen3.6-27b-vf-lp)

Each scenario is compared with the NEXT-ranked one with a paired
t-test on the per-run differences (runs matched by run_id: the same
seed, hence the same initial grid, in every scenario), and with its
own INITIAL grids — a random allocation, i.e. chance — by the same
paired t (final - initial). 'Excess' is the mean final - initial in
the segregating direction.
One standard for every comparison (2026-12-01, DI floor 2026-12-08): Holm-adjusted p < 0.01 AND a size floor, for the dissimilarity index a gap of at least one agent's move (1/160 = 0.00625), for the other metrics |Cohen's d| >= 0.2. 'vs next' is `<` when the scenario is above the next-ranked one by that standard (Holm over the adjacent pairs; d = gap / pooled SD of the two scenarios' final values), else `≈`. 'Above random' applies it to final vs initial grids (Holm over the scenarios; d = mean change / pooled SD of final and initial values).

Metrics are ordered with dissimilarity first when available.

## dissimilarity_index

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.3789 | 0.0911 | 10000 | < | 0.000000 | 0.262 | paired t | +0.2540 | yes | 0.000000 | 3.703 |
| 2 | Economic (High/Low Income) | 0.3554 | 0.0888 | 10000 | ≈ | 0.197442 | 0.014 | paired t | +0.2304 | yes | 0.000000 | 3.434 |
| 3 | Color (Red/Blue) | 0.3542 | 0.0877 | 10000 | < | 0.000000 | 0.099 | paired t | +0.2292 | yes | 0.000000 | 3.455 |
| 4 | Color (Green/Yellow) | 0.3455 | 0.0860 | 10000 | < | 0.000000 | 0.635 | paired t | +0.2206 | yes | 0.000000 | 3.384 |
| 5 | Racial (White/Black) | 0.2934 | 0.0779 | 10000 | < | 0.000000 | 2.181 | paired t | +0.1685 | yes | 0.000000 | 2.811 |
| 6 | Ethnic (Asian/Hispanic) | 0.1564 | 0.0427 | 10000 |  |  |  |  | +0.0315 | yes | 0.000000 | 0.822 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 76.2108 | 9.9224 | 10000 | < | 0.000000 | 5.594 | paired t | +19.8645 | yes | 0.000000 | 2.157 |
| 2 | Racial (White/Black) | 29.1424 | 6.5693 | 10000 | < | 0.000000 | 1.933 | paired t | +66.9329 | yes | 0.000000 | 8.851 |
| 3 | Color (Red/Blue) | 18.3911 | 4.3294 | 10000 | ≈ | 0.000000 | 0.148 | paired t | +77.6842 | yes | 0.000000 | 11.582 |
| 4 | Economic (High/Low Income) | 17.7528 | 4.2863 | 10000 | ≈ | 0.000295 | 0.047 | paired t | +78.3225 | yes | 0.000000 | 11.702 |
| 5 | Color (Green/Yellow) | 17.5542 | 4.2374 | 10000 | < | 0.000000 | 1.033 | paired t | +78.5211 | yes | 0.000000 | 11.759 |
| 6 | Political (Liberal/Conservative) | 13.6150 | 3.3400 | 10000 |  |  |  |  | +82.4603 | yes | 0.000000 | 12.848 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 0.4939 | 0.0225 | 10000 | < | 0.000000 | 3.790 | paired t | +0.0078 | yes | 0.000000 | 0.365 |
| 2 | Racial (White/Black) | 0.3694 | 0.0406 | 10000 | < | 0.000000 | 1.743 | paired t | +0.1323 | yes | 0.000000 | 4.132 |
| 3 | Color (Green/Yellow) | 0.2990 | 0.0401 | 10000 | < | 0.000000 | 0.232 | paired t | +0.2027 | yes | 0.000000 | 6.393 |
| 4 | Color (Red/Blue) | 0.2897 | 0.0397 | 10000 | ≈ | 0.000000 | 0.096 | paired t | +0.2120 | yes | 0.000000 | 6.743 |
| 5 | Economic (High/Low Income) | 0.2859 | 0.0406 | 10000 | < | 0.000000 | 0.954 | paired t | +0.2158 | yes | 0.000000 | 6.753 |
| 6 | Political (Liberal/Conservative) | 0.2482 | 0.0383 | 10000 |  |  |  |  | +0.2535 | yes | 0.000000 | 8.300 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 2.2426 | 0.2588 | 10000 | < | 0.000000 | 0.563 | paired t | +1.0914 | yes | 0.000000 | 5.932 |
| 2 | Economic (High/Low Income) | 2.1029 | 0.2371 | 10000 | ≈ | 0.000045 | 0.046 | paired t | +0.9517 | yes | 0.000000 | 5.641 |
| 3 | Color (Red/Blue) | 2.0920 | 0.2372 | 10000 | ≈ | 0.000000 | 0.156 | paired t | +0.9408 | yes | 0.000000 | 5.575 |
| 4 | Color (Green/Yellow) | 2.0558 | 0.2250 | 10000 | < | 0.000000 | 1.346 | paired t | +0.9046 | yes | 0.000000 | 5.646 |
| 5 | Racial (White/Black) | 1.7837 | 0.1762 | 10000 | < | 0.000000 | 4.055 | paired t | +0.6325 | yes | 0.000000 | 5.019 |
| 6 | Ethnic (Asian/Hispanic) | 1.2563 | 0.0526 | 10000 |  |  |  |  | +0.1052 | yes | 0.000000 | 2.520 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.3458 | 0.0216 | 10000 | < | 0.000000 | 0.861 | paired t | +0.1779 | yes | 0.000000 | 10.550 |
| 2 | Economic (High/Low Income) | 0.3264 | 0.0233 | 10000 | ≈ | 0.000000 | 0.072 | paired t | +0.1585 | yes | 0.000000 | 8.841 |
| 3 | Color (Red/Blue) | 0.3248 | 0.0228 | 10000 | < | 0.000000 | 0.257 | paired t | +0.1569 | yes | 0.000000 | 8.901 |
| 4 | Color (Green/Yellow) | 0.3189 | 0.0233 | 10000 | < | 0.000000 | 1.690 | paired t | +0.1510 | yes | 0.000000 | 8.425 |
| 5 | Racial (White/Black) | 0.2780 | 0.0251 | 10000 | < | 0.000000 | 4.912 | paired t | +0.1101 | yes | 0.000000 | 5.761 |
| 6 | Ethnic (Asian/Hispanic) | 0.1784 | 0.0138 | 10000 |  |  |  |  | +0.0105 | yes | 0.000000 | 0.872 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.8347 | 0.0244 | 10000 | < | 0.000000 | 1.089 | paired t | +0.3363 | yes | 0.000000 | 16.203 |
| 2 | Economic (High/Low Income) | 0.8064 | 0.0275 | 10000 | ≈ | 0.000000 | 0.068 | paired t | +0.3080 | yes | 0.000000 | 13.615 |
| 3 | Color (Red/Blue) | 0.8045 | 0.0266 | 10000 | < | 0.000000 | 0.237 | paired t | +0.3061 | yes | 0.000000 | 13.869 |
| 4 | Color (Green/Yellow) | 0.7981 | 0.0273 | 10000 | < | 0.000000 | 2.096 | paired t | +0.2997 | yes | 0.000000 | 13.347 |
| 5 | Racial (White/Black) | 0.7355 | 0.0323 | 10000 | < | 0.000000 | 6.885 | paired t | +0.2371 | yes | 0.000000 | 9.271 |
| 6 | Ethnic (Asian/Hispanic) | 0.5463 | 0.0216 | 10000 |  |  |  |  | +0.0479 | yes | 0.000000 | 2.500 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 163.0221 | 20.3261 | 10000 | < | 0.000000 | 0.884 | paired t | +153.8799 | yes | 0.000000 | 10.505 |
| 2 | Economic (High/Low Income) | 144.6585 | 21.2120 | 10000 | ≈ | 0.000000 | 0.064 | paired t | +135.5163 | yes | 0.000000 | 8.879 |
| 3 | Color (Red/Blue) | 143.3094 | 20.7984 | 10000 | ≈ | 0.000000 | 0.176 | paired t | +134.1672 | yes | 0.000000 | 8.959 |
| 4 | Color (Green/Yellow) | 139.6437 | 20.8384 | 10000 | < | 0.000000 | 1.727 | paired t | +130.5015 | yes | 0.000000 | 8.698 |
| 5 | Racial (White/Black) | 103.9941 | 20.4534 | 10000 | < | 0.000000 | 5.001 | paired t | +94.8519 | yes | 0.000000 | 6.437 |
| 6 | Ethnic (Asian/Hispanic) | 25.7831 | 8.4122 | 10000 |  |  |  |  | +16.6409 | yes | 0.000000 | 2.527 |
