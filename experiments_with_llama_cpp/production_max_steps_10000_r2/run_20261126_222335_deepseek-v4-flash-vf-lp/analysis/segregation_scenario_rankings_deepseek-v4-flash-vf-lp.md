# Segregation Ranking by Scenario (deepseek-v4-flash-vf-lp)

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
| 1 | Political (Liberal/Conservative) | 0.4216 | 0.0974 | 10000 | < | 0.000000 | 0.502 | paired t | +0.2967 | yes | 0.000000 | 4.075 |
| 2 | Color (Red/Blue) | 0.3743 | 0.0911 | 10000 | < | 0.000000 | 0.767 | paired t | +0.2493 | yes | 0.000000 | 3.633 |
| 3 | Economic (High/Low Income) | 0.3084 | 0.0802 | 10000 | < | 0.000000 | 0.980 | paired t | +0.1835 | yes | 0.000000 | 2.988 |
| 4 | Racial (White/Black) | 0.2374 | 0.0638 | 10000 | < | 0.000000 | 1.154 | paired t | +0.1124 | yes | 0.000000 | 2.209 |
| 5 | Ethnic (Asian/Hispanic) | 0.1730 | 0.0464 | 10000 | < | 0.000000 | 0.758 | paired t | +0.0480 | yes | 0.000000 | 1.189 |
| 6 | Color (Green/Yellow) | 0.1407 | 0.0384 | 10000 |  |  |  |  | +0.0157 | yes | 0.000000 | 0.437 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 85.4725 | 9.7515 | 10000 | < | 0.000000 | 1.978 | paired t | +10.6028 | yes | 0.000000 | 1.163 |
| 2 | Ethnic (Asian/Hispanic) | 66.7816 | 9.1388 | 10000 | < | 0.000000 | 2.389 | paired t | +29.2937 | yes | 0.000000 | 3.330 |
| 3 | Racial (White/Black) | 46.6289 | 7.6706 | 10000 | < | 0.000000 | 2.246 | paired t | +49.4464 | yes | 0.000000 | 6.132 |
| 4 | Economic (High/Low Income) | 31.0576 | 6.1090 | 10000 | < | 0.000000 | 3.453 | paired t | +65.0177 | yes | 0.000000 | 8.825 |
| 5 | Color (Red/Blue) | 14.0290 | 3.3666 | 10000 | < | 0.000000 | 1.180 | paired t | +82.0463 | yes | 0.000000 | 12.770 |
| 6 | Political (Liberal/Conservative) | 10.5352 | 2.4914 | 10000 |  |  |  |  | +85.5401 | yes | 0.000000 | 13.747 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 0.4995 | 0.0214 | 10000 | < | 0.000000 | 0.591 | paired t | +0.0022 | no | 0.000000 | 0.107 |
| 2 | Ethnic (Asian/Hispanic) | 0.4864 | 0.0229 | 10000 | < | 0.000000 | 1.851 | paired t | +0.0153 | yes | 0.000000 | 0.712 |
| 3 | Racial (White/Black) | 0.4356 | 0.0313 | 10000 | < | 0.000000 | 2.417 | paired t | +0.0661 | yes | 0.000000 | 2.517 |
| 4 | Economic (High/Low Income) | 0.3501 | 0.0390 | 10000 | < | 0.000000 | 2.612 | paired t | +0.1516 | yes | 0.000000 | 4.889 |
| 5 | Color (Red/Blue) | 0.2498 | 0.0377 | 10000 | < | 0.000000 | 1.942 | paired t | +0.2518 | yes | 0.000000 | 8.346 |
| 6 | Political (Liberal/Conservative) | 0.1820 | 0.0319 | 10000 |  |  |  |  | +0.3197 | yes | 0.000000 | 12.012 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 2.4934 | 0.2989 | 10000 | < | 0.000000 | 0.992 | paired t | +1.3422 | yes | 0.000000 | 6.326 |
| 2 | Color (Red/Blue) | 2.2188 | 0.2526 | 10000 | < | 0.000000 | 1.637 | paired t | +1.0677 | yes | 0.000000 | 5.943 |
| 3 | Economic (High/Low Income) | 1.8469 | 0.1985 | 10000 | < | 0.000000 | 1.936 | paired t | +0.6957 | yes | 0.000000 | 4.912 |
| 4 | Racial (White/Black) | 1.5333 | 0.1144 | 10000 | < | 0.000000 | 2.406 | paired t | +0.3821 | yes | 0.000000 | 4.599 |
| 5 | Ethnic (Asian/Hispanic) | 1.3125 | 0.0612 | 10000 | < | 0.000000 | 2.093 | paired t | +0.1613 | yes | 0.000000 | 3.416 |
| 6 | Color (Green/Yellow) | 1.2034 | 0.0411 | 10000 |  |  |  |  | +0.0522 | yes | 0.000000 | 1.507 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.3793 | 0.0182 | 10000 | < | 0.000000 | 1.753 | paired t | +0.2114 | yes | 0.000000 | 14.405 |
| 2 | Color (Red/Blue) | 0.3444 | 0.0215 | 10000 | < | 0.000000 | 2.311 | paired t | +0.1765 | yes | 0.000000 | 10.503 |
| 3 | Economic (High/Low Income) | 0.2919 | 0.0238 | 10000 | < | 0.000000 | 2.532 | paired t | +0.1240 | yes | 0.000000 | 6.778 |
| 4 | Racial (White/Black) | 0.2352 | 0.0209 | 10000 | < | 0.000000 | 2.646 | paired t | +0.0673 | yes | 0.000000 | 4.110 |
| 5 | Ethnic (Asian/Hispanic) | 0.1871 | 0.0150 | 10000 | < | 0.000000 | 1.114 | paired t | +0.0193 | yes | 0.000000 | 1.512 |
| 6 | Color (Green/Yellow) | 0.1721 | 0.0119 | 10000 |  |  |  |  | +0.0042 | yes | 0.000000 | 0.380 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.8769 | 0.0197 | 10000 | < | 0.000000 | 2.000 | paired t | +0.3785 | yes | 0.000000 | 20.955 |
| 2 | Color (Red/Blue) | 0.8328 | 0.0243 | 10000 | < | 0.000000 | 3.024 | paired t | +0.3344 | yes | 0.000000 | 16.177 |
| 3 | Economic (High/Low Income) | 0.7494 | 0.0305 | 10000 | < | 0.000000 | 3.174 | paired t | +0.2511 | yes | 0.000000 | 10.266 |
| 4 | Racial (White/Black) | 0.6562 | 0.0282 | 10000 | < | 0.000000 | 3.607 | paired t | +0.1578 | yes | 0.000000 | 6.850 |
| 5 | Ethnic (Asian/Hispanic) | 0.5660 | 0.0214 | 10000 | < | 0.000000 | 2.063 | paired t | +0.0676 | yes | 0.000000 | 3.556 |
| 6 | Color (Green/Yellow) | 0.5233 | 0.0200 | 10000 |  |  |  |  | +0.0249 | yes | 0.000000 | 1.367 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 192.6839 | 18.3156 | 10000 | < | 0.000000 | 1.643 | paired t | +183.5417 | yes | 0.000000 | 13.846 |
| 2 | Color (Red/Blue) | 160.8963 | 20.3324 | 10000 | < | 0.000000 | 2.471 | paired t | +151.7541 | yes | 0.000000 | 10.357 |
| 3 | Economic (High/Low Income) | 110.0420 | 20.8286 | 10000 | < | 0.000000 | 2.351 | paired t | +100.8998 | yes | 0.000000 | 6.728 |
| 4 | Racial (White/Black) | 67.5840 | 14.7800 | 10000 | < | 0.000000 | 2.724 | paired t | +58.4418 | yes | 0.000000 | 5.398 |
| 5 | Ethnic (Asian/Hispanic) | 34.1461 | 9.1113 | 10000 | < | 0.000000 | 2.114 | paired t | +25.0039 | yes | 0.000000 | 3.554 |
| 6 | Color (Green/Yellow) | 17.3220 | 6.6075 | 10000 |  |  |  |  | +8.1798 | yes | 0.000000 | 1.498 |
