# Segregation Ranking by Scenario (olmo-2-32b-vf-lp)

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
| 1 | Color (Green/Yellow) | 0.7377 | 0.0722 | 10000 | ≈ | 0.011506 | 0.035 | paired t | +0.6128 | yes | 0.000000 | 10.897 |
| 2 | Political (Liberal/Conservative) | 0.7350 | 0.0823 | 10000 | < | 0.000000 | 0.227 | paired t | +0.6100 | yes | 0.000000 | 9.717 |
| 3 | Color (Red/Blue) | 0.7184 | 0.0627 | 10000 | < | 0.000000 | 1.465 | paired t | +0.5934 | yes | 0.000000 | 11.817 |
| 4 | Ethnic (Asian/Hispanic) | 0.6006 | 0.0948 | 10000 | < | 0.000000 | 0.319 | paired t | +0.4757 | yes | 0.000000 | 6.694 |
| 5 | Racial (White/Black) | 0.5710 | 0.0907 | 10000 | < | 0.000000 | 1.294 | paired t | +0.4461 | yes | 0.000000 | 6.529 |
| 6 | Economic (High/Low Income) | 0.4583 | 0.0833 | 10000 |  |  |  |  | +0.3334 | yes | 0.000000 | 5.255 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Economic (High/Low Income) | 37.5544 | 6.2362 | 10000 | < | 0.000000 | 3.636 | paired t | +58.5209 | yes | 0.000000 | 7.887 |
| 2 | Racial (White/Black) | 17.9342 | 4.3991 | 10000 | < | 0.000000 | 0.544 | paired t | +78.1411 | yes | 0.000000 | 11.611 |
| 3 | Color (Red/Blue) | 15.5707 | 4.2885 | 10000 | < | 0.000000 | 0.423 | paired t | +80.5046 | yes | 0.000000 | 12.026 |
| 4 | Ethnic (Asian/Hispanic) | 13.8563 | 3.8015 | 10000 | < | 0.000000 | 1.435 | paired t | +82.2190 | yes | 0.000000 | 12.562 |
| 5 | Color (Green/Yellow) | 8.9443 | 2.9952 | 10000 | < | 0.000000 | 1.364 | paired t | +87.1310 | yes | 0.000000 | 13.760 |
| 6 | Political (Liberal/Conservative) | 5.5108 | 1.9244 | 10000 |  |  |  |  | +90.5645 | yes | 0.000000 | 14.796 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Economic (High/Low Income) | 0.2883 | 0.0345 | 10000 | < | 0.000000 | 1.839 | paired t | +0.2134 | yes | 0.000000 | 7.575 |
| 2 | Racial (White/Black) | 0.2227 | 0.0368 | 10000 | < | 0.000000 | 0.879 | paired t | +0.2790 | yes | 0.000000 | 9.419 |
| 3 | Ethnic (Asian/Hispanic) | 0.1910 | 0.0353 | 10000 | < | 0.000000 | 3.464 | paired t | +0.3107 | yes | 0.000000 | 10.829 |
| 4 | Color (Red/Blue) | 0.0859 | 0.0244 | 10000 | < | 0.000000 | 1.644 | paired t | +0.4158 | yes | 0.000000 | 18.675 |
| 5 | Color (Green/Yellow) | 0.0503 | 0.0185 | 10000 | < | 0.000000 | 0.430 | paired t | +0.4514 | yes | 0.000000 | 23.454 |
| 6 | Political (Liberal/Conservative) | 0.0427 | 0.0168 | 10000 |  |  |  |  | +0.4590 | yes | 0.000000 | 24.892 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 4.7258 | 0.8155 | 10000 | ≈ | 0.000000 | 0.185 | paired t | +3.5747 | yes | 0.000000 | 6.195 |
| 2 | Color (Green/Yellow) | 4.5803 | 0.7534 | 10000 | < | 0.000000 | 1.374 | paired t | +3.4291 | yes | 0.000000 | 6.432 |
| 3 | Color (Red/Blue) | 3.6482 | 0.5935 | 10000 | < | 0.000000 | 1.141 | paired t | +2.4970 | yes | 0.000000 | 5.944 |
| 4 | Ethnic (Asian/Hispanic) | 3.0158 | 0.5123 | 10000 | < | 0.000000 | 1.003 | paired t | +1.8646 | yes | 0.000000 | 5.140 |
| 5 | Racial (White/Black) | 2.5637 | 0.3797 | 10000 | < | 0.000000 | 2.546 | paired t | +1.4125 | yes | 0.000000 | 5.248 |
| 6 | Economic (High/Low Income) | 1.8206 | 0.1621 | 10000 |  |  |  |  | +0.6694 | yes | 0.000000 | 5.763 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.4663 | 0.0104 | 10000 | < | 0.000000 | 0.211 | paired t | +0.2984 | yes | 0.000000 | 29.165 |
| 2 | Color (Green/Yellow) | 0.4641 | 0.0108 | 10000 | < | 0.000000 | 1.613 | paired t | +0.2962 | yes | 0.000000 | 28.394 |
| 3 | Color (Red/Blue) | 0.4441 | 0.0138 | 10000 | < | 0.000000 | 3.039 | paired t | +0.2762 | yes | 0.000000 | 22.907 |
| 4 | Ethnic (Asian/Hispanic) | 0.3916 | 0.0201 | 10000 | < | 0.000000 | 0.852 | paired t | +0.2237 | yes | 0.000000 | 14.066 |
| 5 | Racial (White/Black) | 0.3740 | 0.0213 | 10000 | < | 0.000000 | 2.262 | paired t | +0.2061 | yes | 0.000000 | 12.404 |
| 6 | Economic (High/Low Income) | 0.3263 | 0.0209 | 10000 |  |  |  |  | +0.1584 | yes | 0.000000 | 9.647 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.9654 | 0.0121 | 10000 | < | 0.000000 | 0.710 | paired t | +0.4670 | yes | 0.000000 | 32.527 |
| 2 | Color (Green/Yellow) | 0.9556 | 0.0155 | 10000 | < | 0.000000 | 1.780 | paired t | +0.4572 | yes | 0.000000 | 28.735 |
| 3 | Color (Red/Blue) | 0.9223 | 0.0214 | 10000 | < | 0.000000 | 2.600 | paired t | +0.4239 | yes | 0.000000 | 22.270 |
| 4 | Ethnic (Asian/Hispanic) | 0.8619 | 0.0249 | 10000 | < | 0.000000 | 1.291 | paired t | +0.3635 | yes | 0.000000 | 17.271 |
| 5 | Racial (White/Black) | 0.8279 | 0.0276 | 10000 | < | 0.000000 | 2.847 | paired t | +0.3296 | yes | 0.000000 | 14.518 |
| 6 | Economic (High/Low Income) | 0.7478 | 0.0287 | 10000 |  |  |  |  | +0.2494 | yes | 0.000000 | 10.691 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 278.9128 | 12.8145 | 10000 | < | 0.000000 | 0.633 | paired t | +269.7706 | yes | 0.000000 | 28.421 |
| 2 | Color (Green/Yellow) | 269.8110 | 15.7941 | 10000 | < | 0.000000 | 1.743 | paired t | +260.6688 | yes | 0.000000 | 22.627 |
| 3 | Color (Red/Blue) | 238.4396 | 19.9602 | 10000 | < | 0.000000 | 1.989 | paired t | +229.2974 | yes | 0.000000 | 15.930 |
| 4 | Ethnic (Asian/Hispanic) | 197.5521 | 21.1420 | 10000 | < | 0.000000 | 1.236 | paired t | +188.4099 | yes | 0.000000 | 12.384 |
| 5 | Racial (White/Black) | 170.9872 | 21.8381 | 10000 | < | 0.000000 | 3.103 | paired t | +161.8450 | yes | 0.000000 | 10.310 |
| 6 | Economic (High/Low Income) | 107.5280 | 18.9609 | 10000 |  |  |  |  | +98.3858 | yes | 0.000000 | 7.180 |
