# Segregation Ranking by Scenario (llama-3.3-70b-vf-lp)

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
| 1 | Color (Red/Blue) | 0.3423 | 0.0855 | 10000 | < | 0.000000 | 0.190 | paired t | +0.2173 | yes | 0.000000 | 3.348 |
| 2 | Political (Liberal/Conservative) | 0.3263 | 0.0825 | 10000 | < | 0.000000 | 0.327 | paired t | +0.2013 | yes | 0.000000 | 3.199 |
| 3 | Economic (High/Low Income) | 0.2998 | 0.0794 | 10000 | < | 0.000000 | 1.884 | paired t | +0.1748 | yes | 0.000000 | 2.870 |
| 4 | Color (Green/Yellow) | 0.1757 | 0.0486 | 10000 | < | 0.000000 | 0.871 | paired t | +0.0508 | yes | 0.000000 | 1.219 |
| 5 | Racial (White/Black) | 0.1381 | 0.0370 | 10000 | ≈ | 0.000000 | 0.131 | paired t | +0.0132 | yes | 0.000000 | 0.373 |
| 6 | Ethnic (Asian/Hispanic) | 0.1333 | 0.0358 | 10000 |  |  |  |  | +0.0084 | yes | 0.000000 | 0.243 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 89.2540 | 9.1030 | 10000 | < | 0.000000 | 0.467 | paired t | +6.8213 | yes | 0.000000 | 0.777 |
| 2 | Racial (White/Black) | 84.9799 | 9.2179 | 10000 | < | 0.000000 | 1.883 | paired t | +11.0954 | yes | 0.000000 | 1.256 |
| 3 | Color (Green/Yellow) | 66.4513 | 10.4256 | 10000 | < | 0.000000 | 4.309 | paired t | +29.6240 | yes | 0.000000 | 3.123 |
| 4 | Economic (High/Low Income) | 29.5113 | 6.1856 | 10000 | < | 0.000000 | 1.760 | paired t | +66.5640 | yes | 0.000000 | 8.996 |
| 5 | Political (Liberal/Conservative) | 19.9172 | 4.6016 | 10000 | < | 0.000000 | 0.756 | paired t | +76.1581 | yes | 0.000000 | 11.204 |
| 6 | Color (Red/Blue) | 16.6850 | 3.9201 | 10000 |  |  |  |  | +79.3903 | yes | 0.000000 | 12.065 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 0.5019 | 0.0203 | 10000 | ≈ | 0.000000 | 0.019 | paired t | -0.0002 | no | 0.000146 | -0.012 |
| 2 | Racial (White/Black) | 0.5015 | 0.0206 | 10000 | < | 0.000000 | 0.724 | paired t | +0.0001 | no | 0.073064 | 0.007 |
| 3 | Color (Green/Yellow) | 0.4848 | 0.0254 | 10000 | < | 0.000000 | 3.628 | paired t | +0.0169 | yes | 0.000000 | 0.739 |
| 4 | Economic (High/Low Income) | 0.3638 | 0.0398 | 10000 | < | 0.000000 | 1.025 | paired t | +0.1378 | yes | 0.000000 | 4.382 |
| 5 | Political (Liberal/Conservative) | 0.3235 | 0.0389 | 10000 | < | 0.000000 | 0.498 | paired t | +0.1781 | yes | 0.000000 | 5.766 |
| 6 | Color (Red/Blue) | 0.3043 | 0.0384 | 10000 |  |  |  |  | +0.1974 | yes | 0.000000 | 6.454 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 2.0480 | 0.2211 | 10000 | < | 0.000000 | 0.402 | paired t | +0.8969 | yes | 0.000000 | 5.695 |
| 2 | Political (Liberal/Conservative) | 1.9624 | 0.2042 | 10000 | < | 0.000000 | 0.806 | paired t | +0.8113 | yes | 0.000000 | 5.570 |
| 3 | Economic (High/Low Income) | 1.8055 | 0.1845 | 10000 | < | 0.000000 | 3.446 | paired t | +0.6543 | yes | 0.000000 | 4.962 |
| 4 | Color (Green/Yellow) | 1.3229 | 0.0719 | 10000 | < | 0.000000 | 2.126 | paired t | +0.1717 | yes | 0.000000 | 3.164 |
| 5 | Racial (White/Black) | 1.2008 | 0.0377 | 10000 | < | 0.000000 | 0.518 | paired t | +0.0497 | yes | 0.000000 | 1.520 |
| 6 | Ethnic (Asian/Hispanic) | 1.1822 | 0.0342 | 10000 |  |  |  |  | +0.0310 | yes | 0.000000 | 1.009 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.3175 | 0.0223 | 10000 | < | 0.000000 | 0.522 | paired t | +0.1496 | yes | 0.000000 | 8.641 |
| 2 | Political (Liberal/Conservative) | 0.3057 | 0.0230 | 10000 | < | 0.000000 | 0.965 | paired t | +0.1378 | yes | 0.000000 | 7.777 |
| 3 | Economic (High/Low Income) | 0.2828 | 0.0245 | 10000 | < | 0.000000 | 4.422 | paired t | +0.1149 | yes | 0.000000 | 6.127 |
| 4 | Color (Green/Yellow) | 0.1895 | 0.0170 | 10000 | < | 0.000000 | 1.467 | paired t | +0.0216 | yes | 0.000000 | 1.548 |
| 5 | Ethnic (Asian/Hispanic) | 0.1686 | 0.0108 | 10000 | ≈ | 0.648325 | 0.001 | paired t | +0.0007 | no | 0.000000 | 0.068 |
| 6 | Racial (White/Black) | 0.1686 | 0.0112 | 10000 |  |  |  |  | +0.0007 | no | 0.000000 | 0.065 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.7961 | 0.0255 | 10000 | < | 0.000000 | 0.585 | paired t | +0.2977 | yes | 0.000000 | 13.896 |
| 2 | Political (Liberal/Conservative) | 0.7808 | 0.0266 | 10000 | < | 0.000000 | 1.366 | paired t | +0.2824 | yes | 0.000000 | 12.801 |
| 3 | Economic (High/Low Income) | 0.7417 | 0.0305 | 10000 | < | 0.000000 | 5.897 | paired t | +0.2433 | yes | 0.000000 | 9.947 |
| 4 | Color (Green/Yellow) | 0.5751 | 0.0258 | 10000 | < | 0.000000 | 2.526 | paired t | +0.0767 | yes | 0.000000 | 3.551 |
| 5 | Racial (White/Black) | 0.5187 | 0.0182 | 10000 | < | 0.000000 | 0.389 | paired t | +0.0203 | yes | 0.000000 | 1.176 |
| 6 | Ethnic (Asian/Hispanic) | 0.5117 | 0.0178 | 10000 |  |  |  |  | +0.0133 | yes | 0.000000 | 0.780 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 138.6879 | 20.0624 | 10000 | < | 0.000000 | 0.510 | paired t | +129.5457 | yes | 0.000000 | 8.956 |
| 2 | Political (Liberal/Conservative) | 128.4089 | 20.2219 | 10000 | < | 0.000000 | 1.087 | paired t | +119.2667 | yes | 0.000000 | 8.183 |
| 3 | Economic (High/Low Income) | 106.3311 | 20.3899 | 10000 | < | 0.000000 | 4.263 | paired t | +97.1889 | yes | 0.000000 | 6.615 |
| 4 | Color (Green/Yellow) | 36.3197 | 11.1172 | 10000 | < | 0.000000 | 2.156 | paired t | +27.1775 | yes | 0.000000 | 3.253 |
| 5 | Racial (White/Black) | 17.1114 | 5.9275 | 10000 | < | 0.000000 | 0.534 | paired t | +7.9692 | yes | 0.000000 | 1.576 |
| 6 | Ethnic (Asian/Hispanic) | 14.0982 | 5.3515 | 10000 |  |  |  |  | +4.9560 | yes | 0.000000 | 1.049 |
