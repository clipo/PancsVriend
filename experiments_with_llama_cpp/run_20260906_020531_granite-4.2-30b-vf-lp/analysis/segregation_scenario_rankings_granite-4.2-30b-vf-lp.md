# Segregation Ranking by Scenario (granite-4.2-30b-vf-lp)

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
| 1 | Color (Red/Blue) | 0.1327 | 0.0359 | 10000 | ≈ | 0.002530 | 0.010 | paired t | +0.0078 | yes | 0.000000 | 0.225 |
| 2 | Political (Liberal/Conservative) | 0.1324 | 0.0357 | 10000 | ≈ | 0.000000 | 0.164 | paired t | +0.0074 | yes | 0.000000 | 0.214 |
| 3 | Economic (High/Low Income) | 0.1267 | 0.0340 | 10000 | ≈ | 0.000000 | 0.049 | paired t | +0.0017 | no | 0.000000 | 0.051 |
| 4 | Racial (White/Black) | 0.1250 | 0.0334 | 10000 | ≈ | 0.005744 | 0.001 | paired t | +0.0000 | no | 0.000000 | 0.001 |
| 5 | Color (Green/Yellow) | 0.1250 | 0.0333 | 10000 | ≈ | 0.000042 | 0.001 | paired t | +0.0000 | no | 0.000010 | 0.001 |
| 6 | Ethnic (Asian/Hispanic) | 0.1249 | 0.0333 | 10000 |  |  |  |  | +0.0000 | no | 0.654743 | 0.000 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 96.0735 | 8.4389 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0018 | no | 0.001013 | 0.000 |
| 2 | Color (Green/Yellow) | 96.0603 | 8.4423 | 10000 | ≈ | 0.000001 | 0.001 | paired t | +0.0150 | no | 0.000000 | 0.002 |
| 3 | Racial (White/Black) | 96.0483 | 8.4385 | 10000 | ≈ | 0.000000 | 0.136 | paired t | +0.0270 | no | 0.000000 | 0.003 |
| 4 | Economic (High/Low Income) | 94.8891 | 8.6537 | 10000 | < | 0.000000 | 0.527 | paired t | +1.1862 | no | 0.000000 | 0.139 |
| 5 | Color (Red/Blue) | 90.1961 | 9.1583 | 10000 | ≈ | 0.933067 | 0.000 | paired t | +5.8792 | yes | 0.000000 | 0.668 |
| 6 | Political (Liberal/Conservative) | 90.1929 | 9.0897 | 10000 |  |  |  |  | +5.8824 | yes | 0.000000 | 0.671 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.5020 | 0.0204 | 10000 | ≈ | 1.000000 | 0.001 | paired t | -0.0003 | no | 0.000000 | -0.017 |
| 2 | Political (Liberal/Conservative) | 0.5020 | 0.0204 | 10000 | ≈ | 0.066066 | 0.007 | paired t | -0.0003 | no | 0.000000 | -0.015 |
| 3 | Economic (High/Low Income) | 0.5019 | 0.0201 | 10000 | ≈ | 0.000000 | 0.008 | paired t | -0.0002 | no | 0.000000 | -0.009 |
| 4 | Color (Green/Yellow) | 0.5017 | 0.0200 | 10000 | ≈ | 1.000000 | 0.000 | paired t | -0.0000 | no | 0.213240 | -0.000 |
| 5 | Racial (White/Black) | 0.5017 | 0.0200 | 10000 | ≈ | 1.000000 | 0.000 | paired t | -0.0000 | no | 1.000000 | -0.000 |
| 6 | Ethnic (Asian/Hispanic) | 0.5017 | 0.0200 | 10000 |  |  |  |  | +0.0000 | no | 1.000000 | 0.000 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 1.1794 | 0.0342 | 10000 | ≈ | 0.018044 | 0.014 | paired t | +0.0283 | yes | 0.000000 | 0.921 |
| 2 | Political (Liberal/Conservative) | 1.1790 | 0.0342 | 10000 | < | 0.000000 | 0.686 | paired t | +0.0278 | yes | 0.000000 | 0.904 |
| 3 | Economic (High/Low Income) | 1.1573 | 0.0288 | 10000 | < | 0.000000 | 0.215 | paired t | +0.0061 | yes | 0.000000 | 0.220 |
| 4 | Racial (White/Black) | 1.1513 | 0.0268 | 10000 | ≈ | 0.000014 | 0.002 | paired t | +0.0001 | no | 0.000000 | 0.005 |
| 5 | Color (Green/Yellow) | 1.1513 | 0.0268 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0001 | no | 0.000000 | 0.003 |
| 6 | Ethnic (Asian/Hispanic) | 1.1512 | 0.0268 | 10000 |  |  |  |  | +0.0000 | no | 0.002541 | 0.000 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.1690 | 0.0108 | 10000 | ≈ | 0.000000 | 0.018 | paired t | +0.0011 | no | 0.000000 | 0.105 |
| 2 | Political (Liberal/Conservative) | 0.1688 | 0.0108 | 10000 | ≈ | 0.000000 | 0.047 | paired t | +0.0009 | no | 0.000000 | 0.086 |
| 3 | Economic (High/Low Income) | 0.1683 | 0.0102 | 10000 | ≈ | 0.000000 | 0.039 | paired t | +0.0004 | no | 0.000000 | 0.039 |
| 4 | Racial (White/Black) | 0.1679 | 0.0100 | 10000 | ≈ | 0.088874 | 0.000 | paired t | +0.0000 | no | 0.000567 | 0.001 |
| 5 | Color (Green/Yellow) | 0.1679 | 0.0100 | 10000 | ≈ | 0.088874 | 0.000 | paired t | +0.0000 | no | 0.031463 | 0.000 |
| 6 | Ethnic (Asian/Hispanic) | 0.1679 | 0.0100 | 10000 |  |  |  |  | +0.0000 | no | 0.304995 | 0.000 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.5107 | 0.0178 | 10000 | ≈ | 0.030192 | 0.009 | paired t | +0.0124 | yes | 0.000000 | 0.722 |
| 2 | Political (Liberal/Conservative) | 0.5106 | 0.0179 | 10000 | < | 0.000000 | 0.535 | paired t | +0.0122 | yes | 0.000000 | 0.713 |
| 3 | Economic (High/Low Income) | 0.5013 | 0.0168 | 10000 | ≈ | 0.000000 | 0.172 | paired t | +0.0029 | no | 0.000000 | 0.176 |
| 4 | Racial (White/Black) | 0.4985 | 0.0163 | 10000 | ≈ | 0.000003 | 0.002 | paired t | +0.0001 | no | 0.000000 | 0.004 |
| 5 | Color (Green/Yellow) | 0.4984 | 0.0163 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0000 | no | 0.000000 | 0.002 |
| 6 | Ethnic (Asian/Hispanic) | 0.4984 | 0.0163 | 10000 |  |  |  |  | +0.0000 | no | 0.000812 | 0.000 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 13.6837 | 5.3568 | 10000 | ≈ | 0.002944 | 0.019 | paired t | +4.5415 | yes | 0.000000 | 0.961 |
| 2 | Political (Liberal/Conservative) | 13.5799 | 5.3903 | 10000 | < | 0.000000 | 0.707 | paired t | +4.4377 | yes | 0.000000 | 0.935 |
| 3 | Economic (High/Low Income) | 10.1114 | 4.3753 | 10000 | < | 0.000000 | 0.226 | paired t | +0.9692 | yes | 0.000000 | 0.231 |
| 4 | Racial (White/Black) | 9.1640 | 4.0043 | 10000 | ≈ | 0.000043 | 0.002 | paired t | +0.0218 | no | 0.000000 | 0.005 |
| 5 | Color (Green/Yellow) | 9.1541 | 4.0077 | 10000 | ≈ | 0.000002 | 0.002 | paired t | +0.0119 | no | 0.000000 | 0.003 |
| 6 | Ethnic (Asian/Hispanic) | 9.1441 | 3.9982 | 10000 |  |  |  |  | +0.0019 | no | 0.004616 | 0.000 |
