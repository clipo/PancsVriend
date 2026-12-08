# Segregation Ranking by Scenario (mistral-small-4-119b-vf-lp)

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
| 1 | Political (Liberal/Conservative) | 0.1294 | 0.0348 | 10000 | ≈ | 0.000000 | 0.096 | paired t | +0.0044 | no | 0.000000 | 0.130 |
| 2 | Economic (High/Low Income) | 0.1261 | 0.0337 | 10000 | ≈ | 0.000000 | 0.025 | paired t | +0.0011 | no | 0.000000 | 0.034 |
| 3 | Ethnic (Asian/Hispanic) | 0.1252 | 0.0334 | 10000 | ≈ | 0.031136 | 0.002 | paired t | +0.0003 | no | 0.000000 | 0.009 |
| 4 | Color (Red/Blue) | 0.1252 | 0.0334 | 10000 | ≈ | 0.000000 | 0.007 | paired t | +0.0002 | no | 0.000000 | 0.007 |
| 5 | Color (Green/Yellow) | 0.1249 | 0.0333 | 10000 | ≈ | 0.031136 | 0.002 | paired t | +0.0000 | no | 0.317335 | 0.000 |
| 6 | Racial (White/Black) | 0.1249 | 0.0333 | 10000 |  |  |  |  | -0.0000 | no | 0.040185 | -0.001 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 96.0745 | 8.4394 | 10000 | ≈ | 0.000000 | 0.010 | paired t | +0.0008 | no | 0.020914 | 0.000 |
| 2 | Racial (White/Black) | 95.9904 | 8.4498 | 10000 | ≈ | 0.000000 | 0.008 | paired t | +0.0849 | no | 0.000000 | 0.010 |
| 3 | Color (Red/Blue) | 95.9190 | 8.4650 | 10000 | ≈ | 0.000000 | 0.006 | paired t | +0.1563 | no | 0.000000 | 0.018 |
| 4 | Ethnic (Asian/Hispanic) | 95.8674 | 8.4442 | 10000 | ≈ | 0.000000 | 0.061 | paired t | +0.2079 | no | 0.000000 | 0.025 |
| 5 | Economic (High/Low Income) | 95.3478 | 8.5374 | 10000 | < | 0.000000 | 0.278 | paired t | +0.7275 | no | 0.000000 | 0.086 |
| 6 | Political (Liberal/Conservative) | 92.9288 | 8.8448 | 10000 |  |  |  |  | +3.1465 | yes | 0.000000 | 0.364 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Racial (White/Black) | 0.5019 | 0.0199 | 10000 | ≈ | 0.000000 | 0.011 | paired t | -0.0002 | no | 0.000000 | -0.012 |
| 2 | Color (Red/Blue) | 0.5017 | 0.0200 | 10000 | ≈ | 1.000000 | 0.001 | paired t | -0.0000 | no | 0.005707 | -0.002 |
| 3 | Political (Liberal/Conservative) | 0.5017 | 0.0202 | 10000 | ≈ | 1.000000 | 0.000 | paired t | -0.0000 | no | 1.000000 | -0.000 |
| 4 | Color (Green/Yellow) | 0.5017 | 0.0200 | 10000 | ≈ | 1.000000 | 0.001 | paired t | +0.0000 | no | 1.000000 | 0.000 |
| 5 | Economic (High/Low Income) | 0.5017 | 0.0201 | 10000 | ≈ | 1.000000 | 0.001 | paired t | +0.0000 | no | 1.000000 | 0.001 |
| 6 | Ethnic (Asian/Hispanic) | 0.5017 | 0.0200 | 10000 |  |  |  |  | +0.0000 | no | 0.364884 | 0.001 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 1.1656 | 0.0307 | 10000 | < | 0.000000 | 0.384 | paired t | +0.0144 | yes | 0.000000 | 0.501 |
| 2 | Economic (High/Low Income) | 1.1544 | 0.0277 | 10000 | ≈ | 0.000000 | 0.087 | paired t | +0.0032 | no | 0.000000 | 0.118 |
| 3 | Ethnic (Asian/Hispanic) | 1.1520 | 0.0269 | 10000 | ≈ | 0.621900 | 0.001 | paired t | +0.0008 | no | 0.000000 | 0.031 |
| 4 | Color (Red/Blue) | 1.1520 | 0.0270 | 10000 | ≈ | 0.000000 | 0.023 | paired t | +0.0008 | no | 0.000000 | 0.030 |
| 5 | Racial (White/Black) | 1.1514 | 0.0268 | 10000 | ≈ | 0.000000 | 0.007 | paired t | +0.0002 | no | 0.000000 | 0.007 |
| 6 | Color (Green/Yellow) | 1.1512 | 0.0267 | 10000 |  |  |  |  | +0.0000 | no | 0.013369 | 0.000 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.1686 | 0.0105 | 10000 | ≈ | 0.000000 | 0.047 | paired t | +0.0007 | no | 0.000000 | 0.067 |
| 2 | Economic (High/Low Income) | 0.1681 | 0.0102 | 10000 | ≈ | 0.000000 | 0.014 | paired t | +0.0002 | no | 0.000000 | 0.020 |
| 3 | Color (Red/Blue) | 0.1680 | 0.0101 | 10000 | ≈ | 0.180748 | 0.001 | paired t | +0.0001 | no | 0.000000 | 0.006 |
| 4 | Ethnic (Asian/Hispanic) | 0.1679 | 0.0100 | 10000 | ≈ | 0.000000 | 0.005 | paired t | +0.0001 | no | 0.000000 | 0.005 |
| 5 | Color (Green/Yellow) | 0.1679 | 0.0100 | 10000 | ≈ | 0.000000 | 0.017 | paired t | +0.0000 | no | 0.092440 | 0.000 |
| 6 | Racial (White/Black) | 0.1677 | 0.0100 | 10000 |  |  |  |  | -0.0002 | no | 0.000000 | -0.017 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.5054 | 0.0173 | 10000 | < | 0.000000 | 0.313 | paired t | +0.0070 | yes | 0.000000 | 0.419 |
| 2 | Economic (High/Low Income) | 0.5001 | 0.0166 | 10000 | ≈ | 0.000000 | 0.079 | paired t | +0.0017 | no | 0.000000 | 0.105 |
| 3 | Ethnic (Asian/Hispanic) | 0.4988 | 0.0163 | 10000 | ≈ | 0.053339 | 0.002 | paired t | +0.0004 | no | 0.000000 | 0.026 |
| 4 | Color (Red/Blue) | 0.4988 | 0.0164 | 10000 | ≈ | 0.000000 | 0.024 | paired t | +0.0004 | no | 0.000000 | 0.024 |
| 5 | Color (Green/Yellow) | 0.4984 | 0.0163 | 10000 | ≈ | 0.000000 | 0.005 | paired t | +0.0000 | no | 0.017560 | 0.000 |
| 6 | Racial (White/Black) | 0.4983 | 0.0163 | 10000 |  |  |  |  | -0.0001 | no | 0.000000 | -0.005 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 11.4059 | 4.7549 | 10000 | < | 0.000000 | 0.400 | paired t | +2.2637 | yes | 0.000000 | 0.515 |
| 2 | Economic (High/Low Income) | 9.6187 | 4.1651 | 10000 | ≈ | 0.000000 | 0.085 | paired t | +0.4765 | no | 0.000000 | 0.117 |
| 3 | Color (Red/Blue) | 9.2696 | 4.0397 | 10000 | ≈ | 0.673843 | 0.001 | paired t | +0.1274 | no | 0.000000 | 0.032 |
| 4 | Ethnic (Asian/Hispanic) | 9.2667 | 4.0320 | 10000 | ≈ | 0.000000 | 0.016 | paired t | +0.1245 | no | 0.000000 | 0.031 |
| 5 | Racial (White/Black) | 9.2009 | 4.0207 | 10000 | ≈ | 0.000000 | 0.014 | paired t | +0.0587 | no | 0.000000 | 0.015 |
| 6 | Color (Green/Yellow) | 9.1433 | 3.9976 | 10000 |  |  |  |  | +0.0011 | no | 0.021803 | 0.000 |
