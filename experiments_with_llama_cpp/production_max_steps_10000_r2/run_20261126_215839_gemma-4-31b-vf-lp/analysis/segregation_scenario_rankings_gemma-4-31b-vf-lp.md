# Segregation Ranking by Scenario (gemma-4-31b-vf-lp)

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
| 1 | Color (Green/Yellow) | 0.2557 | 0.0691 | 10000 | < | 0.000000 | 0.592 | paired t | +0.1308 | yes | 0.000000 | 2.410 |
| 2 | Economic (High/Low Income) | 0.2181 | 0.0574 | 10000 | < | 0.000000 | 0.169 | paired t | +0.0932 | yes | 0.000000 | 1.985 |
| 3 | Political (Liberal/Conservative) | 0.2084 | 0.0575 | 10000 | < | 0.000000 | 0.157 | paired t | +0.0835 | yes | 0.000000 | 1.776 |
| 4 | Color (Red/Blue) | 0.1997 | 0.0539 | 10000 | < | 0.000000 | 1.511 | paired t | +0.0747 | yes | 0.000000 | 1.667 |
| 5 | Racial (White/Black) | 0.1309 | 0.0351 | 10000 | ≈ | 0.000000 | 0.030 | paired t | +0.0060 | no | 0.000000 | 0.175 |
| 6 | Ethnic (Asian/Hispanic) | 0.1299 | 0.0348 | 10000 |  |  |  |  | +0.0049 | no | 0.000000 | 0.145 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 92.3644 | 8.8246 | 10000 | ≈ | 0.000000 | 0.132 | paired t | +3.7109 | yes | 0.000000 | 0.430 |
| 2 | Racial (White/Black) | 91.1960 | 8.8506 | 10000 | < | 0.000000 | 3.783 | paired t | +4.8793 | yes | 0.000000 | 0.564 |
| 3 | Color (Red/Blue) | 57.5284 | 8.9489 | 10000 | < | 0.000000 | 0.463 | paired t | +38.5469 | yes | 0.000000 | 4.432 |
| 4 | Economic (High/Low Income) | 53.7266 | 7.3865 | 10000 | ≈ | 0.002105 | 0.032 | paired t | +42.3487 | yes | 0.000000 | 5.340 |
| 5 | Political (Liberal/Conservative) | 53.4406 | 10.1198 | 10000 | < | 0.000000 | 1.922 | paired t | +42.6347 | yes | 0.000000 | 4.576 |
| 6 | Color (Green/Yellow) | 36.0343 | 7.8471 | 10000 |  |  |  |  | +60.0410 | yes | 0.000000 | 7.368 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 0.5020 | 0.0202 | 10000 | ≈ | 0.079634 | 0.003 | paired t | -0.0003 | no | 0.000000 | -0.014 |
| 2 | Racial (White/Black) | 0.5019 | 0.0201 | 10000 | < | 0.000000 | 1.423 | paired t | -0.0002 | no | 0.000009 | -0.011 |
| 3 | Color (Red/Blue) | 0.4681 | 0.0270 | 10000 | < | 0.000000 | 0.250 | paired t | +0.0336 | yes | 0.000000 | 1.418 |
| 4 | Political (Liberal/Conservative) | 0.4609 | 0.0306 | 10000 | < | 0.000000 | 0.333 | paired t | +0.0408 | yes | 0.000000 | 1.581 |
| 5 | Economic (High/Low Income) | 0.4513 | 0.0266 | 10000 | < | 0.000000 | 1.137 | paired t | +0.0504 | yes | 0.000000 | 2.142 |
| 6 | Color (Green/Yellow) | 0.4152 | 0.0362 | 10000 |  |  |  |  | +0.0865 | yes | 0.000000 | 2.960 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 1.6297 | 0.1388 | 10000 | < | 0.000000 | 1.474 | paired t | +0.4785 | yes | 0.000000 | 4.786 |
| 2 | Economic (High/Low Income) | 1.4596 | 0.0858 | 10000 | < | 0.000000 | 0.273 | paired t | +0.3084 | yes | 0.000000 | 4.853 |
| 3 | Political (Liberal/Conservative) | 1.4345 | 0.0975 | 10000 | < | 0.000000 | 0.353 | paired t | +0.2833 | yes | 0.000000 | 3.962 |
| 4 | Color (Red/Blue) | 1.4025 | 0.0836 | 10000 | < | 0.000000 | 3.623 | paired t | +0.2513 | yes | 0.000000 | 4.048 |
| 5 | Racial (White/Black) | 1.1734 | 0.0317 | 10000 | ≈ | 0.000000 | 0.135 | paired t | +0.0222 | yes | 0.000000 | 0.759 |
| 6 | Ethnic (Asian/Hispanic) | 1.1692 | 0.0310 | 10000 |  |  |  |  | +0.0180 | yes | 0.000000 | 0.622 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 0.2485 | 0.0234 | 10000 | < | 0.000000 | 1.252 | paired t | +0.0806 | yes | 0.000000 | 4.471 |
| 2 | Economic (High/Low Income) | 0.2227 | 0.0173 | 10000 | < | 0.000000 | 0.548 | paired t | +0.0548 | yes | 0.000000 | 3.868 |
| 3 | Political (Liberal/Conservative) | 0.2122 | 0.0206 | 10000 | < | 0.000000 | 0.282 | paired t | +0.0443 | yes | 0.000000 | 2.734 |
| 4 | Color (Red/Blue) | 0.2067 | 0.0182 | 10000 | < | 0.000000 | 2.570 | paired t | +0.0388 | yes | 0.000000 | 2.645 |
| 5 | Ethnic (Asian/Hispanic) | 0.1686 | 0.0104 | 10000 | ≈ | 0.000000 | 0.031 | paired t | +0.0007 | no | 0.000000 | 0.071 |
| 6 | Racial (White/Black) | 0.1683 | 0.0105 | 10000 |  |  |  |  | +0.0004 | no | 0.000000 | 0.040 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 0.6907 | 0.0303 | 10000 | < | 0.000000 | 2.196 | paired t | +0.1923 | yes | 0.000000 | 7.897 |
| 2 | Economic (High/Low Income) | 0.6318 | 0.0228 | 10000 | < | 0.000000 | 0.253 | paired t | +0.1334 | yes | 0.000000 | 6.735 |
| 3 | Political (Liberal/Conservative) | 0.6252 | 0.0293 | 10000 | < | 0.000000 | 0.641 | paired t | +0.1268 | yes | 0.000000 | 5.349 |
| 4 | Color (Red/Blue) | 0.6077 | 0.0253 | 10000 | < | 0.000000 | 4.633 | paired t | +0.1093 | yes | 0.000000 | 5.139 |
| 5 | Racial (White/Black) | 0.5077 | 0.0171 | 10000 | ≈ | 0.000000 | 0.083 | paired t | +0.0093 | yes | 0.000000 | 0.557 |
| 6 | Ethnic (Asian/Hispanic) | 0.5063 | 0.0171 | 10000 |  |  |  |  | +0.0079 | yes | 0.000000 | 0.472 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 82.6426 | 17.9303 | 10000 | < | 0.000000 | 1.647 | paired t | +73.5004 | yes | 0.000000 | 5.658 |
| 2 | Economic (High/Low Income) | 57.8336 | 11.5128 | 10000 | < | 0.000000 | 0.289 | paired t | +48.6914 | yes | 0.000000 | 5.650 |
| 3 | Political (Liberal/Conservative) | 54.0284 | 14.6208 | 10000 | < | 0.000000 | 0.412 | paired t | +44.8862 | yes | 0.000000 | 4.188 |
| 4 | Color (Red/Blue) | 48.5092 | 12.0628 | 10000 | < | 0.000000 | 3.893 | paired t | +39.3670 | yes | 0.000000 | 4.381 |
| 5 | Racial (White/Black) | 12.6886 | 4.8823 | 10000 | ≈ | 0.000000 | 0.136 | paired t | +3.5464 | yes | 0.000000 | 0.795 |
| 6 | Ethnic (Asian/Hispanic) | 12.0291 | 4.7847 | 10000 |  |  |  |  | +2.8869 | yes | 0.000000 | 0.655 |
