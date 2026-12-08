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
| 2 | Economic (High/Low Income) | 0.2181 | 0.0574 | 10000 | < | 0.000000 | 0.169 | paired t | +0.0932 | yes | 0.000000 | 1.984 |
| 3 | Political (Liberal/Conservative) | 0.2084 | 0.0575 | 10000 | < | 0.000000 | 0.157 | paired t | +0.0835 | yes | 0.000000 | 1.776 |
| 4 | Color (Red/Blue) | 0.1997 | 0.0539 | 10000 | < | 0.000000 | 1.417 | paired t | +0.0747 | yes | 0.000000 | 1.667 |
| 5 | Racial (White/Black) | 0.1346 | 0.0363 | 10000 | ≈ | 0.000000 | 0.132 | paired t | +0.0096 | yes | 0.000000 | 0.276 |
| 6 | Ethnic (Asian/Hispanic) | 0.1299 | 0.0348 | 10000 |  |  |  |  | +0.0049 | no | 0.000000 | 0.145 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 92.3644 | 8.8246 | 10000 | < | 0.000000 | 0.406 | paired t | +3.7109 | yes | 0.000000 | 0.430 |
| 2 | Racial (White/Black) | 88.7091 | 9.1706 | 10000 | < | 0.000000 | 3.441 | paired t | +7.3662 | yes | 0.000000 | 0.836 |
| 3 | Color (Red/Blue) | 57.5284 | 8.9489 | 10000 | < | 0.000000 | 0.463 | paired t | +38.5469 | yes | 0.000000 | 4.432 |
| 4 | Economic (High/Low Income) | 53.7315 | 7.3873 | 10000 | ≈ | 0.001763 | 0.033 | paired t | +42.3438 | yes | 0.000000 | 5.339 |
| 5 | Political (Liberal/Conservative) | 53.4406 | 10.1198 | 10000 | < | 0.000000 | 1.922 | paired t | +42.6347 | yes | 0.000000 | 4.576 |
| 6 | Color (Green/Yellow) | 36.0343 | 7.8471 | 10000 |  |  |  |  | +60.0410 | yes | 0.000000 | 7.368 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Racial (White/Black) | 0.5020 | 0.0205 | 10000 | ≈ | 0.277788 | 0.003 | paired t | -0.0003 | no | 0.000000 | -0.017 |
| 2 | Ethnic (Asian/Hispanic) | 0.5020 | 0.0202 | 10000 | < | 0.000000 | 1.425 | paired t | -0.0003 | no | 0.000000 | -0.014 |
| 3 | Color (Red/Blue) | 0.4681 | 0.0270 | 10000 | < | 0.000000 | 0.250 | paired t | +0.0336 | yes | 0.000000 | 1.418 |
| 4 | Political (Liberal/Conservative) | 0.4609 | 0.0306 | 10000 | < | 0.000000 | 0.333 | paired t | +0.0408 | yes | 0.000000 | 1.581 |
| 5 | Economic (High/Low Income) | 0.4513 | 0.0266 | 10000 | < | 0.000000 | 1.137 | paired t | +0.0504 | yes | 0.000000 | 2.142 |
| 6 | Color (Green/Yellow) | 0.4152 | 0.0362 | 10000 |  |  |  |  | +0.0865 | yes | 0.000000 | 2.960 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 1.6297 | 0.1388 | 10000 | < | 0.000000 | 1.475 | paired t | +0.4785 | yes | 0.000000 | 4.786 |
| 2 | Economic (High/Low Income) | 1.4595 | 0.0857 | 10000 | < | 0.000000 | 0.272 | paired t | +0.3083 | yes | 0.000000 | 4.856 |
| 3 | Political (Liberal/Conservative) | 1.4345 | 0.0975 | 10000 | < | 0.000000 | 0.353 | paired t | +0.2833 | yes | 0.000000 | 3.962 |
| 4 | Color (Red/Blue) | 1.4025 | 0.0836 | 10000 | < | 0.000000 | 3.357 | paired t | +0.2513 | yes | 0.000000 | 4.048 |
| 5 | Racial (White/Black) | 1.1869 | 0.0354 | 10000 | < | 0.000000 | 0.535 | paired t | +0.0358 | yes | 0.000000 | 1.141 |
| 6 | Ethnic (Asian/Hispanic) | 1.1692 | 0.0310 | 10000 |  |  |  |  | +0.0180 | yes | 0.000000 | 0.622 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 0.2485 | 0.0234 | 10000 | < | 0.000000 | 1.251 | paired t | +0.0806 | yes | 0.000000 | 4.471 |
| 2 | Economic (High/Low Income) | 0.2227 | 0.0173 | 10000 | < | 0.000000 | 0.548 | paired t | +0.0548 | yes | 0.000000 | 3.868 |
| 3 | Political (Liberal/Conservative) | 0.2122 | 0.0206 | 10000 | < | 0.000000 | 0.282 | paired t | +0.0443 | yes | 0.000000 | 2.734 |
| 4 | Color (Red/Blue) | 0.2067 | 0.0182 | 10000 | < | 0.000000 | 2.498 | paired t | +0.0388 | yes | 0.000000 | 2.645 |
| 5 | Racial (White/Black) | 0.1693 | 0.0109 | 10000 | ≈ | 0.000000 | 0.060 | paired t | +0.0014 | no | 0.000000 | 0.131 |
| 6 | Ethnic (Asian/Hispanic) | 0.1686 | 0.0104 | 10000 |  |  |  |  | +0.0007 | no | 0.000000 | 0.071 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 0.6907 | 0.0303 | 10000 | < | 0.000000 | 2.196 | paired t | +0.1923 | yes | 0.000000 | 7.897 |
| 2 | Economic (High/Low Income) | 0.6318 | 0.0228 | 10000 | < | 0.000000 | 0.252 | paired t | +0.1334 | yes | 0.000000 | 6.735 |
| 3 | Political (Liberal/Conservative) | 0.6252 | 0.0293 | 10000 | < | 0.000000 | 0.641 | paired t | +0.1268 | yes | 0.000000 | 5.349 |
| 4 | Color (Red/Blue) | 0.6077 | 0.0253 | 10000 | < | 0.000000 | 4.267 | paired t | +0.1093 | yes | 0.000000 | 5.139 |
| 5 | Racial (White/Black) | 0.5139 | 0.0181 | 10000 | < | 0.000000 | 0.436 | paired t | +0.0155 | yes | 0.000000 | 0.903 |
| 6 | Ethnic (Asian/Hispanic) | 0.5063 | 0.0171 | 10000 |  |  |  |  | +0.0079 | yes | 0.000000 | 0.472 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Green/Yellow) | 82.6426 | 17.9303 | 10000 | < | 0.000000 | 1.647 | paired t | +73.5004 | yes | 0.000000 | 5.658 |
| 2 | Economic (High/Low Income) | 57.8254 | 11.5074 | 10000 | < | 0.000000 | 0.289 | paired t | +48.6832 | yes | 0.000000 | 5.652 |
| 3 | Political (Liberal/Conservative) | 54.0284 | 14.6208 | 10000 | < | 0.000000 | 0.412 | paired t | +44.8862 | yes | 0.000000 | 4.188 |
| 4 | Color (Red/Blue) | 48.5092 | 12.0628 | 10000 | < | 0.000000 | 3.575 | paired t | +39.3670 | yes | 0.000000 | 4.381 |
| 5 | Racial (White/Black) | 14.8814 | 5.6090 | 10000 | < | 0.000000 | 0.547 | paired t | +5.7392 | yes | 0.000000 | 1.178 |
| 6 | Ethnic (Asian/Hispanic) | 12.0291 | 4.7847 | 10000 |  |  |  |  | +2.8869 | yes | 0.000000 | 0.655 |
