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
| 1 | Political (Liberal/Conservative) | 0.7447 | 0.0735 | 10000 | < | 0.000000 | 0.253 | paired t | +0.6197 | yes | 0.000000 | 10.861 |
| 2 | Color (Green/Yellow) | 0.7277 | 0.0596 | 10000 | < | 0.000000 | 0.143 | paired t | +0.6028 | yes | 0.000000 | 12.484 |
| 3 | Color (Red/Blue) | 0.7194 | 0.0575 | 10000 | < | 0.000000 | 0.432 | paired t | +0.5944 | yes | 0.000000 | 12.657 |
| 4 | Racial (White/Black) | 0.6934 | 0.0627 | 10000 | ≈ | 0.082052 | 0.024 | paired t | +0.5685 | yes | 0.000000 | 11.319 |
| 5 | Ethnic (Asian/Hispanic) | 0.6920 | 0.0562 | 10000 | < | 0.000000 | 3.299 | paired t | +0.5670 | yes | 0.000000 | 12.276 |
| 6 | Economic (High/Low Income) | 0.4585 | 0.0828 | 10000 |  |  |  |  | +0.3336 | yes | 0.000000 | 5.285 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Economic (High/Low Income) | 37.5630 | 6.3059 | 10000 | < | 0.000000 | 4.132 | paired t | +58.5123 | yes | 0.000000 | 7.854 |
| 2 | Color (Red/Blue) | 15.3483 | 4.2469 | 10000 | < | 0.000000 | 0.988 | paired t | +80.7270 | yes | 0.000000 | 12.084 |
| 3 | Ethnic (Asian/Hispanic) | 11.5143 | 3.4779 | 10000 | < | 0.000000 | 0.444 | paired t | +84.5610 | yes | 0.000000 | 13.101 |
| 4 | Racial (White/Black) | 10.0440 | 3.1387 | 10000 | < | 0.000000 | 0.491 | paired t | +86.0313 | yes | 0.000000 | 13.512 |
| 5 | Color (Green/Yellow) | 8.5564 | 2.9191 | 10000 | < | 0.000000 | 2.099 | paired t | +87.5189 | yes | 0.000000 | 13.860 |
| 6 | Political (Liberal/Conservative) | 3.7332 | 1.4269 | 10000 |  |  |  |  | +92.3421 | yes | 0.000000 | 15.257 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Economic (High/Low Income) | 0.2880 | 0.0347 | 10000 | < | 0.000000 | 5.108 | paired t | +0.2137 | yes | 0.000000 | 7.540 |
| 2 | Ethnic (Asian/Hispanic) | 0.1317 | 0.0258 | 10000 | < | 0.000000 | 0.885 | paired t | +0.3700 | yes | 0.000000 | 16.041 |
| 3 | Racial (White/Black) | 0.1101 | 0.0230 | 10000 | < | 0.000000 | 1.138 | paired t | +0.3916 | yes | 0.000000 | 18.164 |
| 4 | Color (Red/Blue) | 0.0836 | 0.0234 | 10000 | < | 0.000000 | 1.916 | paired t | +0.4181 | yes | 0.000000 | 19.203 |
| 5 | Color (Green/Yellow) | 0.0451 | 0.0161 | 10000 | < | 0.000000 | 1.448 | paired t | +0.4566 | yes | 0.000000 | 25.164 |
| 6 | Political (Liberal/Conservative) | 0.0243 | 0.0123 | 10000 |  |  |  |  | +0.4773 | yes | 0.000000 | 28.818 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 5.8508 | 0.7005 | 10000 | < | 0.000000 | 1.517 | paired t | +4.6996 | yes | 0.000000 | 9.480 |
| 2 | Color (Green/Yellow) | 4.7939 | 0.6924 | 10000 | < | 0.000000 | 1.103 | paired t | +3.6427 | yes | 0.000000 | 7.435 |
| 3 | Racial (White/Black) | 4.0850 | 0.5885 | 10000 | < | 0.000000 | 0.309 | paired t | +2.9338 | yes | 0.000000 | 7.043 |
| 4 | Ethnic (Asian/Hispanic) | 3.9041 | 0.5820 | 10000 | < | 0.000000 | 0.351 | paired t | +2.7529 | yes | 0.000000 | 6.682 |
| 5 | Color (Red/Blue) | 3.6978 | 0.5919 | 10000 | < | 0.000000 | 4.320 | paired t | +2.5467 | yes | 0.000000 | 6.078 |
| 6 | Economic (High/Low Income) | 1.8222 | 0.1631 | 10000 |  |  |  |  | +0.6711 | yes | 0.000000 | 5.743 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.4788 | 0.0079 | 10000 | < | 0.000000 | 1.293 | paired t | +0.3109 | yes | 0.000000 | 34.448 |
| 2 | Color (Green/Yellow) | 0.4681 | 0.0087 | 10000 | < | 0.000000 | 2.029 | paired t | +0.3002 | yes | 0.000000 | 32.057 |
| 3 | Color (Red/Blue) | 0.4458 | 0.0129 | 10000 | < | 0.000000 | 0.761 | paired t | +0.2780 | yes | 0.000000 | 24.098 |
| 4 | Racial (White/Black) | 0.4364 | 0.0119 | 10000 | < | 0.000000 | 0.777 | paired t | +0.2685 | yes | 0.000000 | 24.443 |
| 5 | Ethnic (Asian/Hispanic) | 0.4265 | 0.0136 | 10000 | < | 0.000000 | 5.621 | paired t | +0.2586 | yes | 0.000000 | 21.626 |
| 6 | Economic (High/Low Income) | 0.3266 | 0.0211 | 10000 |  |  |  |  | +0.1587 | yes | 0.000000 | 9.593 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.9804 | 0.0084 | 10000 | < | 0.000000 | 1.796 | paired t | +0.4820 | yes | 0.000000 | 37.130 |
| 2 | Color (Green/Yellow) | 0.9594 | 0.0142 | 10000 | < | 0.000000 | 1.986 | paired t | +0.4611 | yes | 0.000000 | 30.177 |
| 3 | Color (Red/Blue) | 0.9239 | 0.0209 | 10000 | < | 0.000000 | 0.498 | paired t | +0.4256 | yes | 0.000000 | 22.670 |
| 4 | Racial (White/Black) | 0.9142 | 0.0180 | 10000 | < | 0.000000 | 0.707 | paired t | +0.4158 | yes | 0.000000 | 24.223 |
| 5 | Ethnic (Asian/Hispanic) | 0.9010 | 0.0193 | 10000 | < | 0.000000 | 6.221 | paired t | +0.4026 | yes | 0.000000 | 22.527 |
| 6 | Economic (High/Low Income) | 0.7481 | 0.0289 | 10000 |  |  |  |  | +0.2497 | yes | 0.000000 | 10.636 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 295.5549 | 9.2194 | 10000 | < | 0.000000 | 1.774 | paired t | +286.4127 | yes | 0.000000 | 40.309 |
| 2 | Color (Green/Yellow) | 274.1264 | 14.3761 | 10000 | < | 0.000000 | 2.232 | paired t | +264.9842 | yes | 0.000000 | 25.114 |
| 3 | Racial (White/Black) | 240.3302 | 15.8658 | 10000 | ≈ | 0.516004 | 0.009 | paired t | +231.1880 | yes | 0.000000 | 19.983 |
| 4 | Color (Red/Blue) | 240.1751 | 19.5651 | 10000 | < | 0.000000 | 0.467 | paired t | +231.0329 | yes | 0.000000 | 16.362 |
| 5 | Ethnic (Asian/Hispanic) | 231.6249 | 16.9802 | 10000 | < | 0.000000 | 6.861 | paired t | +222.4827 | yes | 0.000000 | 18.037 |
| 6 | Economic (High/Low Income) | 107.7531 | 19.0687 | 10000 |  |  |  |  | +98.6109 | yes | 0.000000 | 7.158 |
