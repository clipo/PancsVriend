# Segregation Ranking by Scenario (phi-4-14b-vf-lp)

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
| 1 | Color (Red/Blue) | 0.1317 | 0.0356 | 10000 | ≈ | 0.000000 | 0.074 | paired t | +0.0068 | yes | 0.000000 | 0.196 |
| 2 | Political (Liberal/Conservative) | 0.1291 | 0.0347 | 10000 | ≈ | 0.000000 | 0.059 | paired t | +0.0041 | no | 0.000000 | 0.122 |
| 3 | Color (Green/Yellow) | 0.1271 | 0.0341 | 10000 | ≈ | 0.000000 | 0.062 | paired t | +0.0021 | no | 0.000000 | 0.063 |
| 4 | Racial (White/Black) | 0.1250 | 0.0333 | 10000 | ≈ | 0.070439 | 0.000 | paired t | +0.0000 | no | 0.000000 | 0.001 |
| 5 | Economic (High/Low Income) | 0.1250 | 0.0333 | 10000 | ≈ | 0.000006 | 0.001 | paired t | +0.0000 | no | 0.000004 | 0.001 |
| 6 | Ethnic (Asian/Hispanic) | 0.1249 | 0.0333 | 10000 |  |  |  |  | +0.0000 | no | 0.317335 | 0.000 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 96.0750 | 8.4395 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0003 | no | 0.179726 | 0.000 |
| 2 | Economic (High/Low Income) | 96.0595 | 8.4406 | 10000 | ≈ | 0.000000 | 0.001 | paired t | +0.0158 | no | 0.000000 | 0.002 |
| 3 | Racial (White/Black) | 96.0494 | 8.4424 | 10000 | ≈ | 0.000000 | 0.154 | paired t | +0.0259 | no | 0.000000 | 0.003 |
| 4 | Color (Green/Yellow) | 94.7291 | 8.7110 | 10000 | < | 0.000000 | 0.203 | paired t | +1.3462 | no | 0.000000 | 0.157 |
| 5 | Political (Liberal/Conservative) | 92.9546 | 8.7953 | 10000 | < | 0.000000 | 0.218 | paired t | +3.1207 | yes | 0.000000 | 0.362 |
| 6 | Color (Red/Blue) | 91.0063 | 9.0429 | 10000 |  |  |  |  | +5.0690 | yes | 0.000000 | 0.580 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.5021 | 0.0202 | 10000 | ≈ | 0.496750 | 0.005 | paired t | -0.0004 | no | 0.000000 | -0.019 |
| 2 | Color (Red/Blue) | 0.5020 | 0.0203 | 10000 | ≈ | 0.773973 | 0.002 | paired t | -0.0003 | no | 0.000000 | -0.014 |
| 3 | Color (Green/Yellow) | 0.5019 | 0.0201 | 10000 | ≈ | 0.000000 | 0.012 | paired t | -0.0002 | no | 0.000000 | -0.012 |
| 4 | Racial (White/Black) | 0.5017 | 0.0200 | 10000 | ≈ | 0.906197 | 0.000 | paired t | -0.0000 | no | 0.504199 | -0.000 |
| 5 | Economic (High/Low Income) | 0.5017 | 0.0200 | 10000 | ≈ | 0.496750 | 0.000 | paired t | -0.0000 | no | 0.504199 | -0.000 |
| 6 | Ethnic (Asian/Hispanic) | 0.5017 | 0.0200 | 10000 |  |  |  |  | +0.0000 | no | 0.504199 | 0.000 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 1.1756 | 0.0332 | 10000 | < | 0.000000 | 0.288 | paired t | +0.0245 | yes | 0.000000 | 0.811 |
| 2 | Political (Liberal/Conservative) | 1.1664 | 0.0307 | 10000 | < | 0.000000 | 0.265 | paired t | +0.0152 | yes | 0.000000 | 0.529 |
| 3 | Color (Green/Yellow) | 1.1585 | 0.0293 | 10000 | < | 0.000000 | 0.255 | paired t | +0.0073 | yes | 0.000000 | 0.260 |
| 4 | Racial (White/Black) | 1.1513 | 0.0268 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0001 | no | 0.000000 | 0.005 |
| 5 | Economic (High/Low Income) | 1.1513 | 0.0268 | 10000 | ≈ | 0.000000 | 0.003 | paired t | +0.0001 | no | 0.000000 | 0.003 |
| 6 | Ethnic (Asian/Hispanic) | 1.1512 | 0.0267 | 10000 |  |  |  |  | +0.0000 | no | 0.165529 | 0.000 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.1688 | 0.0107 | 10000 | ≈ | 0.000000 | 0.022 | paired t | +0.0009 | no | 0.000000 | 0.088 |
| 2 | Political (Liberal/Conservative) | 0.1686 | 0.0105 | 10000 | ≈ | 0.000177 | 0.009 | paired t | +0.0007 | no | 0.000000 | 0.066 |
| 3 | Color (Green/Yellow) | 0.1685 | 0.0103 | 10000 | ≈ | 0.000000 | 0.056 | paired t | +0.0006 | no | 0.000000 | 0.058 |
| 4 | Racial (White/Black) | 0.1679 | 0.0100 | 10000 | ≈ | 0.000109 | 0.001 | paired t | +0.0000 | no | 0.000000 | 0.001 |
| 5 | Economic (High/Low Income) | 0.1679 | 0.0100 | 10000 | ≈ | 0.000006 | 0.001 | paired t | +0.0000 | no | 0.000002 | 0.001 |
| 6 | Ethnic (Asian/Hispanic) | 0.1679 | 0.0100 | 10000 |  |  |  |  | +0.0000 | no | 0.175497 | 0.000 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 0.5090 | 0.0177 | 10000 | < | 0.000000 | 0.218 | paired t | +0.0107 | yes | 0.000000 | 0.627 |
| 2 | Political (Liberal/Conservative) | 0.5053 | 0.0172 | 10000 | ≈ | 0.000000 | 0.194 | paired t | +0.0069 | yes | 0.000000 | 0.410 |
| 3 | Color (Green/Yellow) | 0.5019 | 0.0171 | 10000 | < | 0.000000 | 0.208 | paired t | +0.0035 | yes | 0.000000 | 0.212 |
| 4 | Racial (White/Black) | 0.4985 | 0.0163 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0001 | no | 0.000000 | 0.004 |
| 5 | Economic (High/Low Income) | 0.4984 | 0.0163 | 10000 | ≈ | 0.000000 | 0.002 | paired t | +0.0000 | no | 0.000000 | 0.002 |
| 6 | Ethnic (Asian/Hispanic) | 0.4984 | 0.0163 | 10000 |  |  |  |  | +0.0000 | no | 0.158422 | 0.000 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Color (Red/Blue) | 13.0641 | 5.1755 | 10000 | < | 0.000000 | 0.299 | paired t | +3.9219 | yes | 0.000000 | 0.848 |
| 2 | Political (Liberal/Conservative) | 11.5780 | 4.7463 | 10000 | < | 0.000000 | 0.278 | paired t | +2.4358 | yes | 0.000000 | 0.555 |
| 3 | Color (Green/Yellow) | 10.2971 | 4.4711 | 10000 | < | 0.000000 | 0.266 | paired t | +1.1549 | yes | 0.000000 | 0.272 |
| 4 | Racial (White/Black) | 9.1664 | 4.0051 | 10000 | ≈ | 0.000001 | 0.002 | paired t | +0.0242 | no | 0.000000 | 0.006 |
| 5 | Economic (High/Low Income) | 9.1566 | 4.0033 | 10000 | ≈ | 0.000000 | 0.004 | paired t | +0.0144 | no | 0.000000 | 0.004 |
| 6 | Ethnic (Asian/Hispanic) | 9.1425 | 3.9974 | 10000 |  |  |  |  | +0.0003 | no | 0.317335 | 0.000 |
