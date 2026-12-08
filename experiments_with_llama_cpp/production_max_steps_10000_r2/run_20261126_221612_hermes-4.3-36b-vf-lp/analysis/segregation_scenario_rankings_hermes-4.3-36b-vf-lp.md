# Segregation Ranking by Scenario (hermes-4.3-36b-vf-lp)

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
| 1 | Economic (High/Low Income) | 0.4842 | 0.1045 | 10000 | ≈ | 0.000009 | 0.052 | paired t | +0.3593 | yes | 0.000000 | 4.631 |
| 2 | Political (Liberal/Conservative) | 0.4788 | 0.1029 | 10000 | < | 0.000000 | 0.269 | paired t | +0.3538 | yes | 0.000000 | 4.626 |
| 3 | Color (Red/Blue) | 0.4515 | 0.0997 | 10000 | < | 0.000000 | 0.652 | paired t | +0.3265 | yes | 0.000000 | 4.393 |
| 4 | Color (Green/Yellow) | 0.3886 | 0.0929 | 10000 | < | 0.000000 | 1.197 | paired t | +0.2637 | yes | 0.000000 | 3.780 |
| 5 | Racial (White/Black) | 0.2869 | 0.0764 | 10000 | < | 0.000000 | 2.010 | paired t | +0.1619 | yes | 0.000000 | 2.747 |
| 6 | Ethnic (Asian/Hispanic) | 0.1618 | 0.0437 | 10000 |  |  |  |  | +0.0368 | yes | 0.000000 | 0.947 |

## clusters

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 72.8409 | 9.6428 | 10000 | < | 0.000000 | 5.267 | paired t | +23.2344 | yes | 0.000000 | 2.564 |
| 2 | Racial (White/Black) | 29.3526 | 6.5845 | 10000 | < | 0.000000 | 3.398 | paired t | +66.7227 | yes | 0.000000 | 8.815 |
| 3 | Color (Green/Yellow) | 11.9830 | 2.9850 | 10000 | < | 0.000000 | 0.712 | paired t | +84.0923 | yes | 0.000000 | 13.285 |
| 4 | Economic (High/Low Income) | 10.0013 | 2.5694 | 10000 | < | 0.000000 | 0.328 | paired t | +86.0740 | yes | 0.000000 | 13.798 |
| 5 | Color (Red/Blue) | 9.2019 | 2.3006 | 10000 | < | 0.000000 | 0.637 | paired t | +86.8734 | yes | 0.000000 | 14.045 |
| 6 | Political (Liberal/Conservative) | 7.8670 | 1.8717 | 10000 |  |  |  |  | +88.2083 | yes | 0.000000 | 14.430 |

## switch_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Ethnic (Asian/Hispanic) | 0.4922 | 0.0226 | 10000 | < | 0.000000 | 3.545 | paired t | +0.0095 | yes | 0.000000 | 0.447 |
| 2 | Racial (White/Black) | 0.3803 | 0.0385 | 10000 | < | 0.000000 | 3.812 | paired t | +0.1214 | yes | 0.000000 | 3.962 |
| 3 | Color (Green/Yellow) | 0.2365 | 0.0370 | 10000 | < | 0.000000 | 2.335 | paired t | +0.2652 | yes | 0.000000 | 8.929 |
| 4 | Color (Red/Blue) | 0.1574 | 0.0305 | 10000 | < | 0.000000 | 0.260 | paired t | +0.3443 | yes | 0.000000 | 13.346 |
| 5 | Economic (High/Low Income) | 0.1493 | 0.0314 | 10000 | < | 0.000000 | 1.266 | paired t | +0.3524 | yes | 0.000000 | 13.397 |
| 6 | Political (Liberal/Conservative) | 0.1128 | 0.0261 | 10000 |  |  |  |  | +0.3889 | yes | 0.000000 | 16.742 |

## distance

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 2.8599 | 0.3685 | 10000 | ≈ | 0.000000 | 0.069 | paired t | +1.7087 | yes | 0.000000 | 6.540 |
| 2 | Economic (High/Low Income) | 2.8326 | 0.4257 | 10000 | < | 0.000000 | 0.416 | paired t | +1.6814 | yes | 0.000000 | 5.574 |
| 3 | Color (Red/Blue) | 2.6707 | 0.3478 | 10000 | < | 0.000000 | 1.167 | paired t | +1.5195 | yes | 0.000000 | 6.161 |
| 4 | Color (Green/Yellow) | 2.3064 | 0.2723 | 10000 | < | 0.000000 | 2.413 | paired t | +1.1552 | yes | 0.000000 | 5.970 |
| 5 | Racial (White/Black) | 1.7612 | 0.1670 | 10000 | < | 0.000000 | 3.911 | paired t | +0.6101 | yes | 0.000000 | 5.100 |
| 6 | Ethnic (Asian/Hispanic) | 1.2747 | 0.0552 | 10000 |  |  |  |  | +0.1235 | yes | 0.000000 | 2.848 |

## mix_deviation

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.4158 | 0.0152 | 10000 | < | 0.000000 | 0.769 | paired t | +0.2479 | yes | 0.000000 | 19.219 |
| 2 | Economic (High/Low Income) | 0.4030 | 0.0179 | 10000 | < | 0.000000 | 0.452 | paired t | +0.2351 | yes | 0.000000 | 16.225 |
| 3 | Color (Red/Blue) | 0.3951 | 0.0173 | 10000 | < | 0.000000 | 2.191 | paired t | +0.2272 | yes | 0.000000 | 16.090 |
| 4 | Color (Green/Yellow) | 0.3530 | 0.0209 | 10000 | < | 0.000000 | 3.586 | paired t | +0.1851 | yes | 0.000000 | 11.284 |
| 5 | Racial (White/Black) | 0.2719 | 0.0242 | 10000 | < | 0.000000 | 4.598 | paired t | +0.1040 | yes | 0.000000 | 5.609 |
| 6 | Ethnic (Asian/Hispanic) | 0.1806 | 0.0142 | 10000 |  |  |  |  | +0.0127 | yes | 0.000000 | 1.035 |

## share

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 0.9177 | 0.0163 | 10000 | < | 0.000000 | 1.087 | paired t | +0.4193 | yes | 0.000000 | 25.731 |
| 2 | Economic (High/Low Income) | 0.8980 | 0.0198 | 10000 | < | 0.000000 | 0.309 | paired t | +0.3996 | yes | 0.000000 | 22.042 |
| 3 | Color (Red/Blue) | 0.8920 | 0.0189 | 10000 | < | 0.000000 | 2.304 | paired t | +0.3936 | yes | 0.000000 | 22.292 |
| 4 | Color (Green/Yellow) | 0.8431 | 0.0233 | 10000 | < | 0.000000 | 4.282 | paired t | +0.3447 | yes | 0.000000 | 17.134 |
| 5 | Racial (White/Black) | 0.7260 | 0.0309 | 10000 | < | 0.000000 | 6.522 | paired t | +0.2276 | yes | 0.000000 | 9.223 |
| 6 | Ethnic (Asian/Hispanic) | 0.5530 | 0.0214 | 10000 |  |  |  |  | +0.0546 | yes | 0.000000 | 2.874 |

## ghetto_rate

| Rank | Scenario | Mean | Std dev | Runs | vs next | Holm p vs next | d vs next | Test | Excess vs chance | Above random | Holm p vs chance | d vs random |
|---:|---|---:|---:|---:|:---:|---:|---:|---|---:|:---:|---:|---:|
| 1 | Political (Liberal/Conservative) | 225.2665 | 16.2084 | 10000 | < | 0.000000 | 0.674 | paired t | +216.1243 | yes | 0.000000 | 18.309 |
| 2 | Economic (High/Low Income) | 213.3802 | 18.9401 | 10000 | < | 0.000000 | 0.402 | paired t | +204.2380 | yes | 0.000000 | 14.921 |
| 3 | Color (Red/Blue) | 205.9593 | 17.9262 | 10000 | < | 0.000000 | 1.892 | paired t | +196.8171 | yes | 0.000000 | 15.155 |
| 4 | Color (Green/Yellow) | 170.0398 | 19.9825 | 10000 | < | 0.000000 | 3.530 | paired t | +160.8976 | yes | 0.000000 | 11.166 |
| 5 | Racial (White/Black) | 100.4070 | 19.4687 | 10000 | < | 0.000000 | 4.754 | paired t | +91.2648 | yes | 0.000000 | 6.494 |
| 6 | Ethnic (Asian/Hispanic) | 28.7867 | 8.6497 | 10000 |  |  |  |  | +19.6445 | yes | 0.000000 | 2.916 |
