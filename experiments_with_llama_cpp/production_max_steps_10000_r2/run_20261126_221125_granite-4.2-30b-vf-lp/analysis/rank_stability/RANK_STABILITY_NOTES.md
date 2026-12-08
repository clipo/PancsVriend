# Rank stability — granite-4.2-30b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/production_max_steps_10000_r2/run_20261126_221125_granite-4.2-30b-vf-lp/experiments, n=[10000])
- ruler: None
- ruler rng_scheme: exact
- decision metric(s): **dissimilarity_index** — only these trigger a top-up
- ties: a pair is `≈` (FLOOR-TIE, never priced) when the DI gap is below one agent's move (1/160), or for the other metrics |Cohen's d| < 0.2 (gap / pooled SD of the two scenarios' finals); with --tie-rule floor: |gap| < 0.01 DI
- chance level on this board (20x20, 160+160; 20000 random allocations): DI 0.1254 (SD 0.033); DI not above random (no segregation): ethnic, green, income, race
- rule: above random = paired t of final vs the run's own initial grid, Holm over the model's scenarios, p < 0.01, AND mean change >= one agent's move (1/160); the other metrics use the same rule with their own chance mean and SD, polarity-aware

Every chain reads MOST segregated first (clusters and switch_rate are sign-corrected: fewer clusters / lower switch rate = more segregated).

Legend: `>` certified · `?>` fixable (GPU top-up resolves) · `n>` needs more RUNS, not sampling (ruler already fine, gap under-measured) · `~` unresolved · `=` exact tie · `≈` below the practical-significance floor · `°` at the chance level (no more segregated than a random grid; marked as a tie)

## dissimilarity_index  **(DECISION METRIC)**

```
baseline ≈ politics ≈ income° ≈ green° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 5}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.1327 | 0.000359 | +0.007307 | 0.225 | 0 |  |
| politics | 0.1324 | 0.000357 | +0.006935 | 0.214 | 0 |  |
| income | 0.1267 | 0.00034 | +0.001233 | 0.0507 | 1.41e-308 | ° |
| green | 0.125 | 0.000333 | -0.0004503 | 0.000675 | 1.44e-05 | ° |
| race | 0.1249 | 0.000333 | -0.0004691 | 0.000113 | 0.218 | ° |
| ethnic | 0.1249 | 0.000333 | -0.0004722 | 1.88e-05 | 0.655 | ° |

## clusters

```
politics ≈ baseline > income° ≈ green° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 90.19 | 0.0909 | +5.928 | 0.671 | 0 |  |
| baseline | 90.2 | 0.0916 | +5.925 | 0.668 | 0 |  |
| income | 94.89 | 0.0865 | +1.232 | 0.139 | 0 | ° |
| green | 96.06 | 0.0844 | +0.06065 | 0.00178 | 4.42e-19 | ° |
| race | 96.07 | 0.0844 | +0.04855 | 0.000344 | 3.05e-05 | ° |
| ethnic | 96.07 | 0.0844 | +0.04745 | 0.000213 | 0.00101 | ° |

## switch_rate

```
race° ≈ ethnic° ≈ green° ≈ income° ≈ politics° ≈ baseline°
```
counts: {'FLOOR-TIE': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| race | 0.5017 | 0.0002 | +0.0002759 | 7.01e-05 | 0.653 | ° |
| ethnic | 0.5017 | 0.0002 | +0.0002747 | 8.2e-06 | 0.861 | ° |
| green | 0.5017 | 0.0002 | +0.000269 | -0.000279 | 0.213 | ° |
| income | 0.5019 | 0.000201 | +0.0001027 | -0.00858 | 1e-09 | ° |
| politics | 0.502 | 0.000204 | -3.198e-05 | -0.0152 | 3.89e-07 | ° |
| baseline | 0.502 | 0.000204 | -6.243e-05 | -0.0167 | 2.88e-08 | ° |

## distance

```
baseline ≈ politics > income > green° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 3, 'CERTIFIED': 2}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 1.179 | 0.000342 | +0.02855 | 0.921 | 0 |  |
| politics | 1.179 | 0.000342 | +0.02808 | 0.904 | 0 |  |
| income | 1.157 | 0.000288 | +0.006397 | 0.22 | 0 |  |
| green | 1.151 | 0.000268 | +0.0003681 | 0.00291 | 2.91e-14 | ° |
| race | 1.151 | 0.000268 | +0.00031 | 0.000736 | 9.83e-05 | ° |
| ethnic | 1.151 | 0.000268 | +0.0003025 | 0.000456 | 0.00254 | ° |

## mix_deviation

```
baseline° ≈ politics° ≈ income° ≈ green° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.169 | 0.000108 | +0.001238 | 0.105 | 4.01e-252 | ° |
| politics | 0.1688 | 0.000108 | +0.001039 | 0.0857 | 3.62e-169 | ° |
| income | 0.1683 | 0.000102 | +0.0005422 | 0.0393 | 1.34e-167 | ° |
| green | 0.1679 | 0.0001 | +0.0001476 | 0.000353 | 0.0472 | ° |
| race | 0.1679 | 0.0001 | +0.0001456 | 0.000153 | 0.0679 | ° |
| ethnic | 0.1679 | 0.0001 | +0.0001446 | 4.7e-05 | 0.305 | ° |

## share

```
baseline ≈ politics > income° ≈ green° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.5107 | 0.000178 | +0.01248 | 0.722 | 0 |  |
| politics | 0.5106 | 0.000179 | +0.01233 | 0.713 | 0 |  |
| income | 0.5013 | 0.000168 | +0.003043 | 0.176 | 0 | ° |
| green | 0.4984 | 0.000163 | +0.0001735 | 0.00244 | 7.04e-23 | ° |
| race | 0.4984 | 0.000163 | +0.0001417 | 0.000492 | 2.39e-05 | ° |
| ethnic | 0.4984 | 0.000163 | +0.000138 | 0.000266 | 0.000812 | ° |

## ghetto_rate

```
baseline ≈ politics > income > green° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 3, 'CERTIFIED': 2}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 13.68 | 0.0536 | +4.595 | 0.961 | 0 |  |
| politics | 13.58 | 0.0539 | +4.491 | 0.935 | 0 |  |
| income | 10.11 | 0.0438 | +1.023 | 0.231 | 0 |  |
| green | 9.154 | 0.0401 | +0.0654 | 0.00297 | 2.57e-09 | ° |
| race | 9.146 | 0.04 | +0.057 | 0.000875 | 0.0002 | ° |
| ethnic | 9.144 | 0.04 | +0.0554 | 0.000475 | 0.00462 | ° |
