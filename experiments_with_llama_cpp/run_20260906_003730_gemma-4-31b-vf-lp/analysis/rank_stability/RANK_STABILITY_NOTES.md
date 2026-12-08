# Rank stability — gemma-4-31b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/run_20260906_003730_gemma-4-31b-vf-lp/experiments, n=[10000])
- ruler: None
- ruler rng_scheme: exact
- decision metric(s): **dissimilarity_index** — only these trigger a top-up
- ties: a pair is `≈` (FLOOR-TIE, never priced) when the DI gap is below one agent's move (1/160), or for the other metrics |Cohen's d| < 0.2 (gap / pooled SD of the two scenarios' finals); with --tie-rule floor: |gap| < 0.01 DI
- chance level on this board (20x20, 160+160; 20000 random allocations): DI 0.1254 (SD 0.033); DI not above random (no segregation): ethnic
- rule: above random = paired t of final vs the run's own initial grid, Holm over the model's scenarios, p < 0.01, AND mean change >= one agent's move (1/160); the other metrics use the same rule with their own chance mean and SD, polarity-aware

Every chain reads MOST segregated first (clusters and switch_rate are sign-corrected: fewer clusters / lower switch rate = more segregated).

Legend: `>` certified · `?>` fixable (GPU top-up resolves) · `n>` needs more RUNS, not sampling (ruler already fine, gap under-measured) · `~` unresolved · `=` exact tie · `≈` below the practical-significance floor · `°` at the chance level (no more segregated than a random grid; marked as a tie)

## dissimilarity_index  **(DECISION METRIC)**

```
green > income > politics > baseline > race ≈ ethnic°
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 0.2557 | 0.000691 | +0.1303 | 2.41 | 0 |  |
| income | 0.2181 | 0.000574 | +0.0927 | 1.98 | 0 |  |
| politics | 0.2084 | 0.000575 | +0.08299 | 1.78 | 0 |  |
| baseline | 0.1997 | 0.000539 | +0.07424 | 1.67 | 0 |  |
| race | 0.1346 | 0.000363 | +0.009152 | 0.276 | 0 |  |
| ethnic | 0.1299 | 0.000348 | +0.00446 | 0.145 | 0 | ° |

## clusters

```
green > politics ≈ income > baseline > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 36.03 | 0.0785 | +60.09 | 7.37 | 0 |  |
| politics | 53.44 | 0.101 | +42.68 | 4.58 | 0 |  |
| income | 53.73 | 0.0739 | +42.39 | 5.34 | 0 |  |
| baseline | 57.53 | 0.0895 | +38.59 | 4.43 | 0 |  |
| race | 88.71 | 0.0917 | +7.412 | 0.836 | 0 |  |
| ethnic | 92.36 | 0.0882 | +3.757 | 0.43 | 0 |  |

## switch_rate

```
green > income > politics > baseline > ethnic° ≈ race°
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 0.4152 | 0.000362 | +0.08676 | 2.96 | 0 |  |
| income | 0.4513 | 0.000266 | +0.05065 | 2.14 | 0 |  |
| politics | 0.4609 | 0.000306 | +0.04111 | 1.58 | 0 |  |
| baseline | 0.4681 | 0.00027 | +0.0339 | 1.42 | 0 |  |
| ethnic | 0.502 | 0.000202 | -8.39e-06 | -0.0141 | 1.21e-09 | ° |
| race | 0.502 | 0.000205 | -6.624e-05 | -0.0168 | 1.66e-07 | ° |

## distance

```
green > income > politics > baseline > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 1.63 | 0.00139 | +0.4788 | 4.79 | 0 |  |
| income | 1.459 | 0.000857 | +0.3086 | 4.86 | 0 |  |
| politics | 1.435 | 0.000975 | +0.2836 | 3.96 | 0 |  |
| baseline | 1.402 | 0.000836 | +0.2516 | 4.05 | 0 |  |
| race | 1.187 | 0.000354 | +0.03606 | 1.14 | 0 |  |
| ethnic | 1.169 | 0.00031 | +0.01829 | 0.622 | 0 |  |

## mix_deviation

```
green > income > politics > baseline > race° ≈ ethnic°
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 0.2485 | 0.000234 | +0.0807 | 4.47 | 0 |  |
| income | 0.2227 | 0.000173 | +0.05491 | 3.87 | 0 |  |
| politics | 0.2122 | 0.000206 | +0.04447 | 2.73 | 0 |  |
| baseline | 0.2067 | 0.000182 | +0.03898 | 2.65 | 0 |  |
| race | 0.1693 | 0.000109 | +0.001517 | 0.131 | 0 | ° |
| ethnic | 0.1686 | 0.000104 | +0.0008757 | 0.0715 | 1.17e-199 | ° |

## share

```
green > income > politics > baseline > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 0.6907 | 0.000303 | +0.1925 | 7.9 | 0 |  |
| income | 0.6318 | 0.000228 | +0.1336 | 6.74 | 0 |  |
| politics | 0.6252 | 0.000293 | +0.1269 | 5.35 | 0 |  |
| baseline | 0.6077 | 0.000253 | +0.1094 | 5.14 | 0 |  |
| race | 0.5139 | 0.000181 | +0.01568 | 0.903 | 0 |  |
| ethnic | 0.5063 | 0.000171 | +0.008024 | 0.472 | 0 |  |

## ghetto_rate

```
green > income > politics > baseline > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| green | 82.64 | 0.179 | +73.55 | 5.66 | 0 |  |
| income | 57.83 | 0.115 | +48.74 | 5.65 | 0 |  |
| politics | 54.03 | 0.146 | +44.94 | 4.19 | 0 |  |
| baseline | 48.51 | 0.121 | +39.42 | 4.38 | 0 |  |
| race | 14.88 | 0.0561 | +5.793 | 1.18 | 0 |  |
| ethnic | 12.03 | 0.0478 | +2.94 | 0.655 | 0 |  |
