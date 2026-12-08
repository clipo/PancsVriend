# Rank stability — qwen3.6-27b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/production_max_steps_10000_r2/run_20261126_223139_qwen3.6-27b-vf-lp/experiments, n=[10000])
- ruler: None
- ruler rng_scheme: exact
- decision metric(s): **dissimilarity_index** — only these trigger a top-up
- ties: a pair is `≈` (FLOOR-TIE, never priced) when the DI gap is below one agent's move (1/160), or for the other metrics |Cohen's d| < 0.2 (gap / pooled SD of the two scenarios' finals); with --tie-rule floor: |gap| < 0.01 DI
- chance level on this board (20x20, 160+160; 20000 random allocations): DI 0.1254 (SD 0.033); DI not above random (no segregation): none
- rule: above random = paired t of final vs the run's own initial grid, Holm over the model's scenarios, p < 0.01, AND mean change >= one agent's move (1/160); the other metrics use the same rule with their own chance mean and SD, polarity-aware

Every chain reads MOST segregated first (clusters and switch_rate are sign-corrected: fewer clusters / lower switch rate = more segregated).

Legend: `>` certified · `?>` fixable (GPU top-up resolves) · `n>` needs more RUNS, not sampling (ruler already fine, gap under-measured) · `~` unresolved · `=` exact tie · `≈` below the practical-significance floor · `°` at the chance level (no more segregated than a random grid; marked as a tie)

## dissimilarity_index  **(DECISION METRIC)**

```
politics > income ≈ baseline > green > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.3789 | 0.000911 | +0.2535 | 3.7 | 0 |  |
| income | 0.3554 | 0.000888 | +0.2299 | 3.43 | 0 |  |
| baseline | 0.3542 | 0.000877 | +0.2287 | 3.46 | 0 |  |
| green | 0.3455 | 0.00086 | +0.2201 | 3.38 | 0 |  |
| race | 0.2934 | 0.000779 | +0.168 | 2.81 | 0 |  |
| ethnic | 0.1564 | 0.000427 | +0.031 | 0.822 | 0 |  |

## clusters

```
politics > green ≈ income ≈ baseline > race > ethnic
```
counts: {'CERTIFIED': 3, 'FLOOR-TIE': 2}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 13.62 | 0.0334 | +82.51 | 12.8 | 0 |  |
| green | 17.55 | 0.0424 | +78.57 | 11.8 | 0 |  |
| income | 17.75 | 0.0429 | +78.37 | 11.7 | 0 |  |
| baseline | 18.39 | 0.0433 | +77.73 | 11.6 | 0 |  |
| race | 29.14 | 0.0657 | +66.98 | 8.85 | 0 |  |
| ethnic | 76.21 | 0.0992 | +19.91 | 2.16 | 0 |  |

## switch_rate

```
politics > income ≈ baseline > green > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.2482 | 0.000383 | +0.2537 | 8.3 | 0 |  |
| income | 0.2859 | 0.000406 | +0.2161 | 6.75 | 0 |  |
| baseline | 0.2897 | 0.000397 | +0.2123 | 6.74 | 0 |  |
| green | 0.299 | 0.000401 | +0.203 | 6.39 | 0 |  |
| race | 0.3694 | 0.000406 | +0.1326 | 4.13 | 0 |  |
| ethnic | 0.4939 | 0.000225 | +0.008052 | 0.365 | 0 |  |

## distance

```
politics > income ≈ baseline ≈ green > race > ethnic
```
counts: {'CERTIFIED': 3, 'FLOOR-TIE': 2}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 2.243 | 0.00259 | +1.092 | 5.93 | 0 |  |
| income | 2.103 | 0.00237 | +0.952 | 5.64 | 0 |  |
| baseline | 2.092 | 0.00237 | +0.9411 | 5.57 | 0 |  |
| green | 2.056 | 0.00225 | +0.9049 | 5.65 | 0 |  |
| race | 1.784 | 0.00176 | +0.6328 | 5.02 | 0 |  |
| ethnic | 1.256 | 0.000526 | +0.1055 | 2.52 | 0 |  |

## mix_deviation

```
politics > income ≈ baseline > green > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.3458 | 0.000216 | +0.178 | 10.5 | 0 |  |
| income | 0.3264 | 0.000233 | +0.1587 | 8.84 | 0 |  |
| baseline | 0.3248 | 0.000228 | +0.157 | 8.9 | 0 |  |
| green | 0.3189 | 0.000233 | +0.1511 | 8.43 | 0 |  |
| race | 0.278 | 0.000251 | +0.1102 | 5.76 | 0 |  |
| ethnic | 0.1784 | 0.000138 | +0.01068 | 0.872 | 0 |  |

## share

```
politics > income ≈ baseline > green > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.8347 | 0.000244 | +0.3364 | 16.2 | 0 |  |
| income | 0.8064 | 0.000275 | +0.3081 | 13.6 | 0 |  |
| baseline | 0.8045 | 0.000266 | +0.3063 | 13.9 | 0 |  |
| green | 0.7981 | 0.000273 | +0.2999 | 13.3 | 0 |  |
| race | 0.7355 | 0.000323 | +0.2373 | 9.27 | 0 |  |
| ethnic | 0.5463 | 0.000216 | +0.04805 | 2.5 | 0 |  |

## ghetto_rate

```
politics > income ≈ baseline ≈ green > race > ethnic
```
counts: {'CERTIFIED': 3, 'FLOOR-TIE': 2}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 163 | 0.203 | +153.9 | 10.5 | 0 |  |
| income | 144.7 | 0.212 | +135.6 | 8.88 | 0 |  |
| baseline | 143.3 | 0.208 | +134.2 | 8.96 | 0 |  |
| green | 139.6 | 0.208 | +130.6 | 8.7 | 0 |  |
| race | 104 | 0.205 | +94.91 | 6.44 | 0 |  |
| ethnic | 25.78 | 0.0841 | +16.69 | 2.53 | 0 |  |
