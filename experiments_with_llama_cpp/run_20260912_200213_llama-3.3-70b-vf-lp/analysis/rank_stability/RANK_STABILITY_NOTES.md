# Rank stability — llama-3.3-70b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/run_20260912_200213_llama-3.3-70b-vf-lp/experiments, n=[10000])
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
baseline > politics > income > green > race ≈ ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.3423 | 0.000855 | +0.2168 | 3.35 | 0 |  |
| politics | 0.3263 | 0.000825 | +0.2009 | 3.2 | 0 |  |
| income | 0.2998 | 0.000794 | +0.1743 | 2.87 | 0 |  |
| green | 0.1757 | 0.000486 | +0.05031 | 1.22 | 0 |  |
| race | 0.139 | 0.000374 | +0.01361 | 0.398 | 0 |  |
| ethnic | 0.1333 | 0.000358 | +0.00792 | 0.243 | 0 |  |

## clusters

```
baseline > politics > income > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 16.68 | 0.0392 | +79.44 | 12.1 | 0 |  |
| politics | 19.92 | 0.046 | +76.2 | 11.2 | 0 |  |
| income | 29.51 | 0.0619 | +66.61 | 9 | 0 |  |
| green | 66.45 | 0.104 | +29.67 | 3.12 | 0 |  |
| race | 84.6 | 0.0927 | +11.52 | 1.29 | 0 |  |
| ethnic | 89.25 | 0.091 | +6.867 | 0.777 | 0 |  |

## switch_rate

```
baseline > politics > income > green > race° ≈ ethnic°
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.3043 | 0.000384 | +0.1976 | 6.45 | 0 |  |
| politics | 0.3235 | 0.000389 | +0.1784 | 5.77 | 0 |  |
| income | 0.3638 | 0.000398 | +0.1381 | 4.38 | 0 |  |
| green | 0.4848 | 0.000254 | +0.01714 | 0.739 | 0 |  |
| race | 0.5013 | 0.000208 | +0.0006381 | 0.0179 | 1.21e-05 | ° |
| ethnic | 0.5019 | 0.000203 | +3.076e-05 | -0.0121 | 7.29e-05 | ° |

## distance

```
baseline > politics > income > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 2.048 | 0.00221 | +0.8971 | 5.7 | 0 |  |
| politics | 1.962 | 0.00204 | +0.8116 | 5.57 | 0 |  |
| income | 1.805 | 0.00184 | +0.6546 | 4.97 | 0 |  |
| green | 1.323 | 0.000719 | +0.172 | 3.16 | 0 |  |
| race | 1.204 | 0.000385 | +0.05272 | 1.58 | 0 |  |
| ethnic | 1.182 | 0.000342 | +0.0313 | 1.01 | 0 |  |

## mix_deviation

```
baseline > politics > income > green > race° ≈ ethnic°
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.3175 | 0.000223 | +0.1498 | 8.64 | 0 |  |
| politics | 0.3057 | 0.00023 | +0.138 | 7.78 | 0 |  |
| income | 0.2828 | 0.000245 | +0.115 | 6.13 | 0 |  |
| green | 0.1895 | 0.00017 | +0.02171 | 1.55 | 0 |  |
| race | 0.1691 | 0.000114 | +0.001347 | 0.112 | 2.16e-153 | ° |
| ethnic | 0.1686 | 0.000108 | +0.0008509 | 0.0678 | 9.32e-97 | ° |

## share

```
baseline > politics > income > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.7961 | 0.000255 | +0.2978 | 13.9 | 0 |  |
| politics | 0.7808 | 0.000266 | +0.2825 | 12.8 | 0 |  |
| income | 0.7417 | 0.000305 | +0.2435 | 9.95 | 0 |  |
| green | 0.5751 | 0.000258 | +0.07682 | 3.55 | 0 |  |
| race | 0.5201 | 0.000184 | +0.02188 | 1.25 | 0 |  |
| ethnic | 0.5117 | 0.000178 | +0.01344 | 0.78 | 0 |  |

## ghetto_rate

```
baseline > politics > income > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 138.7 | 0.201 | +129.6 | 8.96 | 0 |  |
| politics | 128.4 | 0.202 | +119.3 | 8.18 | 0 |  |
| income | 106.3 | 0.204 | +97.24 | 6.62 | 0 |  |
| green | 36.32 | 0.111 | +27.23 | 3.25 | 0 |  |
| race | 17.53 | 0.0608 | +8.445 | 1.63 | 0 |  |
| ethnic | 14.1 | 0.0535 | +5.01 | 1.05 | 0 |  |
