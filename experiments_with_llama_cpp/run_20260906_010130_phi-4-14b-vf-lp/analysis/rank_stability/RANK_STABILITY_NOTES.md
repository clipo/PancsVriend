# Rank stability — phi-4-14b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/run_20260906_010130_phi-4-14b-vf-lp/experiments, n=[10000])
- ruler: None
- ruler rng_scheme: exact
- decision metric(s): **dissimilarity_index** — only these trigger a top-up
- ties: a pair is `≈` (FLOOR-TIE, never priced) when the DI gap is below one agent's move (1/160), or for the other metrics |Cohen's d| < 0.2 (gap / pooled SD of the two scenarios' finals); with --tie-rule floor: |gap| < 0.01 DI
- chance level on this board (20x20, 160+160; 20000 random allocations): DI 0.1254 (SD 0.033); DI not above random (no segregation): ethnic, green, income, politics, race
- rule: above random = paired t of final vs the run's own initial grid, Holm over the model's scenarios, p < 0.01, AND mean change >= one agent's move (1/160); the other metrics use the same rule with their own chance mean and SD, polarity-aware

Every chain reads MOST segregated first (clusters and switch_rate are sign-corrected: fewer clusters / lower switch rate = more segregated).

Legend: `>` certified · `?>` fixable (GPU top-up resolves) · `n>` needs more RUNS, not sampling (ruler already fine, gap under-measured) · `~` unresolved · `=` exact tie · `≈` below the practical-significance floor · `°` at the chance level (no more segregated than a random grid; marked as a tie)

## dissimilarity_index  **(DECISION METRIC)**

```
baseline ≈ politics° ≈ green° ≈ income° ≈ race° = ethnic°
```
counts: {'FLOOR-TIE': 4, 'EXACT-TIE': 1}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.1317 | 0.000356 | +0.006285 | 0.196 | 0 |  |
| politics | 0.1291 | 0.000347 | +0.00367 | 0.122 | 0 | ° |
| green | 0.1271 | 0.000341 | +0.001638 | 0.0627 | 0 | ° |
| income | 0.125 | 0.000333 | -0.0004491 | 0.000712 | 6.03e-06 | ° |
| race | 0.1249 | 0.000333 | -0.0004722 | 1.88e-05 | 0.635 | ° |
| ethnic | 0.1249 | 0.000333 | -0.0004722 | 1.88e-05 | 0.635 | ° |

## clusters

```
baseline > politics > green° ≈ income° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 3, 'CERTIFIED': 2}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 91.01 | 0.0904 | +5.115 | 0.58 | 0 |  |
| politics | 92.95 | 0.088 | +3.166 | 0.362 | 0 |  |
| green | 94.73 | 0.0871 | +1.392 | 0.157 | 0 | ° |
| income | 96.06 | 0.0844 | +0.06145 | 0.00187 | 1.4e-19 | ° |
| race | 96.07 | 0.0844 | +0.04655 | 0.000107 | 0.0581 | ° |
| ethnic | 96.08 | 0.0844 | +0.04595 | 3.55e-05 | 0.18 | ° |

## switch_rate

```
ethnic° ≈ race° ≈ income° ≈ green° ≈ baseline° ≈ politics°
```
counts: {'FLOOR-TIE': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| ethnic | 0.5017 | 0.0002 | +0.0002747 | 7.98e-06 | 0.628 | ° |
| race | 0.5017 | 0.0002 | +0.0002746 | 3.88e-06 | 0.85 | ° |
| income | 0.5017 | 0.0002 | +0.0002703 | -0.000211 | 0.504 | ° |
| green | 0.5019 | 0.000201 | +3.526e-05 | -0.0119 | 1.01e-15 | ° |
| baseline | 0.502 | 0.000203 | -1.007e-05 | -0.0141 | 4.59e-07 | ° |
| politics | 0.5021 | 0.000202 | -0.0001093 | -0.0191 | 1.13e-18 | ° |

## distance

```
baseline > politics > green > income° ≈ race° ≈ ethnic°
```
counts: {'CERTIFIED': 3, 'FLOOR-TIE': 2}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 1.176 | 0.000332 | +0.02475 | 0.811 | 0 |  |
| politics | 1.166 | 0.000307 | +0.01553 | 0.529 | 0 |  |
| green | 1.158 | 0.000293 | +0.007581 | 0.26 | 0 |  |
| income | 1.151 | 0.000268 | +0.0003753 | 0.00318 | 2.83e-18 | ° |
| race | 1.151 | 0.000268 | +0.0002972 | 0.000257 | 0.0857 | ° |
| ethnic | 1.151 | 0.000267 | +0.0002919 | 5.84e-05 | 0.166 | ° |

## mix_deviation

```
baseline° ≈ politics° ≈ green° ≈ income° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.1688 | 0.000107 | +0.001051 | 0.0877 | 2.56e-206 | ° |
| politics | 0.1686 | 0.000105 | +0.0008172 | 0.0657 | 7.92e-195 | ° |
| green | 0.1685 | 0.000103 | +0.0007285 | 0.0575 | 6.16e-282 | ° |
| income | 0.1679 | 0.0001 | +0.0001515 | 0.000735 | 3.35e-06 | ° |
| race | 0.1679 | 0.0001 | +0.0001449 | 8.05e-05 | 0.196 | ° |
| ethnic | 0.1679 | 0.0001 | +0.0001443 | 1.9e-05 | 0.196 | ° |

## share

```
baseline > politics ≈ green > income° ≈ race° ≈ ethnic°
```
counts: {'FLOOR-TIE': 3, 'CERTIFIED': 2}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 0.509 | 0.000177 | +0.01079 | 0.627 | 0 |  |
| politics | 0.5053 | 0.000172 | +0.006996 | 0.41 | 0 |  |
| green | 0.5019 | 0.000171 | +0.003678 | 0.212 | 0 |  |
| income | 0.4984 | 0.000163 | +0.0001741 | 0.00248 | 4.55e-21 | ° |
| race | 0.4984 | 0.000163 | +0.000136 | 0.000145 | 0.0632 | ° |
| ethnic | 0.4984 | 0.000163 | +0.0001346 | 5.51e-05 | 0.158 | ° |

## ghetto_rate

```
baseline > politics > green > income° ≈ race° ≈ ethnic°
```
counts: {'CERTIFIED': 3, 'FLOOR-TIE': 2}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| baseline | 13.06 | 0.0518 | +3.975 | 0.848 | 0 |  |
| politics | 11.58 | 0.0475 | +2.489 | 0.555 | 0 |  |
| green | 10.3 | 0.0447 | +1.208 | 0.272 | 0 |  |
| income | 9.157 | 0.04 | +0.0679 | 0.0036 | 4.13e-15 | ° |
| race | 9.143 | 0.04 | +0.0544 | 0.000225 | 0.167 | ° |
| ethnic | 9.143 | 0.04 | +0.0538 | 7.5e-05 | 0.317 | ° |
