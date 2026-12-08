# Rank stability — mistral-small-4-119b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/production_max_steps_10000_r2/run_20261126_224425_mistral-small-4-119b-vf-lp/experiments, n=[10000])
- ruler: None
- ruler rng_scheme: exact
- decision metric(s): **dissimilarity_index** — only these trigger a top-up
- ties: a pair is `≈` (FLOOR-TIE, never priced) when the DI gap is below one agent's move (1/160), or for the other metrics |Cohen's d| < 0.2 (gap / pooled SD of the two scenarios' finals); with --tie-rule floor: |gap| < 0.01 DI
- chance level on this board (20x20, 160+160; 20000 random allocations): DI 0.1254 (SD 0.033); DI not above random (no segregation): baseline, ethnic, green, income, politics, race
- rule: above random = paired t of final vs the run's own initial grid, Holm over the model's scenarios, p < 0.01, AND mean change >= one agent's move (1/160); the other metrics use the same rule with their own chance mean and SD, polarity-aware

Every chain reads MOST segregated first (clusters and switch_rate are sign-corrected: fewer clusters / lower switch rate = more segregated).

Legend: `>` certified · `?>` fixable (GPU top-up resolves) · `n>` needs more RUNS, not sampling (ruler already fine, gap under-measured) · `~` unresolved · `=` exact tie · `≈` below the practical-significance floor · `°` at the chance level (no more segregated than a random grid; marked as a tie)

## dissimilarity_index  **(DECISION METRIC)**

```
politics° ≈ income° ≈ race° ≈ ethnic° ≈ baseline° ≈ green°
```
counts: {'FLOOR-TIE': 5}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.1294 | 0.000348 | +0.003947 | 0.13 | 0 | ° |
| income | 0.1261 | 0.000337 | +0.0006591 | 0.0338 | 1.35e-195 | ° |
| race | 0.1252 | 0.000335 | -0.0001722 | 0.009 | 2.77e-36 | ° |
| ethnic | 0.1252 | 0.000334 | -0.0001884 | 0.00852 | 1.5e-42 | ° |
| baseline | 0.1252 | 0.000334 | -0.0002416 | 0.00693 | 1.32e-47 | ° |
| green | 0.1249 | 0.000333 | -0.0004716 | 3.75e-05 | 0.317 | ° |

## clusters

```
politics > income° ≈ race° ≈ ethnic° ≈ baseline° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 92.93 | 0.0884 | +3.192 | 0.364 | 0 |  |
| income | 95.35 | 0.0854 | +0.7731 | 0.0857 | 0 | ° |
| race | 95.83 | 0.0844 | +0.2921 | 0.0292 | 1.68e-220 | ° |
| ethnic | 95.87 | 0.0844 | +0.2535 | 0.0246 | 2.07e-198 | ° |
| baseline | 95.92 | 0.0847 | +0.2019 | 0.0185 | 1.41e-171 | ° |
| green | 96.07 | 0.0844 | +0.04645 | 9.48e-05 | 0.0209 | ° |

## switch_rate

```
ethnic° ≈ race° ≈ income° ≈ green° ≈ politics° ≈ baseline°
```
counts: {'FLOOR-TIE': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| ethnic | 0.5017 | 0.0002 | +0.0002966 | 0.00111 | 0.456 | ° |
| race | 0.5017 | 0.0002 | +0.000289 | 0.000726 | 1 | ° |
| income | 0.5017 | 0.000201 | +0.0002858 | 0.000563 | 1 | ° |
| green | 0.5017 | 0.0002 | +0.0002747 | 8.53e-06 | 1 | ° |
| politics | 0.5017 | 0.000202 | +0.0002658 | -0.000435 | 1 | ° |
| baseline | 0.5017 | 0.0002 | +0.0002422 | -0.00162 | 0.00685 | ° |

## distance

```
politics > income° ≈ race° ≈ ethnic° ≈ baseline° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 1.166 | 0.000307 | +0.01471 | 0.501 | 0 |  |
| income | 1.154 | 0.000277 | +0.003498 | 0.118 | 0 | ° |
| race | 1.152 | 0.000269 | +0.001241 | 0.0354 | 2.88e-181 | ° |
| ethnic | 1.152 | 0.000269 | +0.001117 | 0.0308 | 1.49e-161 | ° |
| baseline | 1.152 | 0.00027 | +0.001099 | 0.0301 | 3.53e-141 | ° |
| green | 1.151 | 0.000267 | +0.0002962 | 0.000222 | 0.0134 | ° |

## mix_deviation

```
politics° ≈ income° ≈ baseline° ≈ ethnic° ≈ race° ≈ green°
```
counts: {'FLOOR-TIE': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.1686 | 0.000105 | +0.0008289 | 0.0668 | 2.28e-175 | ° |
| income | 0.1681 | 0.000102 | +0.0003467 | 0.0201 | 4.06e-58 | ° |
| baseline | 0.168 | 0.000101 | +0.0002052 | 0.00609 | 2.06e-28 | ° |
| ethnic | 0.1679 | 0.0001 | +0.0001955 | 0.00513 | 3.59e-16 | ° |
| race | 0.1679 | 0.000101 | +0.0001724 | 0.00282 | 0.000178 | ° |
| green | 0.1679 | 0.0001 | +0.0001447 | 5.75e-05 | 0.0924 | ° |

## share

```
politics > income° ≈ race° ≈ ethnic° ≈ baseline° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.5054 | 0.000173 | +0.007173 | 0.419 | 0 |  |
| income | 0.5001 | 0.000166 | +0.001861 | 0.105 | 0 | ° |
| race | 0.4989 | 0.000163 | +0.0006398 | 0.031 | 1.35e-292 | ° |
| ethnic | 0.4988 | 0.000163 | +0.000552 | 0.0256 | 5.39e-238 | ° |
| baseline | 0.4988 | 0.000164 | +0.0005224 | 0.0238 | 1.27e-188 | ° |
| green | 0.4984 | 0.000163 | +0.000136 | 0.000142 | 0.0176 | ° |

## ghetto_rate

```
politics > income° ≈ race° ≈ baseline° ≈ ethnic° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 11.41 | 0.0475 | +2.317 | 0.515 | 0 |  |
| income | 9.619 | 0.0417 | +0.53 | 0.117 | 0 | ° |
| race | 9.276 | 0.0404 | +0.1869 | 0.0332 | 2.94e-117 | ° |
| baseline | 9.27 | 0.0404 | +0.1809 | 0.0317 | 4.47e-102 | ° |
| ethnic | 9.267 | 0.0403 | +0.178 | 0.031 | 7.27e-112 | ° |
| green | 9.143 | 0.04 | +0.0546 | 0.000275 | 0.0218 | ° |
