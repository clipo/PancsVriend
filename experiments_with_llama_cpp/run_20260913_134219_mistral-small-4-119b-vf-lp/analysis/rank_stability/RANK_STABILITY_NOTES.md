# Rank stability — mistral-small-4-119b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/run_20260913_134219_mistral-small-4-119b-vf-lp/experiments, n=[10000])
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
politics° ≈ income° ≈ ethnic° ≈ baseline° ≈ green° ≈ race°
```
counts: {'FLOOR-TIE': 5}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.1294 | 0.000348 | +0.003947 | 0.13 | 0 | ° |
| income | 0.1261 | 0.000337 | +0.0006591 | 0.0338 | 1.35e-195 | ° |
| ethnic | 0.1252 | 0.000334 | -0.0001884 | 0.00852 | 1.5e-42 | ° |
| baseline | 0.1252 | 0.000334 | -0.0002416 | 0.00693 | 1.32e-47 | ° |
| green | 0.1249 | 0.000333 | -0.0004716 | 3.75e-05 | 0.317 | ° |
| race | 0.1249 | 0.000333 | -0.0005216 | -0.00146 | 0.0402 | ° |

## clusters

```
politics > income° ≈ ethnic° ≈ baseline° ≈ race° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 92.93 | 0.0884 | +3.192 | 0.364 | 0 |  |
| income | 95.35 | 0.0854 | +0.7731 | 0.0857 | 0 | ° |
| ethnic | 95.87 | 0.0844 | +0.2535 | 0.0246 | 2.76e-198 | ° |
| baseline | 95.92 | 0.0847 | +0.2019 | 0.0185 | 2.12e-171 | ° |
| race | 95.99 | 0.0845 | +0.1305 | 0.0101 | 6.29e-46 | ° |
| green | 96.07 | 0.0844 | +0.04645 | 9.48e-05 | 0.0209 | ° |

## switch_rate

```
ethnic° ≈ income° ≈ green° ≈ politics° ≈ baseline° ≈ race°
```
counts: {'FLOOR-TIE': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| ethnic | 0.5017 | 0.0002 | +0.0002966 | 0.00111 | 0.365 | ° |
| income | 0.5017 | 0.000201 | +0.0002858 | 0.000563 | 1 | ° |
| green | 0.5017 | 0.0002 | +0.0002747 | 8.53e-06 | 1 | ° |
| politics | 0.5017 | 0.000202 | +0.0002658 | -0.000435 | 1 | ° |
| baseline | 0.5017 | 0.0002 | +0.0002422 | -0.00162 | 0.00571 | ° |
| race | 0.5019 | 0.000199 | +3.002e-05 | -0.0123 | 1.07e-58 | ° |

## distance

```
politics > income° ≈ ethnic° ≈ baseline° ≈ race° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 1.166 | 0.000307 | +0.01471 | 0.501 | 0 |  |
| income | 1.154 | 0.000277 | +0.003498 | 0.118 | 0 | ° |
| ethnic | 1.152 | 0.000269 | +0.001117 | 0.0308 | 1.99e-161 | ° |
| baseline | 1.152 | 0.00027 | +0.001099 | 0.0301 | 5.3e-141 | ° |
| race | 1.151 | 0.000268 | +0.0004862 | 0.00732 | 2.63e-13 | ° |
| green | 1.151 | 0.000267 | +0.0002962 | 0.000222 | 0.0134 | ° |

## mix_deviation

```
politics° ≈ income° ≈ baseline° ≈ ethnic° ≈ green° ≈ race°
```
counts: {'FLOOR-TIE': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.1686 | 0.000105 | +0.0008289 | 0.0668 | 2.28e-175 | ° |
| income | 0.1681 | 0.000102 | +0.0003467 | 0.0201 | 3.24e-58 | ° |
| baseline | 0.168 | 0.000101 | +0.0002052 | 0.00609 | 1.54e-28 | ° |
| ethnic | 0.1679 | 0.0001 | +0.0001955 | 0.00513 | 2.39e-16 | ° |
| green | 0.1679 | 0.0001 | +0.0001447 | 5.75e-05 | 0.0924 | ° |
| race | 0.1677 | 0.0001 | -2.34e-05 | -0.0167 | 8.82e-96 | ° |

## share

```
politics > income° ≈ ethnic° ≈ baseline° ≈ green° ≈ race°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.5054 | 0.000173 | +0.007173 | 0.419 | 0 |  |
| income | 0.5001 | 0.000166 | +0.001861 | 0.105 | 0 | ° |
| ethnic | 0.4988 | 0.000163 | +0.000552 | 0.0256 | 7.18e-238 | ° |
| baseline | 0.4988 | 0.000164 | +0.0005224 | 0.0238 | 1.91e-188 | ° |
| green | 0.4984 | 0.000163 | +0.000136 | 0.000142 | 0.0176 | ° |
| race | 0.4983 | 0.000163 | +5.923e-05 | -0.00457 | 5.14e-08 | ° |

## ghetto_rate

```
politics > income° ≈ baseline° ≈ ethnic° ≈ race° ≈ green°
```
counts: {'FLOOR-TIE': 4, 'CERTIFIED': 1}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 11.41 | 0.0475 | +2.317 | 0.515 | 0 |  |
| income | 9.619 | 0.0417 | +0.53 | 0.117 | 0 | ° |
| baseline | 9.27 | 0.0404 | +0.1809 | 0.0317 | 6.71e-102 | ° |
| ethnic | 9.267 | 0.0403 | +0.178 | 0.031 | 9.7e-112 | ° |
| race | 9.201 | 0.0402 | +0.1122 | 0.0146 | 7.92e-41 | ° |
| green | 9.143 | 0.04 | +0.0546 | 0.000275 | 0.0218 | ° |
