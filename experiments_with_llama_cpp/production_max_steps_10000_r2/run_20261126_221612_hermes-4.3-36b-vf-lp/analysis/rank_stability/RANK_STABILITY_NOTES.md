# Rank stability — hermes-4.3-36b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/production_max_steps_10000_r2/run_20261126_221612_hermes-4.3-36b-vf-lp/experiments, n=[10000])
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
income ≈ politics > baseline > green > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| income | 0.4842 | 0.00105 | +0.3588 | 4.63 | 0 |  |
| politics | 0.4788 | 0.00103 | +0.3534 | 4.63 | 0 |  |
| baseline | 0.4515 | 0.000997 | +0.3261 | 4.39 | 0 |  |
| green | 0.3886 | 0.000929 | +0.2632 | 3.78 | 0 |  |
| race | 0.2869 | 0.000764 | +0.1615 | 2.75 | 0 |  |
| ethnic | 0.1618 | 0.000437 | +0.03636 | 0.947 | 0 |  |

## clusters

```
politics > baseline > income > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 7.867 | 0.0187 | +88.25 | 14.4 | 0 |  |
| baseline | 9.202 | 0.023 | +86.92 | 14 | 0 |  |
| income | 10 | 0.0257 | +86.12 | 13.8 | 0 |  |
| green | 11.98 | 0.0298 | +84.14 | 13.3 | 0 |  |
| race | 29.35 | 0.0658 | +66.77 | 8.82 | 0 |  |
| ethnic | 72.84 | 0.0964 | +23.28 | 2.56 | 0 |  |

## switch_rate

```
politics > income > baseline > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.1128 | 0.000261 | +0.3892 | 16.7 | 0 |  |
| income | 0.1493 | 0.000314 | +0.3527 | 13.4 | 0 |  |
| baseline | 0.1574 | 0.000305 | +0.3446 | 13.3 | 0 |  |
| green | 0.2365 | 0.00037 | +0.2655 | 8.93 | 0 |  |
| race | 0.3803 | 0.000385 | +0.1217 | 3.96 | 0 |  |
| ethnic | 0.4922 | 0.000226 | +0.009803 | 0.447 | 0 |  |

## distance

```
politics ≈ income > baseline > green > race > ethnic
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 2.86 | 0.00369 | +1.709 | 6.54 | 0 |  |
| income | 2.833 | 0.00426 | +1.682 | 5.57 | 0 |  |
| baseline | 2.671 | 0.00348 | +1.52 | 6.16 | 0 |  |
| green | 2.306 | 0.00272 | +1.155 | 5.97 | 0 |  |
| race | 1.761 | 0.00167 | +0.6103 | 5.1 | 0 |  |
| ethnic | 1.275 | 0.000552 | +0.1238 | 2.85 | 0 |  |

## mix_deviation

```
politics > income > baseline > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.4158 | 0.000152 | +0.248 | 19.2 | 0 |  |
| income | 0.403 | 0.000179 | +0.2353 | 16.2 | 0 |  |
| baseline | 0.3951 | 0.000173 | +0.2273 | 16.1 | 0 |  |
| green | 0.353 | 0.000209 | +0.1853 | 11.3 | 0 |  |
| race | 0.2719 | 0.000242 | +0.1041 | 5.61 | 0 |  |
| ethnic | 0.1806 | 0.000142 | +0.01285 | 1.03 | 0 |  |

## share

```
politics > income > baseline > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.9177 | 0.000163 | +0.4194 | 25.7 | 0 |  |
| income | 0.898 | 0.000198 | +0.3997 | 22 | 0 |  |
| baseline | 0.892 | 0.000189 | +0.3937 | 22.3 | 0 |  |
| green | 0.8431 | 0.000233 | +0.3448 | 17.1 | 0 |  |
| race | 0.726 | 0.000309 | +0.2278 | 9.22 | 0 |  |
| ethnic | 0.553 | 0.000214 | +0.05473 | 2.87 | 0 |  |

## ghetto_rate

```
politics > income > baseline > green > race > ethnic
```
counts: {'CERTIFIED': 5}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 225.3 | 0.162 | +216.2 | 18.3 | 0 |  |
| income | 213.4 | 0.189 | +204.3 | 14.9 | 0 |  |
| baseline | 206 | 0.179 | +196.9 | 15.2 | 0 |  |
| green | 170 | 0.2 | +161 | 11.2 | 0 |  |
| race | 100.4 | 0.195 | +91.32 | 6.49 | 0 |  |
| ethnic | 28.79 | 0.0865 | +19.7 | 2.92 | 0 |  |
