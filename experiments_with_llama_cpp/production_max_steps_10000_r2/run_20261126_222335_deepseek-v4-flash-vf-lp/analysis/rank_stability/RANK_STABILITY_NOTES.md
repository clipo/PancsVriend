# Rank stability — deepseek-v4-flash-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/production_max_steps_10000_r2/run_20261126_222335_deepseek-v4-flash-vf-lp/experiments, n=[10000])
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
politics > baseline > income > race > ethnic > green
```
counts: {'CERTIFIED': 5}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.4216 | 0.000974 | +0.2962 | 4.08 | 0 |  |
| baseline | 0.3743 | 0.000911 | +0.2488 | 3.63 | 0 |  |
| income | 0.3084 | 0.000802 | +0.183 | 2.99 | 0 |  |
| race | 0.2374 | 0.000638 | +0.112 | 2.21 | 0 |  |
| ethnic | 0.173 | 0.000464 | +0.04757 | 1.19 | 0 |  |
| green | 0.1407 | 0.000384 | +0.01525 | 0.437 | 0 |  |

## clusters

```
politics > baseline > income > race > ethnic > green
```
counts: {'CERTIFIED': 5}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 10.54 | 0.0249 | +85.59 | 13.7 | 0 |  |
| baseline | 14.03 | 0.0337 | +82.09 | 12.8 | 0 |  |
| income | 31.06 | 0.0611 | +65.06 | 8.83 | 0 |  |
| race | 46.63 | 0.0767 | +49.49 | 6.13 | 0 |  |
| ethnic | 66.78 | 0.0914 | +29.34 | 3.33 | 0 |  |
| green | 85.47 | 0.0975 | +10.65 | 1.16 | 0 |  |

## switch_rate

```
politics > baseline > income > race > ethnic > green°
```
counts: {'CERTIFIED': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.182 | 0.000319 | +0.32 | 12 | 0 |  |
| baseline | 0.2498 | 0.000377 | +0.2521 | 8.35 | 0 |  |
| income | 0.3501 | 0.00039 | +0.1519 | 4.89 | 0 |  |
| race | 0.4356 | 0.000313 | +0.06634 | 2.52 | 0 |  |
| ethnic | 0.4864 | 0.000229 | +0.01557 | 0.712 | 0 |  |
| green | 0.4995 | 0.000214 | +0.00249 | 0.107 | 8.16e-118 | ° |

## distance

```
politics > baseline > income > race > ethnic > green
```
counts: {'CERTIFIED': 5}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 2.493 | 0.00299 | +1.343 | 6.33 | 0 |  |
| baseline | 2.219 | 0.00253 | +1.068 | 5.94 | 0 |  |
| income | 1.847 | 0.00199 | +0.696 | 4.91 | 0 |  |
| race | 1.533 | 0.00114 | +0.3824 | 4.6 | 0 |  |
| ethnic | 1.312 | 0.000612 | +0.1616 | 3.42 | 0 |  |
| green | 1.203 | 0.000411 | +0.05254 | 1.51 | 0 |  |

## mix_deviation

```
politics > baseline > income > race > ethnic > green
```
counts: {'CERTIFIED': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.3793 | 0.000182 | +0.2116 | 14.4 | 0 |  |
| baseline | 0.3444 | 0.000215 | +0.1766 | 10.5 | 0 |  |
| income | 0.2919 | 0.000238 | +0.1241 | 6.78 | 0 |  |
| race | 0.2352 | 0.000209 | +0.0674 | 4.11 | 0 |  |
| ethnic | 0.1871 | 0.00015 | +0.01939 | 1.51 | 0 |  |
| green | 0.1721 | 0.000119 | +0.00433 | 0.38 | 0 |  |

## share

```
politics > baseline > income > race > ethnic > green
```
counts: {'CERTIFIED': 5}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.8769 | 0.000197 | +0.3787 | 21 | 0 |  |
| baseline | 0.8328 | 0.000243 | +0.3345 | 16.2 | 0 |  |
| income | 0.7494 | 0.000305 | +0.2512 | 10.3 | 0 |  |
| race | 0.6562 | 0.000282 | +0.158 | 6.85 | 0 |  |
| ethnic | 0.566 | 0.000214 | +0.06772 | 3.56 | 0 |  |
| green | 0.5233 | 0.0002 | +0.02506 | 1.37 | 0 |  |

## ghetto_rate

```
politics > baseline > income > race > ethnic > green
```
counts: {'CERTIFIED': 5}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 192.7 | 0.183 | +183.6 | 13.8 | 0 |  |
| baseline | 160.9 | 0.203 | +151.8 | 10.4 | 0 |  |
| income | 110 | 0.208 | +101 | 6.73 | 0 |  |
| race | 67.58 | 0.148 | +58.5 | 5.4 | 0 |  |
| ethnic | 34.15 | 0.0911 | +25.06 | 3.55 | 0 |  |
| green | 17.32 | 0.0661 | +8.233 | 1.5 | 0 |  |
