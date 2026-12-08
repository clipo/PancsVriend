# Rank stability — olmo-2-32b-chat-grammar-lp

- gaps: production run_summary finals (experiments_with_llama_cpp/production_max_steps_10000_r2/run_20261126_224908_olmo-2-32b-vf-lp/experiments, n=[10000])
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
politics > green > baseline > race ≈ ethnic > income
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 0.1254 (SD 0.0334)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.7447 | 0.000735 | +0.6193 | 10.9 | 0 |  |
| green | 0.7277 | 0.000596 | +0.6023 | 12.5 | 0 |  |
| baseline | 0.7194 | 0.000575 | +0.594 | 12.7 | 0 |  |
| race | 0.6934 | 0.000627 | +0.568 | 11.3 | 0 |  |
| ethnic | 0.692 | 0.000562 | +0.5665 | 12.3 | 0 |  |
| income | 0.4585 | 0.000828 | +0.3331 | 5.29 | 0 |  |

## clusters

```
politics > green > race > ethnic > baseline > income
```
counts: {'CERTIFIED': 5}

chance 96.12 (SD 8.5) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 3.733 | 0.0143 | +92.39 | 15.3 | 0 |  |
| green | 8.556 | 0.0292 | +87.56 | 13.9 | 0 |  |
| race | 10.04 | 0.0314 | +86.08 | 13.5 | 0 |  |
| ethnic | 11.51 | 0.0348 | +84.61 | 13.1 | 0 |  |
| baseline | 15.35 | 0.0425 | +80.77 | 12.1 | 0 |  |
| income | 37.56 | 0.0631 | +58.56 | 7.85 | 0 |  |

## switch_rate

```
politics > green > baseline > race > ethnic > income
```
counts: {'CERTIFIED': 5}

chance 0.502 (SD 0.0199) — higher = LESS segregation; excess is sign-corrected

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.02435 | 0.000123 | +0.4776 | 28.8 | 0 |  |
| green | 0.04508 | 0.000161 | +0.4569 | 25.2 | 0 |  |
| baseline | 0.08363 | 0.000234 | +0.4183 | 19.2 | 0 |  |
| race | 0.1101 | 0.00023 | +0.3919 | 18.2 | 0 |  |
| ethnic | 0.1317 | 0.000258 | +0.3702 | 16 | 0 |  |
| income | 0.288 | 0.000347 | +0.2139 | 7.54 | 0 |  |

## distance

```
politics > green > race > ethnic > baseline > income
```
counts: {'CERTIFIED': 5}

chance 1.151 (SD 0.0267)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 5.851 | 0.00701 | +4.7 | 9.48 | 0 |  |
| green | 4.794 | 0.00692 | +3.643 | 7.43 | 0 |  |
| race | 4.085 | 0.00589 | +2.934 | 7.04 | 0 |  |
| ethnic | 3.904 | 0.00582 | +2.753 | 6.68 | 0 |  |
| baseline | 3.698 | 0.00592 | +2.547 | 6.08 | 0 |  |
| income | 1.822 | 0.00163 | +0.6713 | 5.74 | 0 |  |

## mix_deviation

```
politics > green > baseline > race > ethnic > income
```
counts: {'CERTIFIED': 5}

chance 0.1678 (SD 0.01)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.4788 | 7.9e-05 | +0.3111 | 34.4 | 0 |  |
| green | 0.4681 | 8.66e-05 | +0.3003 | 32.1 | 0 |  |
| baseline | 0.4458 | 0.000129 | +0.2781 | 24.1 | 0 |  |
| race | 0.4364 | 0.000119 | +0.2687 | 24.4 | 0 |  |
| ethnic | 0.4265 | 0.000136 | +0.2587 | 21.6 | 0 |  |
| income | 0.3266 | 0.000211 | +0.1588 | 9.59 | 0 |  |

## share

```
politics > green > baseline > race > ethnic > income
```
counts: {'CERTIFIED': 5}

chance 0.4983 (SD 0.0161)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 0.9804 | 8.42e-05 | +0.4821 | 37.1 | 0 |  |
| green | 0.9594 | 0.000142 | +0.4612 | 30.2 | 0 |  |
| baseline | 0.9239 | 0.000209 | +0.4257 | 22.7 | 0 |  |
| race | 0.9142 | 0.00018 | +0.416 | 24.2 | 0 |  |
| ethnic | 0.901 | 0.000193 | +0.4028 | 22.5 | 0 |  |
| income | 0.7481 | 0.000289 | +0.2498 | 10.6 | 0 |  |

## ghetto_rate

```
politics > green > race ≈ baseline > ethnic > income
```
counts: {'CERTIFIED': 4, 'FLOOR-TIE': 1}

chance 9.089 (SD 3.95)

| scenario | mean | SE | excess over chance | d vs random | Holm p vs initial | not above random |
|---|---|---|---|---|---|---|
| politics | 295.6 | 0.0922 | +286.5 | 40.3 | 0 |  |
| green | 274.1 | 0.144 | +265 | 25.1 | 0 |  |
| race | 240.3 | 0.159 | +231.2 | 20 | 0 |  |
| baseline | 240.2 | 0.196 | +231.1 | 16.4 | 0 |  |
| ethnic | 231.6 | 0.17 | +222.5 | 18 | 0 |  |
| income | 107.8 | 0.191 | +98.66 | 7.16 | 0 |  |
