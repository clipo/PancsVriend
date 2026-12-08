# Statistical Methodology

This document describes the statistical methods used to compare segregation outcomes across social context scenarios in the PancsVriend framework.

## Overview

The analysis compares dissimilarity index (DI) distributions across six scenarios (baseline, race_white_black, ethnic_asian_hispanic, income_high_low, political_liberal_conservative, green_yellow) for each LLM model. With 10,000 runs per scenario, statistical power is high, so we require both statistical significance AND practical significance (effect size) to declare meaningful differences.

## Primary Pairwise Comparison Method

**Code:** `analysis_tools/paper/compute_scenario_orderings.py` (writes the paper's
ordering table, `key_results_ordering.tex`; run it with
`--experiments-dir <run root>`). `analysis_tools/ccs2026_presentation/` holds a
byte-identical copy for the presentation's outputs; both run the paired test.

### Test: paired t-test on run-by-run differences (since 2026-11-27)

Run k uses the same seed, and therefore starts from the same initial grid, in
every scenario, so final DIs are correlated across scenarios within a model.
Run k of one scenario is paired with run k of the other, and the test is a
paired t-test on the per-run differences (Welch's unpaired t-test was used
until 2026-11-27; it treated the runs as independent).

```python
t_stat, p_value = stats.ttest_rel(values_a, values_b)    # aligned on run_id
```

Before pairing, `paired_series()` checks that both scenarios hold the same run
ids, each once, and that run k's initial-grid metrics (`initial_*` columns of
the roll-up) are identical in both; it stops with an error otherwise.

**Code:** `paired_series()` and `paired_ttest()`

### Multiple Comparison Correction: Holm-Bonferroni

p-values are Holm-corrected within each model over the pairs of the table
being built:

| Output | Scenarios | Pairs per model (Holm family) |
|--------|-----------|-------------------------------|
| `key_results_ordering.tex`, `ordering_3way.csv` (the paper's table) | Economic, Political, Racial | 3 |
| `pairwise_tests_all.csv`, `ordering_6way.csv` | all six | 15 |
| bump charts, per-model ranking tables | all six, each rank vs the next | 5 (adjacent) |
| above random (`above_random.py`) | each scenario vs its initial grids | 6 |

**Code:** `holm_correction()`, applied in `compute_all_pairwise_tests()`

> **Open question for the co-authors (2026-12-08): the family size.** The paper's
> table corrects over its 3 headline pairs, but the simulations cover all six
> contexts (15 pairs). Which family the paper should report is not decided; the
> code stays at 3 for the paper's table until it is.

### Effect Size: Cohen's d

Cohen's d is the gap divided by the pooled run-to-run standard deviation of
the two scenarios' final values, not by the standard deviation of the paired
differences (which would make negligible gaps look large for models whose runs
barely depend on the scenario, such as Granite, Mistral and Phi):

```
d = (mean_a - mean_b) / pooled_std
pooled_std = sqrt(((n_a - 1) * std_a^2 + (n_b - 1) * std_b^2) / (n_a + n_b - 2))
```

**Code:** `paired_ttest()`

### Significance Classification

A comparison is classified as significant only if **both** criteria are met:

| Criterion | Threshold |
|-----------|-----------|
| Statistical significance | Holm-adjusted p < 0.01 |
| Practical significance | DI gap >= 1/160 = 0.00625, one agent's move (2026-12-08) |

This dual requirement prevents trivial differences from being declared "significant" just because n is large.

**Why one agent's move.** D = ½ Σᵢ |aᵢ/A − bᵢ/B| over the 9 tracts. A move
touches only the source and destination tracts, and with A = B = 160 each of
those two terms changes by exactly ±1/160, so one move changes D by exactly 0
or 1/160, at every state (checked by enumerating every agent × empty-cell move
on 20,000 random grids and on final grids of every model and context). The
expected absolute shift of a random move is 0.48 × 1/160 = 0.0030 both at a
random placement and at the converged finals; only the sign depends on the
state. A gap below 1/160 is less than one agent's move per run. Until
2026-12-08 the size floor was \|Cohen's d\| >= 0.2, which on these runs is
0.0067 to 0.021 in D depending on the model's run-to-run spread; reverting
that commit restores it. d is still computed and reported.

**Symbols used:**
- `<` or `>`: Significant (Holm p < 0.01 AND \|gap\| >= 1/160)
- `≈`: otherwise (Holm p >= 0.01 OR \|gap\| < 1/160)

There is no "marginal" class (the `≤` / `≥` for 0.01 <= p < 0.05 was dropped
2026-12-01). The same standard is used for every DI comparison in the
project: the bump charts (Holm over each model's 5 adjacent ranks), the
per-model ranking tables, rank-stability certification (FLOOR-TIE when the
gap is below 1/160; its pair test is an unadjusted two-sided z at α = 0.01,
no Holm step) and "above random" (`above_random.py`: paired t of final vs the
run's own initial grid, Holm over the model's 6 scenarios, mean change >=
1/160). The other six metrics have no one-move value in their own units and
keep \|d\| >= 0.2 (`above_random.size_ok`).

The ordering table shows only adjacent pairs in mean order, so a significant
non-adjacent pair (e.g. Granite, Political vs Racial, gap 0.0074 on the
10,000-step runs) does not appear in a row that reads all `≈`;
`pairwise_tests_all.csv` lists every pair.

**Code:** `classify_comparison()`, `build_ordering_string()`

## ANOVA Across Scenarios

**Code:** `analysis_tools/anova_by_metric.py`

For omnibus tests across all scenarios, one-way ANOVA is used via `scipy.stats.f_oneway()`. This tests whether any scenario differs from any other, without specifying which pairs differ.

```python
f_stat, p_value = stats.f_oneway(*groups)
```

Results are written to `anova_results_by_metric.csv` and `.md` in the analysis directory.

## Comprehensive Statistical Analysis

**Code:** `statistical_analysis.py`

For detailed experiment comparisons, a full statistical pipeline is available:

1. **Normality testing:** Shapiro-Wilk test (`stats.shapiro()`)
2. **Homogeneity of variance:** Levene's test (`stats.levene()`)
3. **Main test selection:**
   - If assumptions met: One-way ANOVA with Tukey HSD post-hoc
   - If assumptions violated: Kruskal-Wallis H-test with Dunn's post-hoc (Bonferroni-corrected)
4. **Two-group comparisons:** Independent t-test or Mann-Whitney U depending on normality
5. **Effect size:** Cohen's d with interpretation thresholds:
   - \|d\| < 0.2: negligible
   - 0.2 <= \|d\| < 0.5: small
   - 0.5 <= \|d\| < 0.8: medium
   - \|d\| >= 0.8: large

## Data Sources

- **Per-run data:** `<run>/analysis/run_summary_by_run_all_scenarios.csv` (60,000 rows for 10,000 runs × 6 scenarios)
- **Pairwise test results:** `analysis_tools/paper/pairwise_tests_all.csv`
- **Scenario orderings:** `analysis_tools/paper/ordering_3way.csv`, `ordering_6way.csv`
- **Which runs:** `analysis_tools/paper/key_results_ordering_info.txt` (run root, test, date)

## Key Design Decisions

1. **Why a paired t-test?** Run k shares its seed and initial grid across scenarios, so the scenarios' final values are not independent samples; pairing removes the initial-grid variance the two scenarios share. (Welch's unpaired test, used until 2026-11-27, ignored that correlation.)

2. **Why Holm-Bonferroni?** Controls FWER while being less conservative than Bonferroni. The family is each model's pairs in the table being built: 3 pairs for the paper's Economic / Political / Racial table, 15 for the six-scenario table. Whether the paper should use 3 or 15 is open (see above).

3. **Why require a practical size?** With n=10,000 per group, even tiny differences achieve statistical significance (a few ten-thousandths of D). The one-agent-move floor (1/160) reports only gaps of at least one agent's move per run, in D's own units and the same for every model.

4. **Why p < 0.01?** More stringent than the conventional 0.05, appropriate for a study with high statistical power and multiple models being compared.

## References

- Cohen, J. (1988). Statistical Power Analysis for the Behavioral Sciences (2nd ed.)
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65-70.
