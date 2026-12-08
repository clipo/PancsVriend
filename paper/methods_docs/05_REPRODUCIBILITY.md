# 05 — Reproducibility: environment, commands, data locations, caveats

## 1. Environment

- llama.cpp `llama-server`, build **b1-a4ce259**; NVIDIA GB10, full offload,
  121 GB unified memory. Build and model path are recorded in every table's
  `meta`.
- Models: the nine gguf files of 04 §1, under `llms/`.
- libfaketime (`/srv/shared/schelling/tools/libfaketime`) for the clock pin.
- Python: the repo `.venv`. No GPU is needed for simulations or analysis.
- Bitwise replication of a table is promised **per (build, model file,
  hardware, pinned date)** only.

## 2. Commands, stage by stage

**Extract the exact tables** (server needed; one model at a time, sequential):

```bash
python value_functions/logprob/logprob_value_function.py --label gemma-4-31b-chat-grammar
```

For Llama and Mistral the server must be started under its pinned clock
(`value_functions.serving.PinnedServer`). A new model or quantisation goes
through download → server → exact tables → batch-numerics probe → server
down → simulation pipeline with `python value_functions/new_model_chain.py
<key>`.

**Simulate + analyse** (no server needed):

```bash
python run_llm_probability_simulation_analysis.py \
    --config-yaml configs/vf_run_gemma_lp.yaml --config-profile production
```

One command per model (`configs/vf_run_<model>_lp.yaml`): 6 scenarios ×
10,000 runs on the 20×20 grid, per-campaign analysis (`<run_dir>/analysis/`),
the DI rank-stability verdict (`<run_dir>/analysis/rank_stability/`) and, as
the last two stages, the cross-model bump/level charts and test tables
(`<run root>/cross_model/cross_model_*`; for the paper's runs
`experiments_with_llama_cpp/production_max_steps_10000_r2/cross_model/`) rebuilt from every
model's newest full run, then the census goodness of fit (below).
`cross_model_vf-lp_sources.csv` records which run folder supplied each model.

**Validate** (server needed, pinned clock, sequential):

```bash
python value_functions/sampling/census.py --models all
```

The census goodness of fit reported in the paper (also the `census_gof`
pipeline stage; reads only stored tables, no server):

```bash
python value_functions/comparison/census_goodness_of_fit.py \
    --out-dir experiments_with_llama_cpp/production_max_steps_10000_r2/cross_model
```

(without `--out-dir` it writes to `experiments_with_llama_cpp/cross_model/`).

**Paper tables and figures**:

```bash
python paper/schelling-llm-paper-JEIC/regenerate-all-tables-and-plots.py
```

(a wrapper for `analysis_tools/ccs2026_presentation/regenerate_all_tables_and_plots.py`,
whose default run root is the 1,000-step runs: as written it does NOT
regenerate the paper's outputs; use the scripts below).
The paper's own copies are in `analysis_tools/paper/`
(`regenerate_all_tables_and_plots.py`, `compute_scenario_orderings.py`,
`generate_sorted_segregation_plots.py`, `generate_convergence_plots.py`,
`generate_segregation_by_context_all_models.py`, `generate_bump_charts.py`);
pass each `--experiments-dir experiments_with_llama_cpp/production_max_steps_10000_r2`
(and `--max-step 10000` to the convergence plots).

**Historical** (reproduce qualitatively only): the prompt sweeps
(`prompt_refinement/evaluate_prompts.py`, `evaluate_ratio_prompts.py`) and
the sampled route (`value_functions/sampling/build_value_function.py`).

## 3. Data locations

| data | location |
|---|---|
| exact tables (vf-1 JSON) | `value_functions/results/llm_logprob/tables/` |
| extraction records (every path and state) | `value_functions/results/llm_logprob/raw/` |
| sequential-check verdicts and cells | `value_functions/results/llm_logprob/validation_data/` |
| sequential census tables and raw replies | `value_functions/results/sampled_small/` |
| batch-numerics probe data and plots | `value_functions/batch_numerics/results/` (tracked) |
| date-sensitivity evidence | `value_functions/results/date_sensitivity/` |
| production runs behind the paper (one folder per model) | `experiments_with_llama_cpp/production_max_steps_10000_r2/run_<timestamp>_<model>-vf-lp/` (summaries, step histories, tables and plots tracked since 2026-12-08, see `README.md` there; grids and move logs gitignored) |
| earlier 1,000-step runs (old race label) | `experiments_with_llama_cpp/run_<timestamp>_<model>-vf-lp/` (summaries tracked) |
| frozen decision tables per run | `<run_dir>/value_functions/` (+ `TABLE_HASHES.json`) |
| cross-model charts and test tables | `<run root>/cross_model/` (paper: `production_max_steps_10000_r2/cross_model/`; the tracked `experiments_with_llama_cpp/cross_model/` is the 1,000-step set) |
| sweep tables, raws, figures | `prompt_refinement/results/` |

`value_functions/results/` is gitignored; every location is defined once in
`value_functions/paths.py`. Simulation output is large (a 10k-run batch is
gigabytes) and is regenerable exactly from the frozen config and tables,
since runs are seeded by `run_id`. A public archive of tables and runs for
the Data Availability Statement is not yet deposited.

The nine production runs behind the paper (10,000 runs × 6 scenarios ×
10,000 max steps, corrected race label, 2026-11-26/27), under
`experiments_with_llama_cpp/production_max_steps_10000_r2/`:

| model | run folder |
|---|---|
| gemma-4-31b | `run_20261126_215839_gemma-4-31b-vf-lp` |
| phi-4-14b | `run_20261126_220642_phi-4-14b-vf-lp` |
| granite-4.2-30b | `run_20261126_221125_granite-4.2-30b-vf-lp` |
| hermes-4.3-36b | `run_20261126_221612_hermes-4.3-36b-vf-lp` |
| deepseek-v4-flash | `run_20261126_222335_deepseek-v4-flash-vf-lp` |
| qwen3.6-27b | `run_20261126_223139_qwen3.6-27b-vf-lp` |
| llama-3.3-70b | `run_20261126_223843_llama-3.3-70b-vf-lp` |
| mistral-small-4-119b | `run_20261126_224425_mistral-small-4-119b-vf-lp` |
| olmo-2-32b | `run_20261126_224908_olmo-2-32b-vf-lp` |

The September 1,000-step runs (old race label) stay directly under
`experiments_with_llama_cpp/` and are not used in the paper.

## 4. Caveats registry

Each is documented where it is established; this is the index.

| # | caveat | where |
|---|---|---|
| 1 | Batch-numerics artifact — probabilities served with >1 request in flight are batch-dependent; only sequential measurements are citable | 04 §4 |
| 2 | Date injection — Llama 3.3 and Mistral prompts carry the server date; tables are valid for the pinned date only | 04 §3 |
| 3 | Quantisation differs by model (Q8_0 to IQ3_XXS) and is part of each model's identity; its effect on the choice function is not yet measured (Gemma Q8 comparison prepared) | 04 §1 |
| 4 | Forced choice — grammar + reasoning off: the model cannot refuse or explain; one prompt wording (R3 dual-count), one temperature (0.3) | 02, 04 §2 |
| 5 | Sweep-era numbers (prompt sweeps, sampled tables, KV-cache study) are not citable; they chose the protocol only | 02, 03 §5 |
| 6 | RESOLVED 2026-12-01: every comparison (ordering table, bump charts, ranking tables, above random) uses paired t with Holm p < 0.01 AND a size floor, \|DI gap\| ≥ 1/160 (one agent's move, since 2026-12-08) for the dissimilarity index and \|d\| ≥ 0.2 for the other metrics (rank stability: unadjusted two-sided z at α = 0.01 AND the same floor); only the Holm family differs (3 or 15 pairs in the table, 5 adjacent ranks in the bump charts, 6 scenarios for above random). Still open with the co-authors: the Holm family size (3 pairs in the paper's table vs 15 for all six contexts). | 01 §3b |
| 7 | Finals are the value at the last simulated step. At the 10,000-step cap Olmo has capped runs in every context (none converge outside the political context, 87.5% there), and Gemma in its economic context (0.9%); its mean index levels off by about step 5,000, but capped runs are not necessarily stationary | 01 §2 |
| 8 | DI is partition-dependent — levels do not compare across grid sizes; random-placement DI at 20×20 is 0.125 | 01 §3 |
| 9 | `ghetto_rate` is a count, not a rate; the 4- vs 8-neighbourhood split between metrics is historical | 01 §3 |
| 10 | Ratio-axis curves are a projection of the composition surface; scale-dependence family counts were measured on retired tables | 03 §3 |
| 11 | Sequential census: the paper reports the whole-table goodness of fit (all nine pass); it is weak against a single wrong interior cell. The per-cell fresh-draw check is internal: one of 69 flagged cells disagreed (Qwen, race, blue, 1 of 6) and was adjudicated with 2,000 pre-committed fresh draws in favour of the exact value (the `sanity_vs_exact` JSON still shows DISCREPANCY; the adjudication is in `sampled_small/adjudication/`), but cells near p = 0 or 1 cannot be resolved by sampling at n ≤ 1,200 (the September "discrepant cells" were an artifact of the retired pooled escalation) | 03 §4 |
| 12 | Live-LLM campaigns (A2/A3) predate all of the above and are not used in the paper | — |
