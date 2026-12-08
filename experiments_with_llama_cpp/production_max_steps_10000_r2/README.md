# 10,000-step production runs (the paper's results)

Nine models, six contexts each (`baseline` = red/blue control, `green_yellow`,
`income_high_low`, `political_liberal_conservative`, `race_white_black`,
`ethnic_asian_hispanic`). Every experiment: 10,000 runs on a 20x20 grid with
160 + 160 agents, at most 10,000 steps, agents decide from the model's exact
P(MOVE | neighbourhood) table (log-probability extraction, temperature 0.3).
Runs made 2026-11-26/27 on the array fast path (`simulation_path: fast`).

Only the files needed to repeat the analysis are in git (about 490 MB). The full
grids and move logs (about 39 GB) are not; they can be regenerated exactly (below).

## Layout

```
_configs/vf_run_<model>_lp_max10000.yaml   pipeline config used for each model
cross_model/        cross-model pairwise tests, rankings, above-random tests,
                    census goodness of fit, bump and level charts
bump_charts/        DI bump chart (csv + png)
convergence_plots/  paper convergence plots, linear and log x-axis
coauthor_questions/ hidden-pairs plots
run_<date>_<model>-vf-lp/
  run_config_*.yaml, run_layout_manifest.json, scenarios_a2.py   run settings and prompts
  value_functions/vf_*.json        the exact P(MOVE) table per context (the model's whole behaviour)
  value_functions/TABLE_HASHES.json  sha256 of each table
  experiments/llm_<context>_<ts>/
    config.json                    experiment settings, incl. rng_scheme
    run_summary.csv                one row per run: final and initial value of all seven
                                   metrics, convergence step, final step, stop reason
    metrics_history.parquet        every metric at every step of every run
                                   (Olmo: metrics_history_every100.parquet, steps 0, 100, ..., 9900;
                                   its full files are 0.6-1.3 GB each. Exact finals are in run_summary.csv)
  analysis/                        ANOVA, scenario rankings, rank stability, normality tests,
                                   final-DI tables, movement-decision counts
  plots/                           per-run figures
```

Column meanings of `run_summary.csv` are in the docstring of
`analysis_tools/build_run_summary.py`; the significance rules behind the
rankings are in `analysis_tools/analysis_guide.md` and `STATISTICAL_METHODOLOGY.md`.

## Regenerating the full runs

Each run is seeded by its `run_id` (`rng_scheme: keyed`), so the grids and move
logs are reproducible from the value tables and the config. For one model:

```bash
mkdir -p value_functions/results/llm_logprob/tables
cp experiments_with_llama_cpp/production_max_steps_10000_r2/run_*_gemma-*/value_functions/vf_*.json \
   value_functions/results/llm_logprob/tables/
VF_FAST_PATH=1 python run_llm_probability_simulation_analysis.py \
  --config-yaml experiments_with_llama_cpp/production_max_steps_10000_r2/_configs/vf_run_gemma_lp_max10000.yaml \
  --config-profile production
```

This writes a new `run_<timestamp>_<model>-vf-lp/` folder inside this one. Most models take minutes; Olmo
runs the full 10,000 steps in every context but the political one and takes about ten hours.
