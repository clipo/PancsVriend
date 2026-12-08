"""Shared plot styling helpers for the analysis figures.

Single source of truth for house-style overlays so the same figure element is
not reimplemented (and drifted) in every plotting script. Import it either way,
since these scripts run both as `analysis_tools.<mod>` from the orchestrator and
directly with analysis_tools/ on sys.path:

    from analysis_tools.plot_style import paper_violin_box   # repo root on path
    from plot_style import paper_violin_box                  # analysis_tools/ on path
"""
import numpy as np

# No individual-run points are drawn on any distribution plot (user decision
# 2026-12-08: match the paper figure, which shows violin + box only).


def tukey_outliers(vals, k=1.5):
    """Values beyond k x IQR outside the quartiles (the box plot's fliers)."""
    vals = np.asarray(vals, dtype=float)
    if len(vals) < 4:
        return vals[:0]
    q1, q3 = np.percentile(vals, [25, 75])
    span = k * (q3 - q1)
    return vals[(vals < q1 - span) | (vals > q3 + span)]


def mark_chance_on_axis(ax, value, label="chance", color="#444444", fontsize=7.5):
    """A minimal marker of the random-allocation level on the y-axis: a small
    triangle on the left spine at `value` and a minor tick labelled `label`
    outside the axis. Kept for the cross-model level charts; the per-model
    plots draw chance_line instead, as the paper figure does (2026-12-08).
    The tick label is
    dropped when a major tick label already sits at (nearly) that value —
    share's chance level is exactly 0.5 — so the two never overprint.
    """
    if value is None or not np.isfinite(value):
        return
    ax.plot([0], [value], marker=">", ms=5, color=color, clip_on=False, zorder=5,
            transform=ax.get_yaxis_transform())
    lo, hi = ax.get_ylim()
    majors = np.asarray(ax.get_yticks(), dtype=float)
    majors = majors[(majors >= min(lo, hi)) & (majors <= max(lo, hi))]
    if len(majors) and np.min(np.abs(majors - value)) < 0.06 * abs(hi - lo):
        return
    ax.set_yticks([value], minor=True)
    ax.set_yticklabels([label], minor=True, fontsize=fontsize, color=color, va="center")
    # No tick line; pad the label clear of the triangle on the spine.
    ax.tick_params(axis="y", which="minor", length=0, pad=9)


def paper_violin_box(ax, plot_data, positions, colors, width=0.8, box_width=0.22):
    """The paper figure's distribution style (generate_segregation_by_context_all_models.py),
    shared so the per-model plots look like it: translucent violin in the context
    colour, white box with black outline, black median and whiskers, no run points."""
    parts = ax.violinplot(plot_data, positions=positions, widths=width, showextrema=False)
    for body, col in zip(parts["bodies"], colors):
        body.set_facecolor(col)
        body.set_edgecolor(col)
        body.set_alpha(0.45)
        body.set_linewidth(0.8)
    bp = ax.boxplot(plot_data, positions=positions, widths=box_width, showfliers=False,
                    patch_artist=True,
                    boxprops=dict(facecolor="white", edgecolor="black", linewidth=0.8),
                    medianprops=dict(color="black", linewidth=1.0),
                    whiskerprops=dict(color="black", linewidth=0.8),
                    capprops=dict(color="black", linewidth=0.8))
    return parts, bp


def chance_line(ax, value, label=None, dashed=False):
    """The random-placement level as a line across the axes. Default: the paper
    figure's thin dotted black line, for violin/box plots. dashed=True: a
    dark-grey dashed line for the convergence line plots, where the dotted one was
    too faint to see among the curves (user, 2026-12-08). Nothing when the
    level is unknown."""
    if value is None or not np.isfinite(value):
        return
    if dashed:
        # dark grey, medium weight: black at 1.4 pt read too strong (user, 2026-12-08)
        ax.axhline(value, color="#555555", ls=(0, (4, 3)), lw=1.0, zorder=1.5, label=label)
    else:
        ax.axhline(value, color="black", ls=(0, (1, 1.5)), lw=0.8, zorder=0.5, label=label)
    # Keep the line inside the axes and clear of the edge (axhline does not
    # autoscale): the data often sit above chance, which hid the line or left it
    # on the bottom spine. Call after the data are drawn; a later set_ylim wins.
    lo, hi = ax.get_ylim()
    pad = 0.06 * (max(hi, value) - min(lo, value))
    ax.set_ylim(min(lo, value - pad), max(hi, value + pad))


_CHANCE_DI = {}


def chance_di(run_path):
    """Mean DI under random placement (DissimilarityIndex.random_baseline) for the
    board in the experiment config.json files under run_path (the default board if
    none can be read); cached per board since each value is a Monte Carlo run."""
    from pathlib import Path
    from DissimilarityIndex import random_baseline
    from above_random import board_from_configs

    board = board_from_configs(sorted(Path(run_path).glob("experiments/*/config.json")))
    key = (int(board["grid_size"]), int(board["num_type_a"]), int(board["num_type_b"]))
    if key not in _CHANCE_DI:
        _CHANCE_DI[key] = float(random_baseline(*key)["mean"])
    return _CHANCE_DI[key]


def chance_levels():
    """{metric: random-allocation mean} for the run analysed from the current
    directory (its experiments/<scenario>/config.json board), from the same
    null the rank-stability stage uses (vf_rank_stability.metric_null,
    cached per board); {} if the board cannot be determined."""
    import json
    from pathlib import Path
    from experiment_list_for_analysis import SCENARIOS
    board = None
    for folder in SCENARIOS.values():
        cfg_path = Path('experiments') / folder / 'config.json'
        if cfg_path.exists():
            cfg = json.loads(cfg_path.read_text())
            if all(k in cfg for k in ('grid_size', 'num_type_a', 'num_type_b')):
                board = {k: cfg[k] for k in ('grid_size', 'num_type_a', 'num_type_b')}
                break
    if board is None:
        return {}
    try:
        try:
            from value_functions.comparison.vf_rank_stability import metric_null
        except ImportError:
            from vf_rank_stability import metric_null
        from DissimilarityIndex import random_baseline
        levels = {m: v['mean'] for m, v in metric_null(board)['metrics'].items()}
        # DI's published chance level is random_baseline's (the canonical DI
        # null, the number rank_status.json carries); keep the line identical.
        levels['dissimilarity_index'] = float(random_baseline(
            int(board['grid_size']), int(board['num_type_a']), int(board['num_type_b']))['mean'])
        return levels
    except Exception as exc:                       # never let the marker sink the figure
        print(f"[plot_style] no chance levels: {exc}")
        return {}


def read_di_by_scenario(path, scenarios=None, chunksize=5_000_000):
    """{scenario: frame(run_id, step, dissimilarity_index)} from the combined
    dissimilarity_by_step_all table, read in chunks and split as it is read.

    Only those three columns (plus scenario) are kept, rows in file order with
    a fresh index, so holding every scenario costs ~24 bytes a row -- the
    table is ~600M rows for a 10,000-step model, and reading it whole and then
    copying each scenario out held it twice (2026-11-23). The parser and its
    settings are pd.read_csv's defaults, as the callers used, so the values
    are the ones they read before. `scenarios` limits which are kept.
    """
    import pandas as pd

    keep = None if scenarios is None else set(map(str, scenarios))
    parts = {}
    for chunk in pd.read_csv(path, usecols=["scenario", "run_id", "step", "dissimilarity_index"],
                             chunksize=chunksize):
        for sc, grp in chunk.groupby("scenario", sort=False):
            sc = str(sc)
            if keep is None or sc in keep:
                parts.setdefault(sc, []).append(grp[["run_id", "step", "dissimilarity_index"]])
        del chunk
    out = {}
    for sc in list(parts):
        out[sc] = pd.concat(parts.pop(sc), ignore_index=True)
    return out


def step_stats_forward_filled(df, metric, step_col="step", run_col="run_id",
                              max_step=None):
    """Per-step mean, 95% CI half-width, and ACTIVE-run count, forward-filled.

    Converged runs stop writing rows, so a bare df.groupby(step)[metric].mean()
    averages only the SURVIVORS — the atypical runs still in motion — and the
    trace drifts purely from attrition. Measured on mistral/income_high_low
    (2026-08-28): 100 runs alive at step 4 giving mean DI 0.244, but 2 alive at
    step 9 giving 0.337, while every run's true final was 0.25. A converged
    run's grid is FROZEN, so carrying its last value forward is the honest
    continuation, not an approximation — the same convention
    vf_simulation_evaluation.load_batch uses.

    n_active is counted BEFORE the fill (it is what makes the strip meaningful)
    and is metric-independent: it depends only on how long each run lived, so
    one strip serves a whole multi-metric figure.

    Returns (mean, ci_halfwidth, n_active), each a Series indexed by step.
    """
    import numpy as np
    import pandas as pd  # local: plot_style is imported by non-pandas callers

    pv = df.pivot_table(index=run_col, columns=step_col, values=metric)
    lo = int(df[step_col].min())
    hi = int(max_step) if max_step is not None else int(df[step_col].max())
    pv = pv.reindex(columns=range(lo, hi + 1))
    n_active = pv.notna().sum(axis=0)
    pv = pv.ffill(axis=1)
    mean = pv.mean(axis=0)
    n = pv.count(axis=0).replace(0, np.nan)
    ci = 1.96 * pv.std(axis=0) / np.sqrt(n)
    return mean, ci, n_active


def steps_to_fraction_of_final(df, metric, fraction=0.9, step_col="step",
                               run_col="run_id"):
    """Per run, the first step at which `metric` reaches `fraction` of the way
    from its first to its last value. Returns the list of those steps in the
    order runs first appear in `df`; runs whose first and last values are
    equal, or that never reach the target, contribute nothing.

    This is the "steps to 90% convergence" statistic of
    convergence_patterns_and_speed and per_metric_panels, which both carried
    it as a per-run loop of `df[df[run_col] == run_id]` — a full scan of the
    frame for every run, 10k x 1.15M rows on income_high_low, 250-700 s per
    model campaign for 7 metrics x 6 scenarios. One sort and a few masks give
    the identical list ~150x faster (checked equal, all 7 metrics, on the
    hermes 10k campaign and on adversarial NaN/unsorted/duplicate-step frames,
    2026-09-05).

    First/last are POSITIONAL (first and last row of the run in step order),
    not pandas' groupby first/last, which skip NaN: the original loops used
    iloc[0]/iloc[-1], so a run whose final value is NaN has a NaN target, hits
    nothing and is skipped — that behaviour is kept.
    """
    import numpy as np
    import pandas as pd  # local: plot_style is imported by non-pandas callers

    d = df[[run_col, step_col, metric]].reset_index(drop=True)
    d = d.sort_values([run_col, step_col], kind="stable")
    first_rows = d[~d[run_col].duplicated(keep="first")].set_index(run_col)[metric]
    last_rows = d[~d[run_col].duplicated(keep="last")].set_index(run_col)[metric]
    initial = d[run_col].map(first_rows).to_numpy(dtype=float)
    final = d[run_col].map(last_rows).to_numpy(dtype=float)
    target = initial + fraction * (final - initial)
    values = d[metric].to_numpy(dtype=float)
    with np.errstate(invalid="ignore"):
        hit = np.where(final > initial, values >= target, values <= target)
    hit &= final != initial
    hits = d[hit]
    first_hit = hits[~hits[run_col].duplicated(keep="first")]
    by_run = dict(zip(first_hit[run_col], first_hit[step_col].astype(int)))
    return [int(by_run[r]) for r in df[run_col].unique() if r in by_run]
