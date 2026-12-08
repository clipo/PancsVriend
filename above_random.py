"""The one rule for "above random" (user decisions 2026-11-27, 2026-12-01, 2026-12-08).

A scenario is ABOVE RANDOM on a metric only if both hold:

  1. Paired t-test of each run's final value against the SAME run's initial
     grid (a random placement: run k's initial grid is drawn from seed k),
     Holm-corrected over the scenarios of the model, gives
     p_Holm < ALPHA (0.01) with the mean change in the segregating
     direction > 0.
  2. A practical size, the same as between two scenarios (size_ok). For
     the DISSIMILARITY INDEX (2026-12-08): mean change >= one agent's move,
     1/160 = 0.00625 on the 20x20 / 160+160 board (di_one_move). For the
     other metrics: Cohen's d >= MIN_D (0.2), computed exactly as between two scenarios
     (2026-12-01): the mean change over the pooled run-to-run SD of the two
     groups compared, here the final values and the initial (random) values,
         d = direction * (mean final - mean initial)
             / sqrt((SD(final)^2 + SD(initial)^2) / 2).
     Until 2026-12-01 d used the random-placement level instead,
     (mean final - c0) / sigma0 (d_kind="random_sd"); until 2026-12-08 DI
     used d >= 0.2 too (revert that commit to restore it).

Otherwise the scenario is NOT above random ("at chance").

Why both: at n = 10,000 runs the paired test alone resolves gaps far below
anything meaningful (Mistral's racial scenario, 0.0003 DI above its initial
grids, gets p_Holm ~ 1e-36: about 5% of one agent's tract move per run), and
the effect size alone ignores whether the gap is distinguishable from run
noise. Requiring both matches the scenario-ordering table of the paper
(analysis_tools/paper/compute_scenario_orderings.py: Holm p and size_ok).

This replaces three earlier rules, kept reachable through `rule`:
  "holm"         test only (Rule A: cross_model_vf_comparison.chance_test)
  "floor"        mean final - c0 < floor (Rule B: vf_rank_stability, floor
                 0.01 DI, other metrics 0.3 x their sigma0)
  "uncorrected"  raw paired p < 0.05 with a positive change, no Holm
                 (Rule C: the per-model ranking tables' stars)
The default "holm_d" is the rule above.

The random-placement reference is MONTE CARLO, not exact: DI uses
DissimilarityIndex.random_baseline (20,000 grids with the agents shuffled
over the cells, seed 0); the other metrics use the cached 20,000-draw
vf_rank_stability.metric_null on the same board.
"""
import numpy as np
from scipy import stats

ALPHA = 0.01           # Dr. Duus's cutoff from the ordering table, used everywhere (2026-12-01)
MIN_D = 0.2            # size floor for every metric EXCEPT DI (see di_one_move)
RULES = ("holm_d", "holm", "floor", "uncorrected")
DEFAULT_RULE = "holm_d"
DI_FLOOR = 0.01            # Rule B's DI floor (user decision 2026-09-05)
FLOOR_RATIO = 0.3          # Rule B's floor for the other metrics, x sigma0
DEFAULT_BOARD = {"grid_size": 20, "num_type_a": 160, "num_type_b": 160}

# +1: higher value = MORE segregated; -1: higher = LESS (clusters, switch_rate)
DIRECTION = {"dissimilarity_index": +1, "clusters": -1, "switch_rate": -1,
             "distance": +1, "mix_deviation": +1, "share": +1, "ghetto_rate": +1}

_REF_CACHE = {}


def holm(pvals):
    """Holm step-down adjusted p-values, same order as the input."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    out = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(np.argsort(p)):
        running = max(running, min((m - rank) * p[idx], 1.0))
        out[idx] = running
    return out


def chance_reference(metric, board=None):
    """(c0, sigma0): mean and SD of `metric` over random placements on the
    board -- Monte Carlo, 20,000 draws, seed 0 (see the module docstring)."""
    board = dict(board or DEFAULT_BOARD)
    key = (metric, board["grid_size"], board["num_type_a"], board["num_type_b"])
    if key not in _REF_CACHE:
        if metric == "dissimilarity_index":
            from DissimilarityIndex import random_baseline
            rb = random_baseline(int(board["grid_size"]), int(board["num_type_a"]),
                                 int(board["num_type_b"]))
            _REF_CACHE[key] = (float(rb["mean"]), float(rb["sd"]))
        else:
            from value_functions.comparison.vf_rank_stability import metric_null
            m = metric_null(board)["metrics"][metric]
            _REF_CACHE[key] = (float(m["mean"]), float(m["sd"]))
    return _REF_CACHE[key]


def di_one_move(board=None):
    """DI's size floor (user decision 2026-12-08): one agent's move, 1/160 on
    the 20x20 / 160+160 board.

    D = 0.5 * sum_i |a_i/A - b_i/B| has only two terms touched by a move
    (source and destination tract), each changing by +-1/A for a type-A
    mover, so with A = B a move shifts D by exactly 0 or 1/A -- at every
    state, random or converged (checked by enumerating every agent x empty
    cell on random and final grids of the 10,000-step runs). 1/min(A, B) is
    the largest one-move shift for either group.
    """
    board = dict(board or DEFAULT_BOARD)
    return 1.0 / min(int(board["num_type_a"]), int(board["num_type_b"]))


def size_ok(metric, gap, d, board=None):
    """The practical-size half of the standard: a DI gap of at least one
    agent's move (di_one_move); |Cohen's d| >= MIN_D for the other metrics."""
    if metric == "dissimilarity_index":
        return bool(abs(gap) >= di_one_move(board) - 1e-12)   # gaps land on multiples of 1/(160 n)
    return bool(abs(d) >= MIN_D)


def board_from_configs(config_paths):
    """The board of a batch from its experiments' config.json files, or the
    default 20x20 / 160+160 board if none can be read."""
    import json
    for p in config_paths:
        try:
            cfg = json.loads(open(p).read())
            b = {k: cfg.get(k) for k in DEFAULT_BOARD}
            if all(b.values()):
                return b
        except (OSError, ValueError):
            continue
    return dict(DEFAULT_BOARD)


def _paired_p(final, initial):
    d = final - initial
    if len(d) < 2 or np.allclose(d, 0.0):
        return "degenerate (all changes zero)", 1.0
    return "paired t", float(stats.ttest_rel(final, initial).pvalue)


def classify(pairs, metric, board=None, rule=DEFAULT_RULE, alpha=ALPHA, min_d=MIN_D,
             floor=None, d_kind="pooled"):
    """Above-random verdict for every scenario of ONE model on ONE metric.

    pairs: {scenario: (final, initial)}, the per-run values aligned run by run
    (initial may be None when the initial grids are unknown; the test parts
    are then unavailable and only rule "floor" can decide).
    Holm runs over the scenarios given -- pass all of the model's scenarios.

    Returns {scenario: record}; record["above_random"] is the verdict under
    `rule`, and the record also carries every ingredient of every rule.
    """
    if rule not in RULES:
        raise ValueError(f"rule must be one of {RULES}, got {rule!r}")
    direction = DIRECTION.get(metric, +1)
    c0, sd0 = chance_reference(metric, board)
    if floor is None:
        floor = DI_FLOOR if metric == "dissimilarity_index" else float(f"{FLOOR_RATIO * sd0:.3g}")
    recs, pvals, testable = {}, [], []
    for sc, (final, initial) in pairs.items():
        f = np.asarray(final, dtype=float)
        rec = {"scenario": sc, "metric": metric, "rule": rule, "direction": direction,
               "n_runs": int(np.isfinite(f).sum()), "mean_final": float(np.nanmean(f)),
               "chance": c0, "chance_sd": sd0, "min_d": min_d, "alpha": alpha, "floor": floor}
        rec["excess_vs_chance"] = float(direction * (rec["mean_final"] - c0))
        rec["cohen_d_random_sd"] = rec["excess_vs_chance"] / sd0 if sd0 > 0 else float("nan")
        rec["cohen_d"] = rec["cohen_d_random_sd"]          # replaced below when initials exist
        if initial is not None:
            i = np.asarray(initial, dtype=float)
            ok = np.isfinite(f) & np.isfinite(i)
            diff = f[ok] - i[ok]
            test, p = _paired_p(f[ok], i[ok])
            rec.update({"n_pairs": int(ok.sum()), "mean_initial": float(i[ok].mean()),
                        "change": float(direction * diff.mean()),
                        "sd_change": float(diff.std(ddof=1)) if len(diff) > 1 else 0.0,
                        "test": test, "p_raw": p})
            pooled = float(np.sqrt((f[ok].var(ddof=1) + i[ok].var(ddof=1)) / 2)) if ok.sum() > 1 else 0.0
            rec["cohen_d_pooled"] = rec["change"] / pooled if pooled > 0 else 0.0
            if d_kind == "pooled":
                rec["cohen_d"] = rec["cohen_d_pooled"]
            pvals.append(p)
            testable.append(sc)
        else:
            rec.update({"n_pairs": 0, "mean_initial": float("nan"), "change": float("nan"),
                        "sd_change": float("nan"), "test": "unavailable (no initial values)",
                        "p_raw": float("nan")})
        recs[sc] = rec
    adj = holm(pvals) if pvals else []
    for sc, pa in zip(testable, adj):
        recs[sc]["p_holm"] = float(pa)
    for sc, rec in recs.items():
        rec.setdefault("p_holm", float("nan"))
        has_test = sc in testable
        rec["passes_test"] = bool(has_test and rec["p_holm"] < alpha and rec["change"] > 0)
        rec["passes_d"] = bool(rec["cohen_d"] >= min_d)
        # the size half of holm_d: DI uses one agent's move (2026-12-08), others d
        rec["passes_size"] = (bool(has_test and rec["change"] >= di_one_move(board) - 1e-12)
                              if metric == "dissimilarity_index" else rec["passes_d"])
        rec["passes_floor"] = bool(rec["excess_vs_chance"] >= floor)
        rec["passes_uncorrected"] = bool(has_test and rec["p_raw"] < alpha and rec["change"] > 0)
        if rule != "floor" and not has_test:
            raise ValueError(f"{sc}: rule {rule!r} needs each run's initial value")
        rec["above_random"] = {"holm_d": rec["passes_test"] and rec["passes_size"],
                               "holm": rec["passes_test"],
                               "floor": rec["passes_floor"],
                               "uncorrected": rec["passes_uncorrected"]}[rule]
    return recs


def describe(rule=DEFAULT_RULE, metric="dissimilarity_index", board=None):
    """One line naming the rule, for figure footnotes and notes files."""
    if rule == "holm_d":
        size = ("mean change >= one agent's move (1/160)" if metric == "dissimilarity_index" else
                f"Cohen's d (mean change over the pooled SD of final and initial values) >= {MIN_D}")
        return (f"above random = paired t of final vs the run's own initial grid, Holm over the "
                f"model's scenarios, p < {ALPHA}, AND {size}")
    return {"holm": "above random = paired t vs initial grid, Holm, p < 0.05 (old Rule A)",
            "floor": "above random = mean - chance >= floor (old Rule B)",
            "uncorrected": "above random = paired t vs initial grid, p < 0.05, no Holm (old Rule C)"}[rule]
