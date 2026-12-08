#!/usr/bin/env python3
"""
Bump chart of the scenario ordering across models, in the paper's style.

For each model the six scenarios are ranked by final mean dissimilarity index
(rank 1 = most segregated). Models run along the x-axis, rank on the y-axis,
one line per scenario, so a crossing is a rank change between models. Each
point carries its mean DI.

The ranks and the significance marks are the cross-model stage's own
(value_functions/comparison/cross_model_vf_comparison.py, rank_and_test and
chance_test), so this chart and the pipeline's cross_model_bump_dissimilarity.png
agree mark for mark; only the styling differs (paper scenario colours and
names, paper model names, DI labels):

  * HOLLOW marker: the scenario is not distinguishable from the next rank
    down -- paired t-test on the per-run differences (run k shares its seed
    and initial grid across scenarios), Holm-corrected over the model's five
    adjacent pairs, fails p < 0.01 or has a gap below one agent's move,
    1/160 DI (2026-12-08; |Cohen's d| < 0.2 from 2026-12-01).
    An "≈" sits on that rung.
  * CENTRE DOT: the scenario is not above random (above_random.py): it fails
    the paired t of final vs initial DI (Holm over the model's six scenarios,
    p < 0.01) or its mean change is below one agent's move, 1/160 DI. It
    does not segregate, so its rank is not a finding.

Usage:
    python generate_bump_charts.py --experiments-dir <run root> [--output-dir DIR]

Writes bump_chart_dissimilarity.png and bump_chart_dissimilarity.csv (every
plotted value: rank, mean DI, the test against the next rank, at-chance flag).
Generate-only: it never copies into the paper or presentation folders.
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.legend_handler import HandlerTuple  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "value_functions" / "comparison"))
import cross_model_vf_comparison as cm  # noqa: E402

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments_with_llama_cpp"
METRIC = "dissimilarity_index"

# The paper's scenario colours and names (generate_convergence_plots.py), keyed
# by the roll-up's scenario keys (the control is 'llm_baseline' there).
SCENARIO_COLORS = {
    "llm_baseline": "#7f7f7f",
    "green_yellow": "#2ca02c",
    "race_white_black": "#d62728",
    "ethnic_asian_hispanic": "#ff7f0e",
    "income_high_low": "#1f77b4",
    "political_liberal_conservative": "#9467bd",
}
SCENARIO_NAMES = {
    "llm_baseline": "Color (R/B)",
    "green_yellow": "Color (G/Y)",
    "race_white_black": "Racial",
    "ethnic_asian_hispanic": "Ethnic",
    "income_high_low": "Economic",
    "political_liberal_conservative": "Political",
}
# Left-to-right model order, chosen by the user 2026-12-08: the three models
# whose agents barely move (Phi, Granite, Mistral) sit together at the right,
# Olmo next to them. 25 line crossings on the 10,000-step runs, against 35 for
# the paper's key-results table order (olmo, deepseek, llama, qwen, gemma,
# hermes, granite, mistral, phi), which --model-order can still give.
MODEL_ORDER = ["deepseek-v4-flash", "llama-3.3-70b", "qwen3.6-27b", "hermes-4.3-36b",
               "gemma-4-31b", "olmo-2-32b", "phi-4-14b", "granite-4.2-30b",
               "mistral-small-4-119b"]


# The paper's empirical benchmark (Section "Dissimilarity Index: Empirical
# Segregation in the U.S.", eq:empirical_ordering): mean county-level DI,
# census tracts as subunits. Racial: White vs Black, 2010 Census (NHGIS);
# political: Democrat vs Republican, Brown et al. (2025) Table S5; economic:
# <$30k vs >=$75k, 2008-2012 ACS (NHGIS). The paper benchmarks only these
# three; ethnic and the two colour contexts have no counterpart in its ordering.
EMPIRICAL_DI = {"race_white_black": 0.312, "political_liberal_conservative": 0.220,
                "income_high_low": 0.205}


def model_name(key):
    """The paper's model names (compute_scenario_orderings.py)."""
    return key.replace("-", " ").replace("_", " ").title()


def crossings(table, models):
    """Line crossings: scenario pairs whose rank order swaps between two
    neighbouring model columns, summed over the neighbours."""
    r = {(m, sc): rk for m, sc, rk in table[["model", "scenario", "rank"]].itertuples(index=False)}
    scs = sorted(table.scenario.unique())
    return sum((r[a, s] - r[a, t]) * (r[b, s] - r[b, t]) < 0
               for a, b in zip(models, models[1:])
               for i, s in enumerate(scs) for t in scs[i + 1:])


def compute(run_root, order=None):
    data = cm.load_models(str(run_root))
    present = set().union(*[set(df.scenario.unique()) for df in data.values()])
    scenarios = [s for s in cm.SCENARIO_ORDER if s in present]
    _, ranks, tied, rows = cm.rank_and_test(data, scenarios, METRIC)
    at_chance, _ = cm.chance_test(data, scenarios, METRIC)
    order = order or MODEL_ORDER
    models = [k for k in order if k in data] + sorted(k for k in data if k not in order)
    test = {(r["model"], r["scenario"]): r for r in rows}
    table = []
    for k in models:
        df = data[k]
        for sc in scenarios:
            r = test.get((k, sc), {})
            table.append({
                "model": k, "model_name": model_name(k), "scenario": sc,
                "scenario_name": SCENARIO_NAMES.get(sc, sc), "rank": ranks[k][sc] + 1,
                "mean_di": float(df.loc[df.scenario == sc, METRIC].mean()),
                "n_runs": int((df.scenario == sc).sum()),
                "next_scenario": r.get("next_scenario", ""),
                "gap_to_next": r.get("mean_gap"), "cohen_d_to_next": r.get("cohen_d"),
                "p_raw_to_next": r.get("p_raw"), "p_holm_to_next": r.get("p_holm"),
                "distinguishable_from_next": r.get("distinguishable"),
                "not_above_chance": sc in at_chance.get(k, set()),
                "source": Path(df["_source"].iloc[0]).parents[1].name,
            })
    return pd.DataFrame(table), models, scenarios


def draw(table, models, scenarios, out_png, title_note, empirical=False):
    n_sc = len(scenarios)
    off = 1.3 if empirical else 0.0           # room for the empirical reference column at x = 0
    fig, ax = plt.subplots(figsize=(15.5 if empirical else 14, 6.6))
    xs = {k: i + off for i, k in enumerate(models)}
    if empirical:
        emp = sorted(EMPIRICAL_DI, key=lambda sc: -EMPIRICAL_DI[sc])
        for r, sc in enumerate(emp, start=1):
            col = SCENARIO_COLORS[sc]
            ax.scatter([0], [r], s=150, marker="D", color=col, zorder=4, edgecolors="white", linewidths=1.5)
            ax.annotate(f"{EMPIRICAL_DI[sc]:.3f}", (0, r), xytext=(10, 7), textcoords="offset points",
                        fontsize=8.5, color="#222222")
        ax.axvline(off / 2 + 0.05, color="#999999", ls="--", lw=1)
        ax.text(0, n_sc + 0.05, "ranks among the 3\nbenchmarked contexts", ha="center", va="top",
                fontsize=8, color="#555555", style="italic")
    for sc in scenarios:
        col = SCENARIO_COLORS.get(sc, "#999999")
        t = table[table.scenario == sc].set_index("model").loc[models]
        ax.plot([xs[k] for k in models], t["rank"], color=col, lw=2.4, alpha=0.85, zorder=2)
        for k, row in t.iterrows():
            x, y = xs[k], row["rank"]
            d = row["distinguishable_from_next"]
            hollow = d is not None and not pd.isna(d) and not bool(d)   # last rank: None
            ax.scatter([x], [y], s=190, color="white", zorder=3, linewidths=0)
            ax.scatter([x], [y], s=110, zorder=4, color="white" if hollow else col,
                       edgecolors=col, linewidths=2.2)
            if row["not_above_chance"]:
                ax.scatter([x], [y], s=14, zorder=5, color="#333333", linewidths=0)
            ax.annotate(f"{row['mean_di']:.3f}", (x, y), xytext=(9, 7), textcoords="offset points",
                        fontsize=8.5, color="#222222", zorder=6,
                        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
            if hollow:   # this rung is not resolved: '≈' between the two markers
                ax.text(x - 0.13, y + 0.5, "≈", ha="center", va="center", fontsize=13,
                        color="#444444", zorder=6)
    last = table[table.model == models[-1]].set_index("scenario")
    for sc in scenarios:
        ax.text(len(models) - 1 + off + 0.38, last.loc[sc, "rank"], SCENARIO_NAMES.get(sc, sc),
                va="center", fontsize=11, color=SCENARIO_COLORS.get(sc, "#999999"), fontweight="bold")
    ticks = ([0] if empirical else []) + [xs[k] for k in models]
    ax.set_xticks(ticks)
    ax.set_xticklabels((["Empirical (U.S.)"] if empirical else []) + [model_name(k) for k in models],
                       fontsize=10.5, rotation=20, ha="right")
    ax.set_yticks(range(1, n_sc + 1))
    ax.set_yticklabels([f"#{r}" for r in range(1, n_sc + 1)], fontsize=11)
    ax.set_ylim(n_sc + 0.5, 0.5)
    ax.set_xlim(-0.45, len(models) - 1 + off + 1.35)
    ax.set_ylabel("rank by final mean dissimilarity index\n(#1 = most segregated)", fontsize=11)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title(f"Scenario ordering by model: final dissimilarity index ({title_note})", fontsize=13, pad=12)
    handles = [
        Line2D([], [], marker="o", ls="", ms=10, mfc="#7f7f7f", mec="#7f7f7f", mew=2),
        Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec="#7f7f7f", mew=2),
        (Line2D([], [], marker="o", ls="", ms=10, mfc="white", mec="#7f7f7f", mew=2),
         Line2D([], [], marker="o", ls="", ms=3.5, color="#333333")),
    ]
    labels = ["distinguishable from the next rank down",
              "≈ not distinguishable from the next rank down",
              "centre dot: not above random (paired t vs initial grid, Holm p < 0.01, and change ≥ 1/160)"]
    ax.legend(handles=handles, labels=labels, handler_map={tuple: HandlerTuple(ndivide=1, pad=0)},
              loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, frameon=False, fontsize=9.5)
    fig.text(0.5, 0.005,
             "Test: paired t-test on run-by-run differences (run k has the same seed and initial grid in every "
             "scenario), Holm over each model's 5 adjacent pairs; a rank is distinguishable only if Holm p < 0.01 "
             "and the gap is at least one agent's move, 1/160 (the cross-model stage's rank_and_test). Labels: mean final DI."
             + ("\nEmpirical: mean county DI, census tracts (White–Black 2010 Census; Democrat–Republican, Brown et al. 2025; "
                "<\\$30k vs ≥\\$75k, 2008–12 ACS); the paper benchmarks only these three contexts." if empirical else ""),
             ha="center", fontsize=8.5, color="#444444")
    fig.tight_layout(rect=(0, 0.05 if empirical else 0.03, 1, 1))
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    global EXPERIMENTS_DIR
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--experiments-dir", type=Path, default=None,
                    help="run root holding the model run folders (default: experiments_with_llama_cpp)")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="where to write the chart (default: <run root>/bump_charts)")
    ap.add_argument("--name", default="bump_chart_dissimilarity",
                    help="output file stem (.png and .csv)")
    ap.add_argument("--empirical", action="store_true",
                    help="add the paper's empirical U.S. ranking as a reference column")
    ap.add_argument("--title-note", default=None,
                    help="text in the title's parentheses (default: runs per scenario and max steps)")
    ap.add_argument("--model-order", default=None,
                    help="comma-separated model keys, left to right (default: MODEL_ORDER)")
    # accepted so regenerate_all_tables_and_plots.py can pass its flags through
    ap.add_argument("--target", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--yes", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--no", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.experiments_dir is not None:
        EXPERIMENTS_DIR = args.experiments_dir.resolve()
    out = args.output_dir or (EXPERIMENTS_DIR / "bump_charts")
    out.mkdir(parents=True, exist_ok=True)

    order = args.model_order.split(",") if args.model_order else None
    table, models, scenarios = compute(EXPERIMENTS_DIR, order)
    note = args.title_note
    if note is None:
        n = int(table["n_runs"].min())
        note = f"{n:,} runs per model and scenario"
    png, csv = out / f"{args.name}.png", out / f"{args.name}.csv"
    table.to_csv(csv, index=False)
    draw(table, models, scenarios, png, note, empirical=args.empirical)
    print(f"{crossings(table, models)} line crossings; wrote {png}\nwrote {csv}")


if __name__ == "__main__":
    main()
