#!/usr/bin/env python3
"""
Pairs that an ordering row hides: two contexts that differ by the paper's
standard (Holm p < 0.01 and a DI gap of at least one agent's move, 1/160;
|d| >= 0.2 before 2026-12-08) but sit at the ends of a chain of
'≈' in the row, so the row reads them as equal.

The ordering table prints only adjacent pairs in mean order, e.g. Granite's
"Racial ≈ Economic ≈ Political": Racial vs Economic and Economic vs Political
are both '≈', yet Racial vs Political has d = 0.21 and Holm p ~ 0, a '<'. This
figure shows, for one model, each context's final-DI distribution (left) and
every pair's verdict and Cohen's d (right). A pair is hidden when it differs
but only '≈' links join its two ends in the row; outlined in red.

Usage:
    python plot_hidden_pairs.py --experiments-dir <run root> --model granite-4.2-30b [--six] [--output-dir DIR]
(--six: all six contexts and the 15-pair Holm family; default: the paper's
three contexts, Economic / Political / Racial, Holm over 3 pairs.)
"""

import argparse
import contextlib
import io
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SCRIPT_DIR = Path(__file__).parent
sys.path.insert(0, str(SCRIPT_DIR))
import compute_scenario_orderings as cso  # noqa: E402

COLORS = {"baseline": "#7f7f7f", "green_yellow": "#2ca02c", "income_high_low": "#1f77b4",
          "political_liberal_conservative": "#9467bd", "race_white_black": "#d62728",
          "ethnic_asian_hispanic": "#ff7f0e"}
SHORT = {"baseline": "R/B", "green_yellow": "G/Y", "income_high_low": "Econ",
         "political_liberal_conservative": "Polit", "race_white_black": "Racial",
         "ethnic_asian_hispanic": "Ethnic"}
NAMES = {"baseline": "Color (R/B)", "green_yellow": "Color (G/Y)", "income_high_low": "Economic",
         "political_liberal_conservative": "Political", "race_white_black": "Racial",
         "ethnic_asian_hispanic": "Ethnic"}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--experiments-dir", type=Path, required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--six", action="store_true", help="all six contexts (15 pairs) instead of the paper's three")
    ap.add_argument("--output-dir", type=Path, default=None)
    args = ap.parse_args()
    cso.EXPERIMENTS_DIR = args.experiments_dir.resolve()
    cso.CROSS_MODEL_SOURCES = cso.EXPERIMENTS_DIR / "cross_model" / "cross_model_vf-lp_sources.csv"
    scen = list(cso.SCENARIO_DISPLAY) if args.six else list(cso.SCENARIO_3WAY)
    with contextlib.redirect_stdout(io.StringIO()):
        data = cso.load_model_data()
        tests = cso.compute_all_pairwise_tests({args.model: data[args.model]}, scenarios=scen)
    df = data[args.model]
    means = {sc: df.loc[df.scenario == sc, "dissimilarity_index"].mean() for sc in scen}
    order = sorted(scen, key=means.get)                       # low -> high, as the table reads
    row = cso.build_ordering_string(tests, args.model, order,
                                    {s: NAMES[s] for s in order})

    def verdict(a, b):
        r = tests[((tests.scenario_a == a) & (tests.scenario_b == b)) |
                  ((tests.scenario_a == b) & (tests.scenario_b == a))].iloc[0]
        d = r.cohens_d if r.scenario_a == a else -r.cohens_d
        return r.symbol != "≈", d, r.p_holm

    n = len(order)
    # a pair is hidden when it differs but every adjacent link between its two
    # ends is '≈', so the row reads it as a tie
    link_sig = [verdict(order[k], order[k + 1])[0] for k in range(n - 1)]
    fig, (ax, axm) = plt.subplots(1, 2, figsize=(11.5, 4.6), gridspec_kw={"width_ratios": [1.15, 1]})
    vals = [df.loc[df.scenario == sc, "dissimilarity_index"].to_numpy() for sc in order]
    parts = ax.violinplot(vals, positions=range(n), widths=0.8, showextrema=False)
    for body, sc in zip(parts["bodies"], order):
        body.set_facecolor(COLORS[sc]); body.set_edgecolor(COLORS[sc]); body.set_alpha(0.45)
    for i, sc in enumerate(order):
        ax.plot([i - 0.3, i + 0.3], [means[sc]] * 2, color="black", lw=1.6)
        ax.text(i, means[sc] + 0.012, f"mean {means[sc]:.4f}", ha="center", fontsize=8)
    ax.set_xticks(range(n)); ax.set_xticklabels([NAMES[s] for s in order], fontsize=9)
    ax.set_ylabel("final dissimilarity index (one value per run)")
    ax.set_ylim(0, max(np.percentile(v, 99.5) for v in vals) * 1.15)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_title("final DI per run, contexts in mean order", fontsize=9.5)
    fig.suptitle(f"{args.model}: the ordering row reads  “{row}”", fontsize=11)

    axm.set_xlim(-0.5, n - 0.5); axm.set_ylim(n - 0.5, -0.5)
    hidden = []
    for i, a in enumerate(order):
        for j, b in enumerate(order):
            if i == j:
                axm.text(j, i, NAMES[a].replace(" (", "\n("), ha="center", va="center", fontsize=8, color="#666")
                continue
            if i > j:
                continue
            sig, d, p = verdict(a, b)
            hide = sig and not any(link_sig[i:j])
            face = "#fde0dd" if hide else ("#e8f1e4" if sig else "#f2f2f2")
            axm.add_patch(plt.Rectangle((j - 0.5, i - 0.5), 1, 1, facecolor=face,
                                        edgecolor="#c0392b" if hide else "white", lw=2.2 if hide else 1,
                                        zorder=3 if hide else 1))
            sym = ("<" if d < 0 else ">") if sig else "≈"
            axm.text(j, i, f"{SHORT[a]} {sym} {SHORT[b]}\n|d| = {abs(d):.3f}\n"
                     f"Holm p = {p:.1g}", ha="center", va="center", fontsize=6.6, zorder=4)
            if hide:
                hidden.append((a, b, d))
    axm.set_xticks([]); axm.set_yticks([])
    axm.set_title("every pair: green = different (Holm p < 0.01 and |gap| ≥ 1/160), grey = ≈,\n"
                  "red outline = different, yet only ≈ links join them in the row", fontsize=9)
    for sp in axm.spines.values():
        sp.set_visible(False)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_dir = args.output_dir or (cso.EXPERIMENTS_DIR / "coauthor_questions")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"hidden_pairs_{args.model.split('-')[0]}_{'6way' if args.six else '3way'}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"row: {row}; hidden: {[(NAMES[a], NAMES[b], round(d, 3)) for a, b, d in hidden]}; wrote {out}")


if __name__ == "__main__":
    main()
