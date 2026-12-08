#!/usr/bin/env python3
"""
Final dissimilarity index by context for all nine models (the paper's
Figure "segregation_by_context_all_models"): a 3 x 3 grid of panels, one per
model, each with a violin and a box per context.

Recreated 2026-12-01 in the repo: the paper's copy was made outside it and
drew the random-placement line at a hard-coded 0.106. Here the line is the
computed mean index under random placement (DissimilarityIndex.random_baseline,
Monte Carlo, 20,000 placements, seed 0; 0.1254 on the 20x20 board with
160 + 160 agents).

Style follows the paper's figure: paper scenario colours, contexts in the
order Color (R/B), Color (G/Y), Economic, Political, Racial, Ethnic; boxes
show the interquartile range and the median, whiskers 1.5 x IQR; the
dotted line is the random-placement benchmark; y from 0 to 1 in every panel.

Usage:
    python generate_segregation_by_context_all_models.py --experiments-dir <run root> [--output-dir DIR]
"""

import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from DissimilarityIndex import random_baseline  # noqa: E402
from above_random import board_from_configs  # noqa: E402

EXPERIMENTS_DIR = PROJECT_ROOT / "experiments_with_llama_cpp"

CONTEXTS = ["baseline", "green_yellow", "income_high_low", "political_liberal_conservative",
            "race_white_black", "ethnic_asian_hispanic"]
CONTEXT_LABELS = ["Color (R/B)", "Color (G/Y)", "Economic", "Political", "Racial", "Ethnic"]
# the paper palette (generate_convergence_plots.py)
COLORS = {"baseline": "#7f7f7f", "green_yellow": "#2ca02c", "income_high_low": "#1f77b4",
          "political_liberal_conservative": "#9467bd", "race_white_black": "#d62728",
          "ethnic_asian_hispanic": "#ff7f0e"}
# the paper's panel order (its key-results table order)
MODELS = [("olmo-2-32b", "Olmo 2 32B"), ("deepseek-v4-flash", "DeepSeek V4 Flash"),
          ("llama-3.3-70b", "Llama 3.3 70B"), ("qwen3.6-27b", "Qwen3.6 27B"),
          ("gemma-4-31b", "Gemma 4 31B"), ("hermes-4.3-36b", "Hermes 4.3 36B"),
          ("granite-4.2-30b", "Granite 4.2 30B"), ("mistral-small-4-119b", "Mistral Small 4 119B"),
          ("phi-4-14b", "Phi 4 14B")]


def load(run_root):
    """{model key: DataFrame(scenario, dissimilarity_index)} from each model's
    run listed in <run root>/cross_model/cross_model_vf-lp_sources.csv."""
    src = pd.read_csv(run_root / "cross_model" / "cross_model_vf-lp_sources.csv")
    out, boards = {}, []
    for _, r in src.iterrows():
        df = pd.read_csv(run_root / r.run_dir / "analysis" / "run_summary_by_run_all_scenarios.csv",
                         usecols=["scenario", "dissimilarity_index"])
        out[r.model] = df
        boards += sorted((run_root / r.run_dir).glob("experiments/*/config.json"))[:1]
    return out, board_from_configs(boards)


def draw(data, chance, out_path):
    fig, axes = plt.subplots(3, 3, figsize=(7.6, 7.9), sharey=True)
    for ax, (key, name) in zip(axes.ravel(), MODELS):
        ax.set_title(name, fontsize=9.5)
        df = data.get(key)
        if df is None:
            ax.set_axis_off()
            continue
        vals = [df.loc[df.scenario == sc, "dissimilarity_index"].dropna().to_numpy() for sc in CONTEXTS]
        pos = np.arange(1, len(CONTEXTS) + 1)
        parts = ax.violinplot(vals, positions=pos, widths=0.8, showextrema=False)
        for body, sc in zip(parts["bodies"], CONTEXTS):
            body.set_facecolor(COLORS[sc]); body.set_edgecolor(COLORS[sc])
            body.set_alpha(0.45); body.set_linewidth(0.8)
        ax.boxplot(vals, positions=pos, widths=0.22, showfliers=False, patch_artist=True,
                   boxprops=dict(facecolor="white", edgecolor="black", linewidth=0.8),
                   medianprops=dict(color="black", linewidth=1.0),
                   whiskerprops=dict(color="black", linewidth=0.8),
                   capprops=dict(color="black", linewidth=0.8))
        ax.axhline(chance, color="black", ls=(0, (1, 1.5)), lw=0.8, zorder=0.5)
        ax.set_ylim(0, 1.0)
        ax.set_xticks(pos)
        ax.set_xticklabels(CONTEXT_LABELS, fontsize=6, rotation=45, ha="right", rotation_mode="anchor")
        ax.tick_params(axis="y", labelsize=7)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    for ax in axes[:, 0]:
        ax.set_ylabel("Dissimilarity index", fontsize=8)
    for ax in axes[:-1, :].ravel():
        ax.tick_params(axis="x", labelbottom=False)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    ap.add_argument("--experiments-dir", type=Path, default=None,
                    help="run root holding the model run folders and cross_model/ "
                         "(default: experiments_with_llama_cpp)")
    ap.add_argument("--output-dir", type=Path, default=None,
                    help="default: analysis_tools/paper/segregation_by_context")
    args = ap.parse_args()
    run_root = (args.experiments_dir or EXPERIMENTS_DIR).resolve()
    out_dir = args.output_dir or (SCRIPT_DIR / "segregation_by_context")
    out_dir.mkdir(parents=True, exist_ok=True)
    data, board = load(run_root)
    chance = float(random_baseline(int(board["grid_size"]), int(board["num_type_a"]),
                                   int(board["num_type_b"]))["mean"])
    out = out_dir / "segregation_by_context_all_models.pdf"
    draw(data, chance, out)
    print(f"random-placement line at {chance:.4f}; wrote {out}")


if __name__ == "__main__":
    main()
