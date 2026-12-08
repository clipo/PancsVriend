#!/usr/bin/env python3
"""
Generate 2D choice function plots for presentation or paper.

Creates plots showing P(MOVE) vs fraction of similar neighbors for each model.
These are cleaner than the full heatmaps and easier to interpret on slides.

Outputs to target folder (pres: pics/, paper: figs/)

X-AXIS TRANSFORMATION NOTE (2026-09-29):
    The choice function JSON stores `ratio_float` as the OPPOSITE fraction:
        ratio_float = (n_occupied - n_similar) / n_occupied

    However, we want the x-axis to show "Fraction Similar Neighbors" to match
    the heatmaps which show P(MOVE) indexed by (n_similar, n_occupied).

    Therefore, we transform x-data to similar fraction:
        similar_fraction = 1.0 - ratio_float

    This ensures consistency:
    - Heatmaps: LOW n_similar → HIGH P(MOVE) (top-left is hot)
    - 1D plots: LOW similar fraction → HIGH P(MOVE) (left side is high)

    The mechanical baseline step function [0,0.5,0.5,1] → [1,1,0,0] is correct
    for similar fraction: agents move when similar < 50%, stay when similar ≥ 50%.

Usage:
    python generate_choice_function_plots.py           # Interactive
    python generate_choice_function_plots.py --yes     # Auto-deploy
    python generate_choice_function_plots.py --no      # Generate only, no deploy
    python generate_choice_function_plots.py --exact-store --no   # read the live exact tables

    python generate_choice_function_plots.py --no --experiments-dir <run root>   # other runs

TABLE SOURCE (2026-11-23):
    By default the tables are the copies frozen into each model's run folder,
    listed in <run root>/cross_model/cross_model_vf-lp_sources.csv (run root:
    experiments_with_llama_cpp, or --experiments-dir). --exact-store reads the
    live exact store, value_functions/results/llm_logprob/tables/, instead.
    The two agree unless a table was replaced after the run: the race
    scenario's type_a label lost its class cue on 2026-11-17 ('white middle
    class family' -> 'white family'), so runs made before that date carry the
    old race table. For the corrected one, use --exact-store or point
    --experiments-dir at runs made after 2026-11-17. The other five scenarios
    are identical either way.
"""

import argparse
import json
import shutil
import socket
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments_with_llama_cpp"
CROSS_MODEL_SOURCES = EXPERIMENTS_DIR / "cross_model" / "cross_model_vf-lp_sources.csv"
EXACT_STORE = PROJECT_ROOT / "value_functions" / "results" / "llm_logprob" / "tables"

# Set by main() from --exact-store: read the live exact tables, not the run's frozen copies
use_exact_store = False

# Base path for Overleaf sync
OVERLEAF_BASE = Path.home() / "Documents/d/PM/sakoka-schelling-llm-abm/paper-overleaf"

# Target configurations
TARGETS = {
    "pres": {
        "output_dir": OVERLEAF_BASE / "pres" / "pics",
        "description": "CCS 2026 presentation",
    },
    "paper": {
        "output_dir": OVERLEAF_BASE / "figs",
        "description": "paper",
    },
}

# Will be set in main() based on --target argument
deploy_dir = None

# Target hostname for deployment
TARGET_HOSTNAME = "ECON-0FM96LD-L"

# Short labels - bold for the 3 empirical comparison scenarios
SCENARIO_SHORT_LABELS = {
    'baseline': 'Color(RvB)',
    'green_yellow': 'Color(GvY)',
    'race_white_black': r'$\bf{Racial}$',
    'ethnic_asian_hispanic': 'Ethnic',
    'income_high_low': r'$\bf{Economic}$',
    'political_liberal_conservative': r'$\bf{Political}$',
}

# Colors for scenarios
SCENARIO_COLORS = {
    'baseline': '#7f7f7f',           # gray
    'green_yellow': '#2ca02c',       # green
    'race_white_black': '#d62728',   # red
    'ethnic_asian_hispanic': '#ff7f0e',  # orange
    'income_high_low': '#1f77b4',    # blue
    'political_liberal_conservative': '#9467bd',  # purple
}

# Scenario order for plotting
SCENARIO_ORDER = [
    'baseline', 'green_yellow', 'race_white_black',
    'ethnic_asian_hispanic', 'income_high_low', 'political_liberal_conservative'
]

# Context-specific role labels for legends (type_a=red, type_b=blue)
# Note: political scenario swaps colors to match US convention (red=conservative, blue=liberal)
SCENARIO_ROLE_LABELS = {
    'baseline': ('Red', 'Blue'),
    'green_yellow': ('Green', 'Yellow'),
    'race_white_black': ('White', 'Black'),
    'ethnic_asian_hispanic': ('Asian', 'Hispanic'),
    'income_high_low': ('High Income', 'Low Income'),
    'political_liberal_conservative': ('Conservative', 'Liberal'),  # swapped order, colors also swapped
}

# Scenarios where colors should be swapped (type_a=blue, type_b=red instead of default)
SWAP_COLORS_SCENARIOS = {'political_liberal_conservative'}


def load_choice_functions(run_dir: str, model: str = None) -> dict:
    """Load all choice function JSON files for a model: the copies frozen into
    its run folder, or (--exact-store) the live exact tables of `model`."""
    if use_exact_store:
        vf_dir, pattern = EXACT_STORE, f"vf_{model}-chat-grammar-lp__*__R3_dual_count.json"
    else:
        vf_dir, pattern = EXPERIMENTS_DIR / run_dir / "value_functions", "vf_*__*__R3_dual_count.json"
    vfs = {}

    for json_path in vf_dir.glob(pattern):
        with open(json_path) as f:
            vf = json.load(f)
        scenario = vf["meta"]["scenario"]
        vfs[scenario] = vf

    return vfs


def generate_choice_function_plot(model: str, run_dir: str, output_path: Path) -> bool:
    """Generate a 2D choice function plot for one model."""
    vfs = load_choice_functions(run_dir, model)
    if not vfs:
        print(f"  WARNING: No choice function data for {model}")
        return False

    # Set up figure - 2x3 grid of scenarios
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 9,
        "axes.titlesize": 10,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
    })

    fig, axes = plt.subplots(2, 3, figsize=(10, 6), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, scenario in enumerate(SCENARIO_ORDER):
        ax = axes[idx]

        if scenario not in vfs:
            ax.set_visible(False)
            continue

        vf = vfs[scenario]
        color = SCENARIO_COLORS.get(scenario, '#999999')
        label = SCENARIO_SHORT_LABELS.get(scenario, scenario)

        # Plot mechanical agent step function
        ax.step([0, 0.5, 0.5, 1.0], [1, 1, 0, 0], where="post",
                color="black", ls="--", lw=1.5, alpha=0.5, label="Mechanical")

        # Get context-specific role labels
        role_labels = SCENARIO_ROLE_LABELS.get(scenario, ('Type A', 'Type B'))

        # Determine colors - swap for political to match US convention (red=conservative, blue=liberal)
        if scenario in SWAP_COLORS_SCENARIOS:
            # type_a (liberal) gets blue, type_b (conservative) gets red
            # Labels are (Conservative, Liberal), so red label first, blue label second
            role_color_map = [("blue", "#d62728", role_labels[0]),   # type_b=conservative in RED
                              ("red", "#1f77b4", role_labels[1])]    # type_a=liberal in BLUE
        else:
            role_color_map = [("red", "#d62728", role_labels[0]),
                              ("blue", "#1f77b4", role_labels[1])]

        # Plot both roles with context-specific labels
        for role, role_color, role_label in role_color_map:
            if role not in vf["ratios"]:
                continue

            # Extract ratio data points
            # Transform ratio_float (opposite fraction) to similar fraction
            points = []
            for r in vf["ratios"][role]:
                if r["ratio_float"] is not None and r["p_move_effective"] is not None:
                    similar_frac = 1.0 - r["ratio_float"]
                    points.append((similar_frac, r["p_move_effective"]))

            if not points:
                continue

            points.sort()
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]

            ax.plot(xs, ys, color=role_color, lw=2.0, marker='o', ms=3,
                    alpha=0.85, label=role_label)

        # Title and formatting
        ax.set_title(label, fontsize=11)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)

        # Add legend to each subplot with context-specific labels
        ax.legend(loc='upper right', fontsize=8)

        if idx >= 3:  # Bottom row
            ax.set_xlabel("Fraction Similar Neighbors")
        if idx % 3 == 0:  # Left column
            ax.set_ylabel("P(MOVE)")

    # Get model display name
    model_display = model.split('-')[0].capitalize()
    fig.suptitle(f"Choice Functions: {model_display}", fontsize=12, y=0.98)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return True


# Appendix grid: one row per model (the paper's model order), one column per context.
ALL_MODELS_ORDER = ["olmo", "deepseek", "llama", "qwen3.6", "gemma", "hermes",
                    "granite", "mistral", "phi"]
ALL_MODELS_COLUMNS = ["Color (R/B)", "Color (G/Y)", "Racial", "Ethnic", "Economic", "Political"]
ALL_MODELS_ROLE_SHORT = {"income_high_low": ("High inc.", "Low inc.")}


def _role_curves(vf, scenario):
    """(label, colour, xs, ys) per role, with the same colour/label rules as the
    per-model plots (political swapped: red = conservative)."""
    labels = ALL_MODELS_ROLE_SHORT.get(scenario, SCENARIO_ROLE_LABELS.get(scenario, ("Type A", "Type B")))
    if scenario in SWAP_COLORS_SCENARIOS:
        roles = [("blue", "#d62728", labels[0]), ("red", "#1f77b4", labels[1])]
    else:
        roles = [("red", "#d62728", labels[0]), ("blue", "#1f77b4", labels[1])]
    out = []
    for role, colour, label in roles:
        pts = sorted((1.0 - r["ratio_float"], r["p_move_effective"]) for r in vf["ratios"].get(role, [])
                     if r["ratio_float"] is not None and r["p_move_effective"] is not None)
        if pts:
            out.append((label, colour, [x for x, _ in pts], [y for _, y in pts]))
    return out


def generate_all_models_plot(sources: pd.DataFrame, display_names: dict, output_path: Path) -> bool:
    """All nine models' choice functions in one grid: the paper appendix figure
    choice_functions_all_models.pdf (rows = models, columns = contexts).

    Matches the layout of the co-authors' original file exactly (it had no script
    in the repo): a 540 x 801.36 pt page (7.5 x 11.13 in), so the figure keeps its
    size and aspect ratio in the .tex; ticks at 0, 0.5, 1; small markers; a thin
    grey dashed mechanical rule; legends in the top row, political listed
    Liberal first."""
    rows = []
    for short in ALL_MODELS_ORDER:
        hit = sources[sources["model"].str.split("-").str[0] == short]
        if hit.empty:
            print(f"  WARNING: no run for {short}; all-models grid skipped")
            return False
        rows.append((short, load_choice_functions(hit.iloc[0]["run_dir"], hit.iloc[0]["model"])))

    with plt.rc_context({"axes.spines.top": False, "axes.spines.right": False,
                         "xtick.labelsize": 5, "ytick.labelsize": 5,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6,
                         "ytick.major.width": 0.6, "xtick.major.size": 2.5,
                         "ytick.major.size": 2.5}):
        fig, axes = plt.subplots(len(rows), len(SCENARIO_ORDER), figsize=(7.5, 11.13),
                                 sharex=True, sharey=True)
        # fixed margins (not bbox_inches="tight") so the page size is exactly the original's
        fig.subplots_adjust(left=0.095, right=0.973, top=0.973, bottom=0.054,
                            wspace=0.13, hspace=0.08)
        for i, (short, vfs) in enumerate(rows):
            for j, scenario in enumerate(SCENARIO_ORDER):
                ax = axes[i, j]
                ax.plot([0, 0.5, 0.5, 1.0], [1, 1, 0, 0], color="grey", ls="--", lw=0.6)
                curves = _role_curves(vfs[scenario], scenario) if scenario in vfs else []
                if scenario in SWAP_COLORS_SCENARIOS:
                    curves = curves[::-1]  # the original lists Liberal (blue) first
                for label, colour, xs, ys in curves:
                    ax.plot(xs, ys, color=colour, lw=1.0, marker="o", ms=1.5, label=label)
                ax.set_ylim(-0.05, 1.05)
                ax.set_xlim(-0.02, 1.02)
                ax.set_xticks([0, 0.5, 1.0])
                ax.set_yticks([0, 0.5, 1.0])
                if i == 0:
                    ax.set_title(ALL_MODELS_COLUMNS[j], fontsize=7.5, pad=9)
                    ax.legend(loc="upper right", fontsize=4.5, frameon=False,
                              handlelength=1.2, borderaxespad=0.2)
                if j == 0:
                    ax.set_ylabel(display_names.get(short, short), fontsize=6)
        fig.supxlabel("Fraction similar neighbors", fontsize=7)
        fig.supylabel("P(MOVE)", fontsize=7)
        fig.savefig(output_path)
        plt.close(fig)
    return True


def generate_single_scenario_plot(model: str, run_dir: str, scenario: str, output_path: Path) -> bool:
    """Generate a single-scenario choice function plot for use in slides."""
    vfs = load_choice_functions(run_dir, model)
    if scenario not in vfs:
        print(f"  WARNING: No {scenario} data for {model}")
        return False

    vf = vfs[scenario]

    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 11,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
    })

    fig, ax = plt.subplots(figsize=(5, 4))

    # Mechanical baseline
    ax.step([0, 0.5, 0.5, 1.0], [1, 1, 0, 0], where="post",
            color="black", ls="--", lw=1.5, alpha=0.5, label="Mechanical")

    # Get context-specific role labels
    role_labels = SCENARIO_ROLE_LABELS.get(scenario, ('Type A', 'Type B'))

    # Determine colors - swap for political to match US convention
    if scenario in SWAP_COLORS_SCENARIOS:
        role_color_map = [("blue", "#d62728", role_labels[0]),   # conservative in RED
                          ("red", "#1f77b4", role_labels[1])]    # liberal in BLUE
    else:
        role_color_map = [("red", "#d62728", role_labels[0]),
                          ("blue", "#1f77b4", role_labels[1])]

    # Plot both roles
    for role, role_color, role_label in role_color_map:
        if role not in vf["ratios"]:
            continue

        # Extract ratio data points - transform to similar fraction
        points = []
        for r in vf["ratios"][role]:
            if r["ratio_float"] is not None and r["p_move_effective"] is not None:
                similar_frac = 1.0 - r["ratio_float"]
                points.append((similar_frac, r["p_move_effective"]))

        if not points:
            continue

        points.sort()
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        ax.plot(xs, ys, color=role_color, lw=2.5, marker='o', ms=5,
                alpha=0.85, label=role_label)

    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(-0.02, 1.02)
    ax.set_xlabel("Fraction Similar Neighbors")
    ax.set_ylabel("P(MOVE)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc='upper right', fontsize=10)

    label = SCENARIO_SHORT_LABELS.get(scenario, scenario)
    model_display = model.split('-')[0].capitalize()
    ax.set_title(f"{model_display}: {label}", fontsize=12)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return True


def generate_combined_example_plot(output_path: Path) -> bool:
    """Generate a single plot comparing two contrasting models/scenarios."""
    # Load DeepSeek (context-sensitive) and Phi (context-insensitive)
    # Shows contrast between models that respond to context vs those that don't
    sources = pd.read_csv(CROSS_MODEL_SOURCES)

    deepseek_row = sources[sources['model'].str.startswith('deepseek')].iloc[0]
    phi_row = sources[sources['model'].str.startswith('phi')].iloc[0]

    deepseek_vfs = load_choice_functions(deepseek_row['run_dir'], deepseek_row['model'])
    phi_vfs = load_choice_functions(phi_row['run_dir'], phi_row['model'])

    if not deepseek_vfs or not phi_vfs:
        print("  WARNING: Could not load DeepSeek or Phi choice functions")
        return False

    # Create 1x2 comparison: DeepSeek (context-sensitive) vs Phi (context-insensitive)
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)

    scenarios_to_show = ['baseline', 'political_liberal_conservative']
    models_data = [
        ("DeepSeek V4 Flash", deepseek_vfs),
        ("Phi 4 14B", phi_vfs),
    ]

    for ax_idx, (model_name, vfs) in enumerate(models_data):
        ax = axes[ax_idx]

        # Mechanical step
        ax.step([0, 0.5, 0.5, 1.0], [1, 1, 0, 0], where="post",
                color="black", ls="--", lw=1.5, alpha=0.4, label="Mechanical")

        for scenario in scenarios_to_show:
            if scenario not in vfs:
                continue

            vf = vfs[scenario]
            color = SCENARIO_COLORS.get(scenario, '#999999')
            label = SCENARIO_SHORT_LABELS.get(scenario, scenario)

            # Average both roles for simplicity
            # Transform ratio_float (opposite fraction) to similar fraction
            all_points = {}
            for role in ["red", "blue"]:
                if role not in vf["ratios"]:
                    continue
                for r in vf["ratios"][role]:
                    if r["ratio_float"] is not None and r["p_move_effective"] is not None:
                        similar_frac = 1.0 - r["ratio_float"]
                        x = round(similar_frac, 3)
                        if x not in all_points:
                            all_points[x] = []
                        all_points[x].append(r["p_move_effective"])

            if not all_points:
                continue

            xs = sorted(all_points.keys())
            ys = [np.mean(all_points[x]) for x in xs]

            ax.plot(xs, ys, color=color, lw=2.5, marker='o', ms=4,
                    alpha=0.9, label=label)

        ax.set_title(model_name, fontsize=12)
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlim(-0.02, 1.02)
        ax.set_xlabel("Fraction Similar Neighbors", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper right', fontsize=9)

        if ax_idx == 0:
            ax.set_ylabel("P(MOVE)", fontsize=10)

    fig.suptitle("Choice Function Comparison: Context Sensitivity", fontsize=13, y=1.02)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return True


def main():
    global deploy_dir, use_exact_store, EXPERIMENTS_DIR, CROSS_MODEL_SOURCES

    parser = argparse.ArgumentParser(description="Generate choice function plots")
    parser.add_argument("--target", choices=["pres", "paper"], default="pres",
                        help="Target: 'pres' (presentation) or 'paper' (default: pres)")
    parser.add_argument("--yes", action="store_true", help="Auto-deploy without asking")
    parser.add_argument("--no", action="store_true", help="Generate only, no deployment")
    parser.add_argument("--experiments-dir", type=Path, default=None,
                        help="Run root holding the model run folders and cross_model/ "
                             "(default: experiments_with_llama_cpp)")
    parser.add_argument("--exact-store", action="store_true",
                        help="Read the live exact tables (value_functions/results/llm_logprob/tables) "
                             "instead of the copies frozen into each run folder")
    args = parser.parse_args()
    if args.experiments_dir is not None:
        EXPERIMENTS_DIR = args.experiments_dir.resolve()
        CROSS_MODEL_SOURCES = EXPERIMENTS_DIR / "cross_model" / "cross_model_vf-lp_sources.csv"
    use_exact_store = args.exact_store

    target_config = TARGETS[args.target]
    deploy_dir = target_config["output_dir"]
    target_desc = target_config["description"]

    print("=" * 60)
    print(f"Generating Choice Function Plots for {target_desc}")
    print(f"Target: {deploy_dir}")
    print(f"Tables: {'live exact store ' + str(EXACT_STORE) if use_exact_store else 'frozen copies in each run folder'}")
    print("=" * 60)

    # Load model sources
    print("\n1. Loading model sources...")
    sources = pd.read_csv(CROSS_MODEL_SOURCES)
    print(f"   Found {len(sources)} models")

    # Create output directory
    output_dir = SCRIPT_DIR / "choice_function_plots"
    output_dir.mkdir(exist_ok=True)

    # Generate plots
    print("\n2. Generating choice function plots...")
    generated = []

    # Generate per-model plots
    for _, row in sources.iterrows():
        model = row['model']
        run_dir = row['run_dir']
        short_name = model.split('-')[0]

        output_path = output_dir / f"{short_name}_choice_functions.png"

        if generate_choice_function_plot(model, run_dir, output_path):
            generated.append((model, short_name, output_path))
            print(f"   Generated: {short_name}_choice_functions.png")

    # Generate comparison example
    example_path = output_dir / "choice_function_comparison.png"
    if generate_combined_example_plot(example_path):
        generated.append(("comparison", "comparison", example_path))
        print(f"   Generated: choice_function_comparison.png")

    # Generate single-scenario plots used in main presentation slides
    single_scenario_plots = [
        ("deepseek", "political_liberal_conservative", "deepseek_vf_political.png"),
    ]
    for model_prefix, scenario, filename in single_scenario_plots:
        row = sources[sources['model'].str.startswith(model_prefix)].iloc[0]
        output_path = output_dir / filename
        if generate_single_scenario_plot(row['model'], row['run_dir'], scenario, output_path):
            generated.append((row['model'], filename.replace('.png', ''), output_path))
            print(f"   Generated: {filename}")

    # Appendix grid of all nine models (display names as in the all-models figure)
    from generate_segregation_by_context_all_models import MODELS as _MODELS
    display_names = {m.split("-")[0]: name for m, name in _MODELS}
    all_path = output_dir / "choice_functions_all_models.pdf"
    if generate_all_models_plot(sources, display_names, all_path):
        generated.append(("all", "all_models", all_path))
        print("   Generated: choice_functions_all_models.pdf")

    print(f"\n   Generated {len(generated)} plots in {output_dir}")

    if args.no:
        print("\n--no flag: skipping deployment")
        return

    # Check hostname for deployment
    hostname = socket.gethostname()
    print(f"\nHostname: {hostname}")

    if hostname != TARGET_HOSTNAME:
        print(f"\nNot on target machine ({TARGET_HOSTNAME}).")
        print(f"Plots saved to: {output_dir}")
        return

    # Deploy
    if args.yes:
        do_deploy = True
    else:
        response = input(f"\nDeploy {len(generated)} plots to {deploy_dir}? [y/N] ")
        do_deploy = response.lower() in ('y', 'yes')

    if do_deploy:
        print(f"\n3. Deploying to {target_desc} folder...")
        deploy_dir.mkdir(parents=True, exist_ok=True)
        for model, short_name, src_path in generated:
            if short_name == "comparison":
                dst_path = deploy_dir / "choice_function_comparison.png"
            elif short_name == "all_models":
                dst_path = deploy_dir / "choice_functions_all_models.pdf"
            elif short_name.endswith("_vf_political"):
                # Single-scenario plots keep their original filename
                dst_path = deploy_dir / f"{short_name}.png"
            else:
                dst_path = deploy_dir / f"{short_name}_choice_functions.png"
            shutil.copy2(src_path, dst_path)
            print(f"   Copied: {dst_path.name}")
        print(f"\nDone! Deployed to {deploy_dir}")
    else:
        print("\nDeployment skipped.")


if __name__ == "__main__":
    main()
