#!/usr/bin/env python3
"""
Generate segregation-by-context plots with scenarios sorted by mean DI.

For each model, sorts scenarios from lowest to highest segregation,
helping readers understand the ordering visually.

Outputs to target folder (pres: pics/, paper: figs/)

Usage:
    python generate_sorted_segregation_plots.py                    # Interactive, deploy to pres (default)
    python generate_sorted_segregation_plots.py --target paper     # Deploy to paper/figs
    python generate_sorted_segregation_plots.py --yes              # Auto-deploy
    python generate_sorted_segregation_plots.py --no               # Generate only, no deploy
"""

import argparse
import shutil
import socket
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Paths
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from analysis_tools.plot_style import chance_di, chance_line, paper_violin_box  # noqa: E402
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments_with_llama_cpp"
CROSS_MODEL_SOURCES = EXPERIMENTS_DIR / "cross_model" / "cross_model_vf-lp_sources.csv"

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
    # same wording as the all-models figure (generate_segregation_by_context_all_models.py);
    # the 10k roll-ups key the red/blue control as 'llm_baseline', so both keys map
    'baseline': 'Color (R/B)',
    'llm_baseline': 'Color (R/B)',
    'green_yellow': 'Color (G/Y)',
    'race_white_black': r'$\bf{Racial}$',
    'ethnic_asian_hispanic': 'Ethnic',
    'income_high_low': r'$\bf{Economic}$',
    'political_liberal_conservative': r'$\bf{Political}$',
}

# Colors for scenarios (consistent with original)
SCENARIO_COLORS = {
    'baseline': '#7f7f7f',           # gray
    'llm_baseline': '#7f7f7f',       # gray (same control, 10k roll-up key)
    'green_yellow': '#2ca02c',       # green
    'race_white_black': '#d62728',   # red
    'ethnic_asian_hispanic': '#ff7f0e',  # orange
    'income_high_low': '#1f77b4',    # blue
    'political_liberal_conservative': '#9467bd',  # purple
}


def load_model_data(run_dir: str) -> pd.DataFrame:
    """Load run_summary data for a model."""
    summary_path = EXPERIMENTS_DIR / run_dir / "analysis" / "run_summary_by_run_all_scenarios.csv"
    if summary_path.exists():
        return pd.read_csv(summary_path)
    return pd.DataFrame()


def generate_sorted_plot(model: str, run_dir: str, output_path: Path) -> bool:
    """Generate a sorted segregation plot for one model."""
    df = load_model_data(run_dir)
    if df.empty:
        print(f"  WARNING: No data for {model}")
        return False

    # Compute mean DI per scenario
    scenario_means = df.groupby('scenario')['dissimilarity_index'].mean().sort_values()

    # Prepare data in sorted order
    plot_data = []
    plot_labels = []
    plot_colors = []
    plot_keys = []

    for scenario in scenario_means.index:
        vals = df[df['scenario'] == scenario]['dissimilarity_index'].values
        if len(vals) > 0:
            plot_data.append(vals)
            plot_labels.append(SCENARIO_SHORT_LABELS.get(scenario, scenario))
            plot_colors.append(SCENARIO_COLORS.get(scenario, '#999999'))
            plot_keys.append(scenario)

    if not plot_data:
        print(f"  WARNING: No valid scenarios for {model}")
        return False

    # Set up figure with publication style
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 11,
        "axes.titlesize": 12,
        "xtick.labelsize": 9,
        "ytick.labelsize": 10,
    })

    fig, ax = plt.subplots(figsize=(5.5, 4))

    positions = np.arange(len(plot_labels))

    # Violin + box in the paper figure's style, dotted random-placement line
    paper_violin_box(ax, plot_data, positions, plot_colors)
    chance = chance_di(EXPERIMENTS_DIR / run_dir)
    chance_line(ax, chance, label=f'Random baseline ({chance:.3f})')

    # Formatting
    ax.set_xticks(positions)
    ax.set_xticklabels(plot_labels, rotation=25, ha='right')
    ax.set_ylabel('Dissimilarity Index')
    ax.set_xlabel('Context (sorted low → high)')
    ax.grid(True, axis='y', alpha=0.25)
    ax.grid(False, axis='x')  # no vertical lines through the violins, as in the paper figure
    ax.set_ylim(0, 1.0)       # the paper figure's fixed DI scale, so models compare by eye
    ax.legend(loc='upper left', fontsize=8)
    sns.despine(ax=ax)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

    return True


def main():
    global deploy_dir, EXPERIMENTS_DIR, CROSS_MODEL_SOURCES

    parser = argparse.ArgumentParser(description="Generate sorted segregation plots")
    parser.add_argument("--target", choices=["pres", "paper"], default="pres",
                        help="Target: 'pres' (presentation) or 'paper' (default: pres)")
    parser.add_argument("--yes", action="store_true", help="Auto-deploy without asking")
    parser.add_argument("--no", action="store_true", help="Generate only, no deployment")
    parser.add_argument("--experiments-dir", type=Path, default=None,
                        help="Run root holding the model run folders and cross_model/ "
                             "(default: experiments_with_llama_cpp)")
    args = parser.parse_args()
    if args.experiments_dir is not None:
        EXPERIMENTS_DIR = args.experiments_dir.resolve()
        CROSS_MODEL_SOURCES = EXPERIMENTS_DIR / "cross_model" / "cross_model_vf-lp_sources.csv"

    target_config = TARGETS[args.target]
    deploy_dir = target_config["output_dir"]
    target_desc = target_config["description"]

    print("=" * 60)
    print(f"Generating Sorted Segregation Plots for {target_desc}")
    print(f"Target: {deploy_dir}")
    print("=" * 60)

    # Load model sources
    print("\n1. Loading model sources...")
    sources = pd.read_csv(CROSS_MODEL_SOURCES)
    print(f"   Found {len(sources)} models")

    # Create output directory
    output_dir = SCRIPT_DIR / "sorted_plots"
    output_dir.mkdir(exist_ok=True)

    # Generate plots
    print("\n2. Generating sorted plots...")
    generated = []
    for _, row in sources.iterrows():
        model = row['model']
        run_dir = row['run_dir']
        short_name = model.split('-')[0]

        output_path = output_dir / f"{short_name}_segregation_sorted.png"

        if generate_sorted_plot(model, run_dir, output_path):
            generated.append((model, short_name, output_path))
            print(f"   Generated: {short_name}_segregation_sorted.png")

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
            dst_path = deploy_dir / f"{short_name}_segregation_sorted.png"
            shutil.copy2(src_path, dst_path)
            print(f"   Copied: {dst_path.name}")
        print(f"\nDone! Deployed to {deploy_dir}")
    else:
        print("\nDeployment skipped.")


if __name__ == "__main__":
    main()
