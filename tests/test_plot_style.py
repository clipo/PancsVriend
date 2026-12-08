"""plot_style helpers: the paper-style violin + box and chance line, the
y-axis chance marker (cross-model charts), and the presence of every helper
the analysis scripts import."""

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "analysis_tools"))
import plot_style  # noqa: E402


def test_every_helper_the_scripts_import_exists():
    for name in ("paper_violin_box", "chance_line", "chance_di", "chance_levels",
                 "step_stats_forward_filled", "steps_to_fraction_of_final",
                 "mark_chance_on_axis", "tukey_outliers", "read_di_by_scenario"):
        assert callable(getattr(plot_style, name)), name


def test_tukey_outliers_are_the_box_plot_fliers():
    rng = np.random.default_rng(0)
    vals = np.concatenate([rng.normal(0, 1, 1000), [8.0, -7.5]])
    out = plot_style.tukey_outliers(vals)
    q1, q3 = np.percentile(vals, [25, 75])
    span = 1.5 * (q3 - q1)
    assert set(out) == set(vals[(vals < q1 - span) | (vals > q3 + span)])
    assert 8.0 in out and -7.5 in out
    assert len(plot_style.tukey_outliers([1.0, 2.0])) == 0     # too few to define a box


def test_chance_marker_labels_the_axis_unless_a_major_tick_is_there():
    fig, ax = plt.subplots()
    ax.set_ylim(0, 0.85)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    plot_style.mark_chance_on_axis(ax, 0.125)
    assert [t.get_text() for t in ax.get_yticklabels(minor=True)] == ["chance"]
    assert any(len(l.get_xdata()) == 1 for l in ax.lines)      # the triangle

    fig2, ax2 = plt.subplots()
    ax2.set_ylim(0.4, 1.0)
    ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    plot_style.mark_chance_on_axis(ax2, 0.5)                    # share's chance level
    assert ax2.get_yticklabels(minor=True) == [] or \
        all(t.get_text() == "" for t in ax2.get_yticklabels(minor=True))
    assert any(len(l.get_xdata()) == 1 for l in ax2.lines)     # marker still drawn

    fig3, ax3 = plt.subplots()
    plot_style.mark_chance_on_axis(ax3, None)                   # no chance level known
    assert len(ax3.lines) == 0
    plt.close("all")


def test_paper_style_helpers_match_the_paper_figure():
    """paper_violin_box: white boxes with black edges; chance_line: one dotted
    black horizontal line at the value (generate_segregation_by_context_all_models.py)."""
    fig, ax = plt.subplots()
    rng = np.random.default_rng(2)
    parts, bp = plot_style.paper_violin_box(ax, [rng.normal(0.5, 0.1, 300)] * 2, [1, 2],
                                        ["#1f77b4", "#d62728"])
    assert all(b.get_facecolor()[:3] == (1.0, 1.0, 1.0) for b in bp["boxes"])
    assert set(ax.collections) == set(parts["bodies"])        # violins only, no run points
    n_lines = len(ax.lines)                                   # the box plot's own lines
    plot_style.chance_line(ax, None)                            # unknown level: nothing drawn
    assert len(ax.lines) == n_lines
    plot_style.chance_line(ax, 0.125, label="Random baseline")
    line = ax.lines[-1]
    assert list(line.get_ydata()) == [0.125, 0.125] and line.get_color() == "black"
    assert line.get_linestyle() != "-"                          # dotted, not solid
    plt.close(fig)


def test_chance_line_is_dotted_for_violins_and_heavier_dashed_for_line_plots():
    fig, ax = plt.subplots()
    plot_style.chance_line(ax, 0.125)
    plot_style.chance_line(ax, 0.125, dashed=True)
    dotted, dashed = ax.lines[-2], ax.lines[-1]
    assert dashed.get_linewidth() > dotted.get_linewidth()
    assert dashed.get_zorder() > dotted.get_zorder()          # drawn over the CI bands
    plt.close(fig)


def test_chance_line_stays_inside_the_axes():
    """axhline does not autoscale: data well above chance must not hide the line."""
    fig, ax = plt.subplots()
    ax.plot([0, 1], [0.4, 0.9])
    plot_style.chance_line(ax, 0.125)
    lo, hi = ax.get_ylim()
    assert lo < 0.125 < hi
    plt.close(fig)
