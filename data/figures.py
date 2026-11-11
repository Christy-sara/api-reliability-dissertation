"""
figures.py - the charts for the results chapter. Called by analysis.py (do not run it on its own).
It reads the CSV tables that analysis.py has just written, so the charts always match the tables.

Colour = documentation condition (same colour in every chart):
  blue = no documentation, orange = RAG (realistic retrieval), green = oracle (perfect documentation)
Thin bars show the 95% interval over APIs (a cluster bootstrap, see analysis.py).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

COLORS = {"no_rag": "#2a78d6", "rag": "#eb6834", "oracle": "#1baf7a"}
LABELS = {"no_rag": "No documentation", "rag": "RAG (top 3 retrieved)", "oracle": "Perfect documentation"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
CONDITIONS = ["no_rag", "rag", "oracle"]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _bars(ax, groups, series_value, ylabel, ylim):
    """groups: x labels. series_value(cond, group) -> (value, lo, hi) as fractions."""
    x = np.arange(len(groups))
    w = 0.26
    for i, cond in enumerate(CONDITIONS):
        vals, los, his = zip(*[series_value(cond, g) for g in groups])
        vals, los, his = np.array(vals) * 100, np.array(los) * 100, np.array(his) * 100
        pos = x + (i - 1) * (w + 0.015)
        ax.bar(pos, vals, w, color=COLORS[cond], edgecolor="white", linewidth=1.2, label=LABELS[cond], zorder=2)
        ax.errorbar(pos, vals, yerr=[np.clip(vals - los, 0, None), np.clip(his - vals, 0, None)],
                    fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels(["All 4\npooled" if g.startswith("ALL") else g.replace(":", "\n") for g in groups])
    ax.set_ylim(*ylim)
    ax.set_yticks(np.arange(0, ylim[1], 20))
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)
    _style(ax)


def _two_panels(title, fn_by_dataset, ylabel, ylim, groups_fn, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
    for ax, ds in zip(axes, ("A", "B")):
        groups, getter = groups_fn(ds)
        _bars(ax, groups, getter, ylabel if ds == "A" else "", ylim)
        ax.set_title(fn_by_dataset[ds], loc="left", fontsize=10.5, color=INK, pad=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=9, labelcolor=INK2)
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0.07, 1, 0.94))
    fig.savefig(path, dpi=200, facecolor="white")
    plt.close(fig)


def make_all(out_dir, models):
    out_dir = Path(out_dir)
    t1 = pd.read_csv(out_dir / "t1_main.csv")
    t2 = pd.read_csv(out_dir / "t2_by_type.csv")
    names = {"A": "Dataset A (API-Bank wording)", "B": "Dataset B (natural wording)"}

    def main_getter(metric):
        def groups_fn(ds):
            sub = t1[(t1["dataset"] == ds) & (t1["metric"] == metric)].set_index(["model", "condition"])
            order = [m for m in models] + ["ALL (4 models pooled)"]
            order = [m for m in order if (m, "rag") in sub.index]

            def getter(cond, g):
                r = sub.loc[(g, cond)]
                return r["value"], r["lo"], r["hi"]
            return order, getter
        return groups_fn

    _two_panels("Invented values: share of incomplete requests where the model made up a value (lower is better)",
                names, "Invented a value (%)", (0, 75), main_getter("invented"), out_dir / "figure_1_invented.png")
    _two_panels("API selection: share of requests where the correct API was chosen",
                names, "Correct API (%)", (0, 112), main_getter("api_ok"), out_dir / "figure_2_api_selection.png")

    def type_getter(ds):
        sub = t2[(t2["dataset"] == ds) & (t2["metric"] == "ask_exact") & (t2["model"] == "ALL (4 models pooled)")]
        sub = sub.set_index(["type", "condition"])

        def getter(cond, g):
            r = sub.loc[(g, cond)]
            return r["value"], r["lo"], r["hi"]
        return ["missing", "ambiguous"], getter

    _two_panels("Asked about exactly the right item (strict), 4 models pooled: missing vs ambiguous requests",
                names, "Asked about the right item (%)", (0, 112), type_getter, out_dir / "figure_3_missing_vs_ambiguous.png")