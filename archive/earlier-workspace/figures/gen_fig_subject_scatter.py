"""Figure: per-subject accuracy under the clean arm and under each crossing.

The paired intervals in the ladder figure are summaries; this shows the raw
subject-level structure behind them. The clean arm spans roughly 0.26 to 0.68
across the nine held-out subjects -- that heterogeneity is the finding a
cross-subject protocol is supposed to expose. The split arm compresses every
subject onto a narrow band, which is why its interval looks so much tighter.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures.ladder_io import RUNG_LABELS, RUNG_ORDER, load_ladder  # noqa: E402
from figures.paper_plot_style import COLORS, save_fig  # noqa: E402


def build_figure(pattern, base, output_dir):
    ladder = load_ladder(pattern, base)
    clean = ladder["CLEAN"]
    subjects = sorted(clean, key=lambda s: clean[s])
    xs = range(len(subjects))

    fig, ax = plt.subplots(figsize=(3.4, 2.5))
    styles = {
        "CLEAN": (COLORS["black"], "o", "-", 1.4),
        "SPLIT": (COLORS["vermillion"], "s", "-", 1.4),
        "SEL": (COLORS["orange"], "^", ":", 1.0),
    }
    for rung in ("CLEAN", "SEL", "SPLIT"):
        if rung not in ladder:
            continue
        color, marker, linestyle, width = styles[rung]
        ax.plot(list(xs), [ladder[rung][s] for s in subjects],
                marker=marker, color=color, linestyle=linestyle,
                linewidth=width, markersize=4, label=RUNG_LABELS[rung])

    ax.axhline(0.25, color="0.6", linewidth=0.8, linestyle="--")
    ax.annotate("chance", xy=(0, 0.25), xytext=(0, 3),
                textcoords="offset points", fontsize=8, color="0.4")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(subjects)
    ax.set_xlabel("held-out subject (ordered by clean accuracy)")
    ax.set_ylabel("accuracy")
    ax.legend(frameon=False, loc="upper left", handlelength=1.6)
    fig.tight_layout()
    return save_fig(fig, "fig_subject_spread", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs", default="results/ladder_logs/*.json")
    parser.add_argument("--base", default="within_trial_global")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()
    build_figure(args.logs, args.base, args.output_dir)


if __name__ == "__main__":
    main()
