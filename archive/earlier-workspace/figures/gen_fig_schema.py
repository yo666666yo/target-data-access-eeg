"""Figure: what each rung lets through.

The paper's contribution is the measurement design, but the design otherwise
exists only as a bulleted list. Readers skim titles, abstracts and figures, so
this makes the abstraction visible: five rows, one per rung, showing which of
three channels of information reach the model from the held-out subject.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures.paper_plot_style import COLORS, save_fig  # noqa: E402

# rung, (signals-own, signals-pooled, labels, labelled training trials)
RUNGS = [
    ("CLEAN", (0, 0, 0, 0)),
    ("POOL",  (0, 1, 0, 0)),
    ("ALIGN", (1, 0, 0, 0)),
    ("SEL",   (0, 0, 1, 0)),
    ("SPLIT", (0, 0, 1, 1)),
]
CHANNELS = ["own\nsignals", "pooled\nstatistics", "labels", "labelled\ntrain trials"]
# Colour marks the kind of information, not the rung, so the reader sees the
# semantic axis (signals -> labels -> labelled data) without reading the caption.
CHANNEL_COLOR = [COLORS["skyblue"], COLORS["skyblue"],
                 COLORS["orange"], COLORS["vermillion"]]


def build_figure(output_dir):
    fig, ax = plt.subplots(figsize=(3.4, 1.65))
    n_rows, n_cols = len(RUNGS), len(CHANNELS)

    for r, (label, flags) in enumerate(RUNGS):
        y = n_rows - 1 - r
        for c, on in enumerate(flags):
            ax.add_patch(Rectangle(
                (c, y - 0.34), 0.86, 0.68,
                facecolor=CHANNEL_COLOR[c] if on else "none",
                edgecolor="0.75" if not on else CHANNEL_COLOR[c],
                linewidth=0.7, zorder=2))
        ax.text(-0.22, y, label, ha="right", va="center", fontsize=7.4)

    for c, name in enumerate(CHANNELS):
        ax.text(c + 0.43, n_rows - 0.35, name, ha="center", va="bottom",
                fontsize=6.6, color="0.25", linespacing=0.95)

    ax.set_xlim(-2.35, n_cols + 0.05)
    ax.set_ylim(-0.5, n_rows + 0.55)
    ax.axis("off")
    # No in-figure legend: it duplicated the caption and, once the figure was
    # flattened to fit the column, overlapped the bottom row of cells.
    fig.tight_layout(pad=0.2)
    return save_fig(fig, "fig_schema", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="figures")
    build_figure(parser.parse_args().output_dir)


if __name__ == "__main__":
    main()
