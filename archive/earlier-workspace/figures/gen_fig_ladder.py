"""Figure: what transfers across datasets, and what does not.

Left: the subject-paired gain of each crossing, measured separately on two
datasets. The magnitudes scatter wildly -- the split crossing is worth twelve
points on nine subjects and one on a hundred and five -- so no single number
generalizes.

Right: the between-subject spread each crossing leaves behind. Here the two
datasets agree: only the split crossing moves it, and it moves it far. The
signature, not the magnitude, is the portable quantity.
"""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures.ladder_io import (  # noqa: E402
    RUNG_LABELS, RUNG_ORDER, load_ladder, paired_effect,
)
from figures.paper_plot_style import COLORS, save_fig  # noqa: E402

DATASETS = (
    ("2a (9)", COLORS["blue"], "o"),
    ("2014-002 (14)", COLORS["green"], "^"),
    ("PhysionetMI (105)", COLORS["vermillion"], "s"),
)


def _summarize(pattern, base):
    ladder = load_ladder(pattern, base)
    missing = [r for r in RUNG_ORDER if r not in ladder]
    if missing:
        raise ValueError(f"incomplete ladder for {pattern}: missing {missing}")
    clean = ladder["CLEAN"]
    clean_sd = st.pstdev(list(clean.values()))
    out = {}
    for rung in RUNG_ORDER:
        means = list(ladder[rung].values())
        entry = {"spread": st.pstdev(means) / clean_sd}
        if rung != "CLEAN":
            entry["effect"] = paired_effect(ladder[rung], clean)
        out[rung] = entry
    return out


def build_figure(specs, output_dir):
    summaries = [_summarize(pattern, base) for _, pattern, base in specs]
    rungs = [r for r in RUNG_ORDER if r != "CLEAN"]

    fig, (ax_effect, ax_spread) = plt.subplots(
        1, 2, figsize=(7.1, 2.5), gridspec_kw={"width_ratios": [1.3, 1.0]})

    offsets = (0.22, 0.0, -0.22)
    for (label, color, marker), summary, dy in zip(DATASETS, summaries, offsets):
        ypos = [len(rungs) - 1 - i + dy for i in range(len(rungs))]
        for y, rung in zip(ypos, rungs):
            eff = summary[rung]["effect"]
            ax_effect.plot([eff["low"] * 100, eff["high"] * 100], [y, y],
                           color=color, linewidth=1.3, solid_capstyle="butt", zorder=2)
            ax_effect.plot(eff["delta"] * 100, y, marker, color=color,
                           markersize=4.5, zorder=3,
                           label=label if rung == rungs[0] else None)

    ax_effect.axvline(0.0, color="0.6", linewidth=0.8, zorder=1)
    ax_effect.set_yticks(range(len(rungs) - 1, -1, -1))
    ax_effect.set_yticklabels([RUNG_LABELS[r] for r in rungs])
    ax_effect.set_xlabel("subject-paired gain (pp)")
    ax_effect.set_title("Magnitude does not transfer", loc="left")
    ax_effect.set_ylim(-0.7, len(rungs) - 0.3)
    ax_effect.legend(frameon=False, fontsize=7.5, loc="lower right", handlelength=1.2)

    order = ["CLEAN"] + rungs
    width = 0.21
    for (label, color, marker), summary, dy in zip(DATASETS, summaries, offsets):
        ypos = [len(order) - 1 - i + dy for i in range(len(order))]
        ax_spread.barh(ypos, [summary[r]["spread"] for r in order],
                       color=color, height=width, zorder=2, label=label)
    ax_spread.axvline(1.0, color="0.6", linewidth=0.8, linestyle="--", zorder=1)
    ax_spread.set_yticks(range(len(order) - 1, -1, -1))
    ax_spread.set_yticklabels([RUNG_LABELS[r] for r in order])
    ax_spread.set_xlabel("spread relative to clean arm")
    ax_spread.set_title("The signature does", loc="left")
    ax_spread.set_ylim(-0.7, len(order) - 0.3)

    fig.tight_layout()
    return save_fig(fig, "fig_ladder", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-2a", default="results/ladder_logs/*.json")
    parser.add_argument("--base-2a", default="within_trial_global")
    parser.add_argument("--logs-002", default="results/ladder_logs_002/*.json")
    parser.add_argument("--logs-phys", default="results/ladder_logs_physionet/*.json")
    parser.add_argument("--base-phys", default="within_trial_global")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()
    build_figure(
        [("2a", args.logs_2a, args.base_2a),
         ("002", args.logs_002, "within_trial_global"),
         ("phys", args.logs_phys, args.base_phys)],
        args.output_dir,
    )


if __name__ == "__main__":
    main()
