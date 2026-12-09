"""Generate Fig. 3 from paired subject effects in a schema-v2 manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manifest_io import (  # noqa: E402
    factorization_subject_means,
    load_manifest_logs,
    require_complete_factorization,
    sort_subjects,
)
from paper_plot_style import COLORS, FONT_SIZE, plt, save_fig  # noqa: E402


def paired_effects(subject_means):
    subjects = sort_subjects(subject_means[(False, False)])
    b1, b2, interaction = [], [], []
    for subject in subjects:
        ff = subject_means[(False, False)][subject]
        ft = subject_means[(False, True)][subject]
        tf = subject_means[(True, False)][subject]
        tt = subject_means[(True, True)][subject]
        b1.append(0.5 * ((tf - ff) + (tt - ft)))
        b2.append(0.5 * ((ft - ff) + (tt - tf)))
        interaction.append(tt - tf - ft + ff)
    return [b1, b2, interaction]


def build_figure(results_dir, output_dir):
    _, logs = load_manifest_logs(
        results_dir,
        dataset="BNCI2014_001",
        variant="eegnet",
        weighting="equal",
    )
    audit_logs = [
        log for log in logs
        if log["protocol"]["normalization_mode"]
        in {"within_trial", "outer_train_scaler"}
    ]
    subject_means = factorization_subject_means(require_complete_factorization(audit_logs))
    data = paired_effects(subject_means)
    labels = [
        "B1\n(held-out selection)",
        "B2\n(normalization regime)",
        "B1 x B2\n(interaction)",
    ]

    fig, ax = plt.subplots(figsize=(4.5, 3.0))
    parts = ax.violinplot(
        data, positions=[0, 1, 2], widths=0.7, showmeans=False, showextrema=False
    )
    for body, color in zip(
        parts["bodies"], [COLORS["orange"], COLORS["skyblue"], COLORS["green"]]
    ):
        body.set_facecolor(color)
        body.set_alpha(0.35)
        body.set_edgecolor("black")
        body.set_linewidth(0.5)

    rng = np.random.default_rng(1)
    for index, values in enumerate(data):
        ax.scatter(
            index + rng.uniform(-0.08, 0.08, size=len(values)),
            values,
            color="black",
            s=14,
            alpha=0.75,
            zorder=3,
            edgecolor="white",
            linewidth=0.4,
        )
        average = float(np.mean(values))
        ax.hlines(average, index - 0.25, index + 0.25, color="black", linewidth=1.3, zorder=4)
        ax.text(index + 0.30, average, f"{average:+.3f}", va="center", fontsize=FONT_SIZE - 1)

    all_values = [value for values in data for value in values]
    margin = max(0.01, 0.12 * (max(all_values) - min(all_values)))
    ax.axhline(0, color="gray", linewidth=0.6, linestyle="--", alpha=0.7)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel("Subject-level effect on mean accuracy")
    ax.set_ylim(min(all_values) - margin, max(all_values) + margin)
    fig.tight_layout()
    return save_fig(fig, "fig3_paired_effects", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", default=str(ROOT / "figures"))
    args = parser.parse_args()
    build_figure(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
