"""Generate Fig. 1 from a validated schema-v2 factorization manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from manifest_io import (  # noqa: E402
    FACTORIZATION_CELLS,
    factorization_subject_means,
    load_manifest_logs,
    require_complete_factorization,
    sort_subjects,
)
from paper_plot_style import COLORS, FONT_SIZE, plt, save_fig  # noqa: E402


def paired_p_value(values):
    """Return a two-sided one-sample paired-effect p-value when SciPy exists."""

    if len(values) < 2:
        return None
    try:
        from scipy import stats
    except ImportError:
        return None
    return float(stats.ttest_1samp(values, 0.0).pvalue)


def effect_summary(subject_means):
    subjects = sort_subjects(subject_means[(False, False)])
    b1, b2 = [], []
    for subject in subjects:
        ff = subject_means[(False, False)][subject]
        ft = subject_means[(False, True)][subject]
        tf = subject_means[(True, False)][subject]
        tt = subject_means[(True, True)][subject]
        b1.append(0.5 * ((tf - ff) + (tt - ft)))
        b2.append(0.5 * ((ft - ff) + (tt - tf)))
    return float(np.mean(b1)), paired_p_value(b1), float(np.mean(b2)), paired_p_value(b2)


def format_effect(name, value, p_value):
    suffix = "p=n/a" if p_value is None else f"p={p_value:.3g}"
    return f"{name}: {value:+.3f} ({suffix})"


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
    by_cell = require_complete_factorization(audit_logs)
    subject_means = factorization_subject_means(by_cell)

    means = [float(np.mean([log["mean_metric"] for log in by_cell[cell]]))
             for cell in FACTORIZATION_CELLS]
    stds = [
        float(np.std([log["mean_metric"] for log in by_cell[cell]], ddof=1))
        if len(by_cell[cell]) > 1 else 0.0
        for cell in FACTORIZATION_CELLS
    ]
    b1, b1_p, b2, b2_p = effect_summary(subject_means)

    labels = [
        "Corrected\n(neither)",
        "+B2 only\n(scaler regime)",
        "+B1 only\n(held-out selection)",
        "Legacy\n(B1+B2)",
    ]
    colors = [COLORS["blue"], COLORS["skyblue"], COLORS["orange"], COLORS["vermillion"]]
    fig, ax = plt.subplots(figsize=(5.0, 3.45))
    x = np.arange(len(FACTORIZATION_CELLS))
    ax.bar(
        x,
        means,
        yerr=stds,
        capsize=3,
        color=colors,
        edgecolor="black",
        linewidth=0.6,
        zorder=2,
        width=0.58,
    )

    rng = np.random.default_rng(0)
    for index, cell in enumerate(FACTORIZATION_CELLS):
        subjects = sort_subjects(subject_means[cell])
        values = [subject_means[cell][subject] for subject in subjects]
        ax.scatter(
            x[index] + rng.uniform(-0.12, 0.12, size=len(values)),
            values,
            color="black",
            s=11,
            alpha=0.55,
            zorder=3,
            edgecolor="white",
            linewidth=0.35,
        )
        ax.text(
            x[index], means[index] + stds[index] + 0.007, f"{means[index]:.3f}",
            ha="center", va="bottom", fontsize=FONT_SIZE - 1,
        )

    all_values = [value for values in subject_means.values() for value in values.values()]
    top = max(max(means), max(all_values)) + 0.14
    first_arrow = top - 0.045
    second_arrow = top - 0.09
    ax.annotate(
        "", xy=(0, first_arrow), xytext=(2, first_arrow),
        arrowprops=dict(arrowstyle="<->", color=COLORS["orange"], lw=1.1),
    )
    ax.text(
        1, first_arrow + 0.006, format_effect("B1", b1, b1_p),
        ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=COLORS["orange"],
    )
    ax.annotate(
        "", xy=(0, second_arrow), xytext=(1, second_arrow),
        arrowprops=dict(arrowstyle="<->", color=COLORS["skyblue"], lw=1.1),
    )
    ax.text(
        0.5, second_arrow + 0.006, format_effect("B2", b2, b2_p),
        ha="center", va="bottom", fontsize=FONT_SIZE - 2, color=COLORS["skyblue"],
    )

    lower = min(0.25, min(all_values)) - 0.03
    ax.set_ylabel("Mean LOSO accuracy\n(subjects and seeds in manifest)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(max(0.0, lower), min(1.0, top + 0.025))
    ax.axhline(0.25, color="gray", linewidth=0.5, linestyle=":", alpha=0.6)
    ax.text(3.35, 0.255, "chance", fontsize=FONT_SIZE - 2, color="gray", va="bottom")
    fig.tight_layout()
    return save_fig(fig, "fig1_factorization", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", default=str(ROOT / "figures"))
    args = parser.parse_args()
    build_figure(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
