"""Generate the manifest-backed subject-shift diagnostic (Fig. 5)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.schema import protocol_id  # noqa: E402
from manifest_io import load_manifest_logs, mean_by_subject, sort_subjects  # noqa: E402
from paper_plot_style import COLORS, FONT_SIZE, plt, save_fig  # noqa: E402


def exact_protocol_logs(logs, protocol):
    selected = [log for log in logs if log["protocol"]["protocol_id"] == protocol]
    if not selected:
        raise ValueError(f"no logs found for protocol {protocol}")
    return selected


def by_seed(logs):
    records = {int(log["seed"]): log for log in logs}
    if len(records) != len(logs):
        raise ValueError("duplicate seeds in one manifest-backed model condition")
    return records


def trace_for_subject(log, subject):
    result = log["per_subject"][str(subject)]
    trace = result["inner_val_trace"]
    epochs = [int(item["epoch"]) for item in trace]
    values = [float(item["main_accuracy"]) for item in trace]
    if not epochs or len(epochs) != len(values):
        raise ValueError(f"invalid inner-validation trace for subject {subject}")
    return epochs, values, float(result["main_accuracy"])


def build_figure(results_dir, output_dir, trajectory_seed=0):
    _, eegnet_logs = load_manifest_logs(
        results_dir, dataset="BNCI2014_001", variant="eegnet", weighting="equal"
    )
    _, minimal_logs = load_manifest_logs(
        results_dir, dataset="BNCI2014_001", variant="minimal", weighting="equal"
    )
    corrected_protocol = protocol_id(False, "within_trial")
    eegnet_logs = exact_protocol_logs(eegnet_logs, corrected_protocol)
    minimal_logs = exact_protocol_logs(minimal_logs, corrected_protocol)
    eegnet_by_seed = by_seed(eegnet_logs)
    minimal_by_seed = by_seed(minimal_logs)
    if set(eegnet_by_seed) != set(minimal_by_seed):
        raise ValueError("EEGNet and minimal-hybrid seed sets differ")
    if trajectory_seed not in eegnet_by_seed:
        raise ValueError(
            f"trajectory seed {trajectory_seed} is absent; available seeds: {sorted(eegnet_by_seed)}"
        )

    eegnet_means = mean_by_subject(eegnet_logs)
    minimal_means = mean_by_subject(minimal_logs)
    if set(eegnet_means) != set(minimal_means):
        raise ValueError("EEGNet and minimal-hybrid subject sets differ")
    subjects = sort_subjects(eegnet_means)
    eegnet_values = np.array([eegnet_means[subject] for subject in subjects])
    minimal_values = np.array([minimal_means[subject] for subject in subjects])
    if np.std(eegnet_values) == 0 or np.std(minimal_values) == 0:
        raise ValueError("cannot compute subject-rank correlation from a constant vector")
    correlation = float(np.corrcoef(eegnet_values, minimal_values)[0, 1])
    hard_subject = min(subjects, key=lambda subject: eegnet_means[subject])
    easy_subject = max(subjects, key=lambda subject: eegnet_means[subject])

    hard_epochs, hard_val, hard_test = trace_for_subject(eegnet_by_seed[trajectory_seed], hard_subject)
    easy_epochs, easy_val, easy_test = trace_for_subject(eegnet_by_seed[trajectory_seed], easy_subject)

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.25, 3.25))
    for subject, epochs, values, test_value, color, marker in [
        (hard_subject, hard_epochs, hard_val, hard_test, COLORS["orange"], "o"),
        (easy_subject, easy_epochs, easy_val, easy_test, COLORS["blue"], "s"),
    ]:
        ax_a.plot(
            epochs, values, color=color, marker=marker, markersize=2.8, linewidth=1.0,
            label=f"Inner val, subject {subject} held out",
        )
        ax_a.scatter(
            [epochs[-1]], [test_value], marker="X", color=color, s=78,
            edgecolor="black", linewidth=0.7, zorder=5,
            label=f"Test acc, subject {subject}: {test_value:.2f}",
        )
        ax_a.plot(
            [epochs[-1], epochs[-1]], [values[-1], test_value], color=color,
            linestyle=":", linewidth=0.8, alpha=0.7,
        )
    trace_values = hard_val + easy_val + [hard_test, easy_test, 0.25]
    ax_a.axhline(0.25, color="gray", linewidth=0.5, linestyle=":", alpha=0.6)
    ax_a.set_xlabel("Training epoch")
    ax_a.set_ylabel("Accuracy")
    ax_a.set_xlim(0, max(hard_epochs[-1], easy_epochs[-1]) * 1.04)
    ax_a.set_ylim(max(0.0, min(trace_values) - 0.05), min(1.0, max(trace_values) + 0.07))
    ax_a.legend(loc="best", fontsize=FONT_SIZE - 3, frameon=False, handlelength=1.4)
    ax_a.text(0.02, 0.98, "(a) Inner validation vs. held-out test", transform=ax_a.transAxes,
              fontsize=FONT_SIZE, va="top", fontweight="bold")

    lower = min(eegnet_values.min(), minimal_values.min()) - 0.04
    upper = max(eegnet_values.max(), minimal_values.max()) + 0.04
    ax_b.plot([lower, upper], [lower, upper], color="gray", linestyle="--", linewidth=0.7,
              alpha=0.6, label="identity")
    ax_b.scatter(eegnet_values, minimal_values, color=COLORS["blue"], s=50, edgecolor="black",
                 linewidth=0.6, zorder=3)
    for subject, x_value, y_value in zip(subjects, eegnet_values, minimal_values):
        ax_b.annotate(str(subject), xy=(x_value, y_value), xytext=(4, 3), textcoords="offset points",
                      fontsize=FONT_SIZE - 2)
    ax_b.set_xlim(lower, upper)
    ax_b.set_ylim(lower, upper)
    ax_b.set_aspect("equal")
    ax_b.set_xlabel("EEGNet per-subject accuracy")
    ax_b.set_ylabel("Minimal-hybrid per-subject accuracy")
    ax_b.text(0.5, 0.06, f"Pearson r = {correlation:.2f}\nn = {len(subjects)} subjects",
              transform=ax_b.transAxes, fontsize=FONT_SIZE - 1, ha="center", va="bottom")
    ax_b.legend(loc="upper left", fontsize=FONT_SIZE - 2, frameon=False, handlelength=1.4)
    ax_b.text(0.02, 0.98, "(b) Per-subject architecture consistency", transform=ax_b.transAxes,
              fontsize=FONT_SIZE, va="top", fontweight="bold")
    fig.tight_layout()
    return save_fig(fig, "fig5_subject_shift", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", default=str(ROOT / "figures"))
    parser.add_argument("--trajectory-seed", type=int, default=0)
    args = parser.parse_args()
    build_figure(args.results_dir, args.output_dir, trajectory_seed=args.trajectory_seed)


if __name__ == "__main__":
    main()
