"""Generate the corrected-protocol accuracy/parameter figure from a manifest."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

from experiments.schema import protocol_id  # noqa: E402
from manifest_io import load_manifest_logs  # noqa: E402
from paper_plot_style import COLORS, FONT_SIZE, plt, save_fig  # noqa: E402


FAMILY = {
    "eegnet": ("equal", "EEGNet-8,2"),
    "minimal": ("equal", "Minimal hybrid"),
    "single": ("equal", "Single-task hybrid"),
    "recon": ("equal", "Recon-aux hybrid"),
    "metric": ("equal", "Metric-aux hybrid"),
    "difficulty-mtl": ("kendall", "Difficulty-MTL + Kendall"),
    "no-transformer": ("kendall", "No transformer"),
    "no-channel-attn": ("kendall", "No SE attention"),
    "shared-channel-attn": ("kendall", "Shared SE attention"),
}

DISPLAY_ORDER = [
    "eegnet",
    "recon",
    "metric",
    "no-transformer",
    "minimal",
    "single",
    "difficulty-mtl",
    "no-channel-attn",
    "shared-channel-attn",
]

# The full names remain in Table III. Short labels keep the dense parameter
# cluster readable at the single-column width used by the manuscript.
SHORT_LABELS = {
    "eegnet": "EEGNet-8,2",
    "recon": "Recon",
    "metric": "Metric",
    "no-transformer": "No TF",
    "minimal": "Minimal",
    "single": "Single",
    "difficulty-mtl": "Difficulty",
    "no-channel-attn": "No SE",
    "shared-channel-attn": "Shared SE",
}

LABEL_Y = {
    "no-channel-attn": 0.432,
    "recon": 0.422,
    "minimal": 0.412,
    "metric": 0.402,
    "single": 0.392,
    "no-transformer": 0.382,
    "shared-channel-attn": 0.372,
    "difficulty-mtl": 0.360,
}


def parameter_count(logs):
    counts = {
        int(result["n_params"])
        for log in logs
        for result in log["per_subject"].values()
    }
    if len(counts) != 1:
        raise ValueError(f"parameter count differs within one variant: {sorted(counts)}")
    return counts.pop()


def require_matching_seeds(rows):
    seed_sets = {row["variant"]: tuple(sorted(log["seed"] for log in row["logs"])) for row in rows}
    if len(set(seed_sets.values())) != 1:
        raise ValueError(f"variant seed sets differ: {seed_sets}")


def build_figure(results_dir, output_dir):
    _, all_logs = load_manifest_logs(
        results_dir,
        dataset="BNCI2014_001",
        metric="accuracy",
    )
    corrected_protocol = protocol_id(False, "within_trial")
    rows = []
    for variant in DISPLAY_ORDER:
        weighting, display_name = FAMILY[variant]
        logs = [
            log for log in all_logs
            if log["variant"] == variant
            and log["weighting"] == weighting
            and log["protocol"]["protocol_id"] == corrected_protocol
        ]
        if not logs:
            continue
        values = [float(log["mean_metric"]) for log in logs]
        rows.append({
            "variant": variant,
            "label": display_name,
            "logs": logs,
            "params": parameter_count(logs),
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        })
    if not rows:
        raise ValueError("no corrected BNCI2014_001 model-family runs in manifest")
    require_matching_seeds(rows)

    legacy_logs = [
        log for log in all_logs
        if log["variant"] == "eegnet"
        and log["weighting"] == "equal"
        and log["protocol"]["protocol_id"] == protocol_id(True, "outer_train_scaler")
    ]
    legacy_mean = float(np.mean([log["mean_metric"] for log in legacy_logs])) if legacy_logs else None

    fig, ax = plt.subplots(figsize=(5.7, 3.55))
    if legacy_mean is not None:
        ax.axhline(
            legacy_mean, color=COLORS["vermillion"], linewidth=1.0,
            linestyle="--", alpha=0.75, zorder=1,
        )

    for row in rows:
        color = COLORS["blue"] if row["variant"] == "eegnet" else COLORS["black"]
        marker = "o" if row["variant"] == "eegnet" else "s"
        size = 8 if row["variant"] == "eegnet" else 6
        ax.errorbar(
            row["params"], row["mean"], yerr=row["std"], fmt=marker,
            color=color, markersize=size, capsize=3, markeredgecolor="black",
            markeredgewidth=0.5, zorder=3,
        )
        if row["variant"] == "eegnet":
            ax.annotate(
                SHORT_LABELS[row["variant"]], xy=(row["params"], row["mean"]),
                xytext=(5, 3), textcoords="offset points", fontsize=FONT_SIZE - 2,
                ha="left", va="bottom",
            )

    params = [row["params"] for row in rows]
    values = [row["mean"] for row in rows]
    lower = max(0.0, min(values + ([legacy_mean] if legacy_mean is not None else [])) - 0.035)
    upper = min(1.0, max(values + ([legacy_mean] if legacy_mean is not None else [])) + 0.04)
    ax.set_xscale("log")
    ax.set_xlabel("Parameters")
    ax.set_ylabel("Mean LOSO accuracy (corrected protocol)")
    ax.set_xlim(min(params) / 2.5, max(params) * 4.0)
    ax.set_ylim(lower, upper)
    ax.grid(True, axis="y", alpha=0.25, linewidth=0.4)
    ax.set_axisbelow(True)
    label_x = max(params) * 1.55
    for row in rows:
        if row["variant"] == "eegnet":
            continue
        ax.annotate(
            SHORT_LABELS[row["variant"]],
            xy=(row["params"], row["mean"]),
            xytext=(label_x, LABEL_Y[row["variant"]]),
            fontsize=FONT_SIZE - 2,
            ha="left",
            va="center",
            arrowprops={
                "arrowstyle": "-",
                "color": "0.45",
                "linewidth": 0.5,
                "shrinkA": 2,
                "shrinkB": 2,
            },
        )
    if legacy_mean is not None:
        ax.text(
            max(params) * 3.5, legacy_mean + 0.002,
            f"Legacy EEGNet = {legacy_mean:.3f}", color=COLORS["vermillion"],
            fontsize=FONT_SIZE - 2, ha="right", va="bottom",
        )
    fig.tight_layout()
    return save_fig(fig, "fig4_pareto", output_dir=output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default=str(ROOT / "results"))
    parser.add_argument("--output-dir", default=str(ROOT / "figures"))
    args = parser.parse_args()
    build_figure(args.results_dir, args.output_dir)


if __name__ == "__main__":
    main()
