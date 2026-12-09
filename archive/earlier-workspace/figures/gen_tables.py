"""Generate manifest-backed LaTeX tables for the audit paper.

The script refuses unversioned logs and derives every table from the exact
schema-v2 run manifest selected by ``--results-dir``.
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
PAPER_FIG_DIR = ROOT / "paper" / "figures"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.schema import protocol_id  # noqa: E402
from manifest_io import (  # noqa: E402
    load_manifest,
    load_manifest_logs,
    mean_by_subject,
    require_complete_factorization,
)

CORRECTED_PROTOCOL = protocol_id(False, "within_trial")
LATEX_ROW_END = chr(92) * 2


def write(name, content):
    for directory in (FIG_DIR, PAPER_FIG_DIR):
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{name}.tex"
        path.write_text(content, encoding="utf-8")
        print(f"[saved] {path}")


def seed_summary(logs):
    values = [float(log["mean_metric"]) for log in logs]
    return mean(values), stdev(values) if len(values) > 1 else 0.0, len(values)


def t_interval(values):
    values = np.asarray(values, dtype=float)
    if len(values) < 2:
        return float(values.mean()), float("nan"), float("nan")
    average = float(values.mean())
    se = float(values.std(ddof=1) / math.sqrt(len(values)))
    try:
        from scipy.stats import t
        width = float(t.ppf(0.975, len(values) - 1) * se)
    except Exception:
        width = float("nan")
    return average, average - width, average + width


def factorization_tables(results_dir):
    manifest = load_manifest(results_dir)
    _, logs = load_manifest_logs(
        results_dir,
        dataset="BNCI2014_001",
        variant="eegnet",
        weighting="equal",
    )
    audit_logs = []
    for log in logs:
        if log["protocol"]["normalization_mode"] in {
            "within_trial",
            "outer_train_scaler",
        }:
            audit_logs.append(log)
    cells = require_complete_factorization(audit_logs)
    by_cell_subject = defaultdict(lambda: defaultdict(list))
    ordered = [(False, False), (False, True), (True, False), (True, True)]
    for cell in ordered:
        for log in cells[cell]:
            for subject, result in log["per_subject"].items():
                by_cell_subject[cell][str(subject)].append(float(result["main_accuracy"]))

    labels = {
        (False, False): "Inner split + within-trial z-score",
        (False, True): "Inner split + outer-train scaler",
        (True, False): "Held-out model selection + within-trial z-score",
        (True, True): "Held-out model selection + outer-train scaler",
    }
    rows = []
    for cell in ordered:
        average, spread, count = seed_summary(cells[cell])
        rows.append(
            f"{labels[cell]} & {average:.4f} & {spread:.4f} & {count} {LATEX_ROW_END}"
        )
    table = rf"""% Manifest: {manifest['manifest_id']}
\begin{{table}}[t]
\centering
\caption{{EEGNet-8,2 factorization on BNCI2014\_001. B1 is held-out-subject checkpoint selection; B2 is the normalization-regime contrast.}}
\label{{tab:factorization}}
\scriptsize
\setlength{{\tabcolsep}}{{2pt}}
\begin{{tabular}}{{@{{}}p{{.52\columnwidth}}ccc@{{}}}}
\toprule
Protocol cell & Accuracy & SD (seeds) & $n$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("TABLE_1_factorization", table)

    subjects = sorted(
        set.intersection(*(set(by_cell_subject[cell]) for cell in ordered)),
        key=lambda value: int(value) if value.isdigit() else value,
    )
    effects = {"B1: held-out selection": [], "B2: normalization regime": [], "B1 x B2": []}
    for subject in subjects:
        ff = mean(by_cell_subject[(False, False)][subject])
        ft = mean(by_cell_subject[(False, True)][subject])
        tf = mean(by_cell_subject[(True, False)][subject])
        tt = mean(by_cell_subject[(True, True)][subject])
        effects["B1: held-out selection"].append(0.5 * ((tf - ff) + (tt - ft)))
        effects["B2: normalization regime"].append(0.5 * ((ft - ff) + (tt - tf)))
        effects["B1 x B2"].append(tt - tf - ft + ff)
    rows = []
    for label, values in effects.items():
        average, lo, hi = t_interval(values)
        rows.append(
            f"{label} & {average:+.4f} & [{lo:+.4f}, {hi:+.4f}] & {len(values)} {LATEX_ROW_END}"
        )
    paired = rf"""% Manifest: {manifest['manifest_id']}
\begin{{table}}[t]
\centering
\caption{{Paired subject-wise effects on BNCI2014\_001. Values average matched seeds; intervals are two-sided 95\% $t$ intervals across subjects.}}
\label{{tab:paired}}
\scriptsize
\setlength{{\tabcolsep}}{{2pt}}
\begin{{tabular}}{{@{{}}p{{.36\columnwidth}}cp{{.38\columnwidth}}c@{{}}}}
\toprule
Effect & Mean & 95\% CI & Subjects \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("TABLE_2_paired_stats", paired)


def ablation_table(results_dir):
    manifest, logs = load_manifest_logs(
        results_dir,
        protocol_id=CORRECTED_PROTOCOL,
        dataset="BNCI2014_001",
    )
    groups = defaultdict(list)
    for log in logs:
        groups[(log["variant"], log["weighting"])].append(log)
    baseline = groups.get(("eegnet", "equal"))
    if not baseline:
        raise ValueError("corrected ablation requires EEGNet/equal runs")
    baseline_subjects = mean_by_subject(baseline)
    display_names = {
        "eegnet": "EEGNet-8,2",
        "minimal": "Minimal hybrid",
        "single": "Single-head hybrid",
        "recon": "Hybrid + reconstruction auxiliary",
        "metric": "Hybrid + supervised-contrastive auxiliary",
        "difficulty-mtl": "Hybrid + binary auxiliary + Kendall",
        "no-transformer": "Hybrid without transformer",
        "no-channel-attn": "Hybrid without per-head SE",
        "shared-channel-attn": "Hybrid with shared channel attention",
    }
    preferred = [
        ("eegnet", "equal"), ("minimal", "equal"), ("single", "equal"),
        ("recon", "equal"), ("metric", "equal"), ("difficulty-mtl", "kendall"),
        ("no-transformer", "kendall"), ("no-channel-attn", "kendall"),
        ("shared-channel-attn", "kendall"),
    ]
    order = [key for key in preferred if key in groups] + [key for key in groups if key not in preferred]
    rows = []
    for key in order:
        variant, weighting = key
        current = groups[key]
        average, spread, _ = seed_summary(current)
        params = next(iter(current[0]["per_subject"].values()))["n_params"]
        if key == ("eegnet", "equal"):
            delta = "--"
        else:
            current_subjects = mean_by_subject(current)
            common = sorted(set(baseline_subjects) & set(current_subjects))
            differences = [current_subjects[subj] - baseline_subjects[subj] for subj in common]
            delta_mean, lo, hi = t_interval(differences)
            delta = f"{delta_mean:+.4f} [{lo:+.4f}, {hi:+.4f}]"
        display = display_names.get(variant, variant.replace("_", " "))
        rows.append(
            f"{display} & {weighting} & {params:,} & {average:.4f} $\\pm$ {spread:.4f} & {delta} {LATEX_ROW_END}"
        )
    table = rf"""% Manifest: {manifest['manifest_id']}
\begin{{table*}}[t]
\centering
\caption{{Matched corrected-protocol ablation on BNCI2014\_001. The final column is the paired subject-level difference from EEGNet (hybrid minus EEGNet), with a 95\% $t$ interval. All nine conditions in the locked manifest are shown.}}
\label{{tab:ablation}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{llrrl}}
\toprule
Variant & Weighting & Params & Accuracy & Paired delta vs. EEGNet \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write("TABLE_3_ablation", table)


def p300_table(results_dir):
    manifest, logs = load_manifest_logs(
        results_dir,
        protocol_id=CORRECTED_PROTOCOL,
        dataset="BNCI2014_009",
    )
    groups = defaultdict(list)
    for log in logs:
        groups[(log["variant"], log["weighting"])].append(log)
    rows = []
    for key in [("eegnet", "equal"), ("minimal", "equal"), ("difficulty-mtl", "kendall")]:
        if key not in groups:
            continue
        selected = groups[key]
        raw = [mean(float(result["main_accuracy"]) for result in log["per_subject"].values()) for log in selected]
        balanced = [mean(float(result["balanced_accuracy"]) for result in log["per_subject"].values()) for log in selected]
        majority = []
        for log in selected:
            per_subject = []
            for result in log["per_subject"].values():
                counts = [sum(row) for row in result["confusion_matrix"]]
                per_subject.append(max(counts) / sum(counts))
            majority.append(mean(per_subject))
        labels = {
            "eegnet": "EEGNet-8,2",
            "minimal": "Minimal hybrid",
            "difficulty-mtl": "Binary-auxiliary hybrid",
        }
        rows.append(
            f"{labels[key[0]]} & {mean(raw):.4f} & {mean(balanced):.4f} & {mean(majority):.4f} & {len(selected)} {LATEX_ROW_END}"
        )
    if not rows:
        return
    table = rf"""% Manifest: {manifest['manifest_id']}
\begin{{table}}[t]
\centering
\caption{{BNCI2014\_009 P300 metric-sensitivity boundary case under the corrected protocol. Balanced accuracy is the primary metric for this imbalanced binary dataset.}}
\label{{tab:p300}}
\small
\begin{{tabular}}{{lcccc}}
\toprule
Variant & Raw accuracy & Balanced accuracy & Majority baseline & $n$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write("TABLE_4_p300_balanced", table)


def main():
    global FIG_DIR, PAPER_FIG_DIR
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-dir", default="results")
    parser.add_argument(
        "--output-dir",
        default=str(FIG_DIR),
        help="Directory for generated source-facing table includes.",
    )
    parser.add_argument(
        "--paper-fig-dir",
        default=str(PAPER_FIG_DIR),
        help="Directory for the manuscript's generated table includes.",
    )
    parser.add_argument(
        "--skip-p300",
        action="store_true",
        help=(
            "Omit the P300 table. Use this for an official-GDF-only paper; "
            "never fill the missing block from historical P300 logs."
        ),
    )
    args = parser.parse_args()
    FIG_DIR = Path(args.output_dir)
    PAPER_FIG_DIR = Path(args.paper_fig_dir)
    factorization_tables(args.results_dir)
    ablation_table(args.results_dir)
    if not args.skip_p300:
        p300_table(args.results_dir)


if __name__ == "__main__":
    main()
