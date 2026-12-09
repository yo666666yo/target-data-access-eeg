"""Shared loading and paired statistics for the leakage severity ladder.

Kept separate from ``manifest_io`` because the ladder is not a balanced
factorization: its rungs differ from the clean arm along different dimensions,
so they are compared pairwise against L0 rather than arranged in a grid.
"""
from __future__ import annotations

import glob
import json
import statistics as st
from collections import defaultdict

# Ordered by what the held-out subject exposes: nothing, signals, labels,
# labelled training trials.  The figures rely on this being the plot order.
RUNG_ORDER = ("CLEAN", "POOL", "ALIGN",
              "SEL", "SPLIT")

RUNG_LABELS = {
    "CLEAN": "CLEAN",
    "POOL": "POOL",
    "ALIGN": "ALIGN",
    "SEL": "SEL",
    "SPLIT": "SPLIT",
}

RUNG_EXPOSURE = {
    "CLEAN": "nothing",
    "POOL": "signals",
    "ALIGN": "signals",
    "SEL": "labels",
    "SPLIT": "labelled trials",
}


def rung_of(protocol, base):
    norm = protocol["normalization_mode"]
    key = (
        protocol["selection_mode"],
        norm if norm != base else None,
        protocol.get("split_level", "subject"),
        int(bool(protocol.get("euclidean_alignment", False))),
    )
    return {
        ("inner_train_trials", None, "subject", 0): "CLEAN",
        ("inner_train_trials", None, "subject", 1): "ALIGN",
        ("inner_train_trials", "pooled_all_subject_scaler", "subject", 0): "POOL",
        ("heldout_subject", None, "subject", 0): "SEL",
        ("inner_train_trials", None, "trial", 0): "SPLIT",
    }.get(key)


def load_ladder(pattern, base="within_trial_global"):
    """Return ``{rung: {subject: mean accuracy over seeds}}``.

    Averaging seeds inside a subject before differencing is what makes the
    later comparison subject-paired: between-subject variance on 2a is several
    times larger than any rung effect and would otherwise swamp it.
    """

    per_seed = defaultdict(lambda: defaultdict(list))
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as handle:
            log = json.load(handle)
        rung = rung_of(log["protocol"], base)
        if rung is None:
            continue
        for subject, result in log["per_subject"].items():
            per_seed[rung][subject].append(result["main_accuracy"])
    return {
        rung: {subject: st.mean(values) for subject, values in subjects.items()}
        for rung, subjects in per_seed.items()
    }


def paired_effect(rung_means, clean_means):
    """Subject-paired mean difference with a normal-approximation 95% interval."""

    shared = sorted(set(rung_means) & set(clean_means))
    diffs = [rung_means[s] - clean_means[s] for s in shared]
    if not diffs:
        return None
    delta = st.mean(diffs)
    if len(diffs) < 2:
        return {"delta": delta, "low": delta, "high": delta, "diffs": diffs}
    se = st.stdev(diffs) / len(diffs) ** 0.5
    return {"delta": delta, "low": delta - 1.96 * se,
            "high": delta + 1.96 * se, "diffs": diffs}
