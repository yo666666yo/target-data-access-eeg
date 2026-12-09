"""Paired effects and spread ratios for the leakage severity ladder.

Every rung scores the same object: one held-out subject's reserved test trials.
Effects are therefore paired by subject, and the spread compared across rungs is
between-subject spread in both arms.

Point estimates alone would not support the paper's claims, so each effect and
each spread ratio carries a bootstrap interval resampled over subjects -- the
unit that actually varies. Seeds are averaged within subject first and treated
as repeated runs, not as an independent source of variation.
"""
import glob
import json
import statistics as st
import sys
from collections import defaultdict

import numpy as np

RUNGS = {
    ("inner_train_trials", None, "subject", 0): "CLEAN",
    ("inner_train_trials", None, "subject", 1): "ALIGN",
    ("inner_train_trials", "pooled_all_subject_scaler", "subject", 0): "POOL",
    ("heldout_subject", None, "subject", 0): "SEL",
    ("inner_train_trials", None, "trial", 0): "SPLIT",
}
ORDER = ["CLEAN", "POOL", "ALIGN", "SEL", "SPLIT"]
N_BOOT = 10000


def rung_of(p, base):
    norm = p["normalization_mode"]
    return RUNGS.get((p["selection_mode"], norm if norm != base else None,
                      p.get("split_level", "subject"),
                      int(bool(p.get("euclidean_alignment", False)))))


def load(pattern, base):
    cells = defaultdict(lambda: defaultdict(list))
    for f in sorted(glob.glob(pattern)):
        d = json.load(open(f, encoding="utf-8"))
        rung = rung_of(d["protocol"], base)
        if rung is None:
            continue
        for subj, res in d["per_subject"].items():
            cells[rung][subj].append(res["main_accuracy"])
    return {r: {s: st.mean(v) for s, v in subs.items()} for r, subs in cells.items()}


def bootstrap(subjects, clean, rung, rng):
    """Resample subjects to get intervals for the effect and the spread ratio."""

    idx = rng.integers(0, len(subjects), size=(N_BOOT, len(subjects)))
    c = np.array([clean[s] for s in subjects])
    r = np.array([rung[s] for s in subjects])
    diffs = (r - c)[idx].mean(axis=1)
    ratios = r[idx].std(axis=1, ddof=0) / np.maximum(c[idx].std(axis=1, ddof=0), 1e-12)
    return (np.percentile(diffs, [2.5, 97.5]), np.percentile(ratios, [2.5, 97.5]))


def main(pattern, base="outer_train_scaler"):
    cells = load(pattern, base)
    if "CLEAN" not in cells:
        print("no clean arm found; cannot compute paired effects")
        return
    clean = cells["CLEAN"]
    clean_sd = st.pstdev(list(clean.values()))
    rng = np.random.default_rng(0)

    print(f"{'rung':<8} {'acc':>7} {'sd_subj':>8} {'n':>4} "
          f"{'delta':>8} {'95% CI':>18} {'spread':>7} {'95% CI':>16}")
    for rung in ORDER:
        if rung not in cells:
            continue
        means = cells[rung]
        acc = st.mean(list(means.values()))
        sd = st.pstdev(list(means.values()))
        line = f"{rung:<8} {acc:>7.4f} {sd:>8.4f} {len(means):>4}"
        if rung != "CLEAN":
            shared = sorted(set(means) & set(clean))
            d = st.mean([means[s] - clean[s] for s in shared])
            dci, rci = bootstrap(shared, clean, means, rng)
            line += (f" {d*100:>+8.2f} [{dci[0]*100:>+6.2f},{dci[1]*100:>+6.2f}]"
                     f" {sd/clean_sd:>7.2f} [{rci[0]:>5.2f},{rci[1]:>5.2f}]")
        print(line)
    print(f"\nbootstrap over subjects, {N_BOOT} resamples; seeds averaged within subject")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/ladder_v3_2a/*.json",
         sys.argv[2] if len(sys.argv) > 2 else "outer_train_scaler")
