"""Does the supervised gain follow the optimizer budget it happened to get?

Every condition draws the same number of samples per epoch, but each arm
early-stops on its own source-validation curve, so the checkpoint that is
finally scored has seen a different number of updates in different arms
(Section 2.2 reports the spread).  If SUP's gain over SRC were bought by extra
updates rather than by the target trials, it would grow with the update
difference and vanish where the difference is zero.

This reads the released logs only; nothing is retrained.  For every subject and
run it pairs SUP with SRC (same target split, same initialization) and takes

    gain       accuracy(SUP) - accuracy(SRC), in percentage points
    d_updates  updates to SUP's selected checkpoint - updates to SRC's

where updates to the selected checkpoint are selected_epoch x steps_per_epoch,
and steps_per_epoch is fixed by design, so it is the same in both arms.  It
reports the mean update ratio, the Spearman correlation between gain and
d_updates, and the intercept of an ordinary least-squares fit of gain on
d_updates: the gain predicted at equal updates.  The interval is a percentile
bootstrap that resamples subjects with all their runs.

This is an observational adjustment.  Early stopping responds to training, so
d_updates is not assigned at random; a matched-budget run would be the
experimental version of the same question.

Usage:
    python analysis/update_budget_check.py
    python analysis/update_budget_check.py --arm SUPMASK \
        --arm-glob 'results/v4_mask_2a/*.json'   # any arm against SRC
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.v4_stats import condition_of  # noqa: E402

DATASETS = [
    ("BCI IV 2a", "results/v4_2a/*.json"),
    ("BNCI2014-002", "results/v4_002/*.json"),
    ("PhysionetMI", "results/v4_physionet/*.json"),
]
N_BOOT = 4000
SEED = 20261203


def _load(pattern):
    """{condition: {seed: {subject: record}}} for completed schema-v4 logs."""

    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, pattern))):
        if os.path.basename(path).startswith("_"):
            continue
        with open(path, encoding="utf-8") as fh:
            log = json.load(fh)
        if log.get("schema_version") != 4 or log.get("status") != "completed":
            continue
        cond = condition_of(log)
        out.setdefault(cond, {})[log["seed"]] = log["per_subject"]
    return out


def _ranks(x):
    """Ranks with ties averaged, as scipy.stats.rankdata does by default."""

    x = np.asarray(x, float)
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty(len(x))
    ranks[order] = np.arange(1, len(x) + 1)
    for v in np.unique(x):
        tie = x == v
        if tie.sum() > 1:
            ranks[tie] = ranks[tie].mean()
    return ranks


def spearman(a, b):
    return float(np.corrcoef(_ranks(a), _ranks(b))[0, 1])


def _selected_updates(rec):
    return rec["selected_epoch"] * rec["controls"]["steps_per_epoch"]


def pairs(ref, arm):
    """(subject, gain_pp, d_updates, updates_ref, updates_arm) per subject-run."""

    rows = []
    for seed in sorted(set(ref) & set(arm)):
        for subj in sorted(set(ref[seed]) & set(arm[seed]), key=int):
            r, a = ref[seed][subj], arm[seed][subj]
            u_r, u_a = _selected_updates(r), _selected_updates(a)
            rows.append((subj, 100.0 * (a["main_accuracy"] - r["main_accuracy"]),
                         u_a - u_r, u_r, u_a))
    return rows


def analyse(rows, rng):
    subj = np.array([r[0] for r in rows])
    gain = np.array([r[1] for r in rows])
    d = np.array([r[2] for r in rows], float)
    u_ref = np.array([r[3] for r in rows], float)
    u_arm = np.array([r[4] for r in rows], float)

    X = np.column_stack([np.ones_like(d), d / 1000.0])
    coef = np.linalg.lstsq(X, gain, rcond=None)[0]
    groups = [np.flatnonzero(subj == s) for s in np.unique(subj)]
    boots = []
    for _ in range(N_BOOT):
        pick = rng.integers(0, len(groups), size=len(groups))
        idx = np.concatenate([groups[i] for i in pick])
        boots.append(np.linalg.lstsq(X[idx], gain[idx], rcond=None)[0])
    boots = np.array(boots)
    return dict(
        n_subject_runs=int(len(rows)),
        n_subjects=int(len(groups)),
        gain_pp=float(gain.mean()),
        updates_ref=float(u_ref.mean()),
        updates_arm=float(u_arm.mean()),
        update_ratio=float(u_arm.mean() / u_ref.mean()),
        spearman_gain_vs_d_updates=spearman(gain, d),
        gain_at_equal_updates_pp=float(coef[0]),
        gain_at_equal_updates_ci=[float(v) for v in
                                  np.percentile(boots[:, 0], [2.5, 97.5])],
        slope_pp_per_1k_updates=float(coef[1]),
        slope_ci=[float(v) for v in np.percentile(boots[:, 1], [2.5, 97.5])],
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arm", default="SUP",
                    help="condition compared with SRC (default SUP)")
    ap.add_argument("--arm-glob", action="append", default=None,
                    help=("read the arm from these logs instead of the main "
                          "grid; give once per dataset, in the order 2a, "
                          "BNCI2014-002, PhysionetMI"))
    ap.add_argument("--out", default=None, help="write the results as JSON")
    args = ap.parse_args(argv)

    print(f"{args.arm} against SRC: does the gain follow the update difference?")
    print("Updates are counted to each arm's selected checkpoint.\n")
    print("%-13s %6s %8s %8s %6s %7s %22s %8s" % (
        "dataset", "pairs", "gain", "upd SRC", "ratio", "rho",
        "gain at equal updates", "raw"))
    results = {}
    for i, (label, main_glob) in enumerate(DATASETS):
        ref = _load(main_glob).get("SRC", {})
        source = main_glob
        if args.arm_glob:
            if i >= len(args.arm_glob):
                continue
            source = args.arm_glob[i]
        arm = _load(source).get(args.arm, {})
        rows = pairs(ref, arm)
        if not rows:
            print("%-13s  no paired %s/SRC runs" % (label, args.arm))
            continue
        res = analyse(rows, np.random.default_rng(SEED + i))
        res["arm_logs"] = source
        results[label] = res
        lo, hi = res["gain_at_equal_updates_ci"]
        print("%-13s %6d %+7.2f %8.0f %6.3f %+7.3f %+8.2f [%+.2f, %+.2f] %+7.2f" % (
            label, res["n_subject_runs"], res["gain_pp"], res["updates_ref"],
            res["update_ratio"], res["spearman_gain_vs_d_updates"],
            res["gain_at_equal_updates_pp"], lo, hi, res["gain_pp"]))
    print("\nratio: mean updates to the arm's selected checkpoint over SRC's.")
    print("rho: Spearman correlation of the per-subject-run gain with the")
    print("update difference.  'gain at equal updates' is the OLS intercept,")
    print("with a subject-resampling bootstrap interval; 'raw' is the plain mean.")
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print("written:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
