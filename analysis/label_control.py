"""Label control: how much of the supervised gain is the labels.

SUP adds the held-out subject's available trials to training with their labels,
which changes three things at once: the network sees target signals (BatchNorm
statistics included), the source draws per epoch fall by the declared share,
and target labels reach the loss.  The masked arm (--target_label_mode masked)
keeps the first two and removes the third, so, subject by subject,

    SUP - SRC  =  (SUP - SUPMASK)  +  (SUPMASK - SRC)
    total          label gradient      the exposure that came with it

is an identity, and the two parts are tested separately.

SRC comes from the main grid, as in the calibration-budget analysis: it never
touches the available half, so the label mode cannot change it.  SUP comes from
the label-control directory when it was repeated there under the same source
snapshot as the masked arm, and from the main grid otherwise; the report says
which, and when both exist it reports how closely the repeat reproduced the
original.  Runs are paired within seed (same target split, same
initialization) and only seeds present in every arm are used.

Usage:
    python analysis/label_control.py
    python analysis/label_control.py --out results/label_control.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from analysis.v4_stats import (  # noqa: E402
    Resampler, holm, load, paired_delta, permutation_p,
)

# (label, main-grid glob, label-control glob)
DATASETS = [
    ("BCI IV 2a", "results/v4_2a/*.json", "results/v4_mask_2a/*.json"),
    ("BNCI2014-002", "results/v4_002/*.json", "results/v4_mask_002/*.json"),
    ("PhysionetMI", "results/v4_physionet/*.json",
     "results/v4_mask_physionet/*.json"),
]
CONTRASTS = (
    # (name, reference arm, compared arm)
    ("total: SUP - SRC", "SRC", "SUP"),
    ("labels: SUP - SUPMASK", "SUPMASK", "SUP"),
    ("exposure: SUPMASK - SRC", "SRC", "SUPMASK"),
)
RESAMPLER_SEED = 20261204


def _abs(pattern):
    return pattern if os.path.isabs(pattern) else os.path.join(ROOT, pattern)


def _subject_means(seeds, use):
    """Average each subject's accuracy over the seeds in ``use``."""

    per = {}
    for seed in use:
        for subj, rec in seeds[seed].items():
            per.setdefault(subj, []).append(rec["main_accuracy"])
    return {s: float(np.mean(v)) for s, v in per.items() if len(v) == len(use)}


def _mean_control(seeds, use, key):
    vals = [rec["controls"][key] for seed in use for rec in seeds[seed].values()
            if key in rec.get("controls", {})]
    return float(np.mean(vals)) if vals else float("nan")


def _selected_updates(seeds, use):
    vals = [rec["selected_epoch"] * rec["controls"]["steps_per_epoch"]
            for seed in use for rec in seeds[seed].values()]
    return float(np.mean(vals)) if vals else float("nan")


def _reproduction(original, repeat):
    """How closely a repeated SUP run matches the original, seed by seed."""

    out = []
    for seed in sorted(set(original) & set(repeat)):
        subs = sorted(set(original[seed]) & set(repeat[seed]), key=int)
        if not subs:
            continue
        d = [100.0 * (repeat[seed][s]["main_accuracy"]
                      - original[seed][s]["main_accuracy"]) for s in subs]
        same = all(repeat[seed][s]["test_predictions"]
                   == original[seed][s]["test_predictions"] for s in subs)
        out.append(dict(seed=int(seed), mean_delta_pp=float(np.mean(d)),
                        max_abs_delta_pp=float(np.max(np.abs(d))),
                        identical_predictions=bool(same)))
    return out


def analyse(label, main_glob, mask_glob):
    main, _ = load(_abs(main_glob))
    ctrl, _ = load(_abs(mask_glob))
    if "SRC" not in main or "SUPMASK" not in ctrl:
        return None

    sup_from = "label-control run (same snapshot as the masked arm)"
    sup = ctrl.get("SUP")
    if not sup:
        sup, sup_from = main.get("SUP", {}), "main grid"
    arms = {"SRC": main["SRC"], "SUP": sup, "SUPMASK": ctrl["SUPMASK"]}
    seeds = sorted(set.intersection(*(set(a) for a in arms.values())))
    if not seeds:
        return None

    means = {k: _subject_means(v, seeds) for k, v in arms.items()}
    subs = sorted(set.intersection(*(set(m) for m in means.values())), key=int)
    vec = {k: np.array([means[k][s] for s in subs]) for k in arms}
    R = Resampler(len(subs), RESAMPLER_SEED)

    rows, pvals = [], []
    for name, ref, arm in CONTRASTS:
        d = paired_delta(vec[ref], vec[arm], R)
        p = permutation_p(vec[ref], vec[arm], R)
        pvals.append(p)
        rows.append(dict(contrast=name, reference=ref, arm=arm,
                         delta_pp=100 * d["point"], lo_pp=100 * d["lo"],
                         hi_pp=100 * d["hi"], n_improved=d["n_improved"],
                         n=d["n"], p_raw=p))
    adj = holm(pvals, [r["contrast"] for r in rows])
    for r in rows:
        r["p_holm"] = adj[r["contrast"]]

    controls = {
        k: dict(
            realized_target_fraction=_mean_control(arms[k], seeds,
                                                   "realized_target_fraction"),
            n_target_labelled=_mean_control(arms[k], seeds, "n_target_labelled"),
            updates_to_selected_checkpoint=_selected_updates(arms[k], seeds),
        )
        for k in arms
    }
    return dict(
        dataset=label, seeds=[int(s) for s in seeds], n_subjects=len(subs),
        sup_source=sup_from, contrasts=rows, controls=controls,
        sup_reproduction=(_reproduction(main["SUP"], ctrl["SUP"])
                          if ctrl.get("SUP") and main.get("SUP") else []),
    )


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="write the results as JSON")
    args = ap.parse_args(argv)

    print("Label control.  Paired within subject over the seeds every arm has;")
    print("intervals are percentile bootstrap, p is a sign-flip test, Holm-")
    print("corrected over the three contrasts of a dataset.\n")
    results = []
    for label, main_glob, mask_glob in DATASETS:
        res = analyse(label, main_glob, mask_glob)
        if res is None:
            print("%-13s  no masked runs yet (%s)\n" % (label, mask_glob))
            continue
        results.append(res)
        print("%s  (%d subjects, seeds %s; SUP from the %s)" % (
            label, res["n_subjects"], res["seeds"], res["sup_source"]))
        for r in res["contrasts"]:
            print("  %-25s %+6.2f pp [%+6.2f, %+6.2f]  p_holm=%.4f  (%d/%d up)" % (
                r["contrast"], r["delta_pp"], r["lo_pp"], r["hi_pp"],
                r["p_holm"], r["n_improved"], r["n"]))
        for k, c in res["controls"].items():
            print("  %-8s target share %.4f, labelled target trials %6.1f, "
                  "updates to checkpoint %7.1f" % (
                      k, c["realized_target_fraction"], c["n_target_labelled"],
                      c["updates_to_selected_checkpoint"]))
        for r in res["sup_reproduction"]:
            print("  SUP repeat, seed %d: mean %+.2f pp, max |%.2f| pp, "
                  "identical predictions: %s" % (
                      r["seed"], r["mean_delta_pp"], r["max_abs_delta_pp"],
                      r["identical_predictions"]))
        print()

    if results:
        def fmt(name):
            vals = []
            for res in results:
                row = next(r for r in res["contrasts"] if r["contrast"] == name)
                vals.append("%+.2f" % row["delta_pp"])
            return "/".join(vals)
        names = "/".join(r["dataset"] for r in results)
        print("For the rebuttal (%s):" % names)
        print("  masked arm against SRC (exposure): %s pp" % fmt(CONTRASTS[2][0]))
        print("  SUP against masked arm (labels):   %s pp" % fmt(CONTRASTS[1][0]))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        print("written:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
