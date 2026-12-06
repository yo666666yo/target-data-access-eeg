"""Statistics for the extended checks fixed in results/extended/PLAN.md.

    python analysis/extended_stats.py [--out results/extended/stats.json]

Reads the logs under results/extended/ and, for E4's alignment reference and
the reproducibility check, the paper's own logs under results/v4_*.  Every
contrast the plan lists is computed with the paper's procedure: subject means
over runs, paired differences, a sign-flip permutation test on resampling
indices shared within a dataset, Holm within each family, percentile bootstrap
intervals for magnitude only.  A contrast whose logs are missing or incomplete
is reported as such rather than dropped.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(ROOT, "analysis"))

from v4_stats import (  # noqa: E402
    Resampler,
    condition_of,
    holm,
    paired_delta,
    paired_t,
    pct,
    permutation_p,
)

SEED = 20260909            # the paper's resampling seed
RUNS = (0, 1, 2)
ALPHA = 0.05
DATASETS = (("2a", "BCI IV 2a"), ("002", "BNCI2014-002"),
            ("physionet", "PhysionetMI"))
PAPER = {"2a": "results/v4_2a", "002": "results/v4_002",
         "physionet": "results/v4_physionet"}

# Each family is tested per dataset, Holm-corrected within itself.
# (family, log directory pattern, [(label, left arm, right arm)], arms taken
# from the paper's logs instead): the contrast is right - left.
FAMILIES = (
    ("E1 labels vs exposure", "results/extended/e1_{ds}",
     [("SUP - EXP", "EXP", "SUP"), ("EXP - SRC", "SRC", "EXP")], ()),
    ("E2 AdaBN", "results/extended/e1_{ds}",
     [("SRC+AdaBN - SRC", "SRC", "SRC+AdaBN"),
      ("SUP - SRC+AdaBN", "SRC+AdaBN", "SUP")], ()),
    ("E3 ShallowConvNet", "results/extended/e3_{ds}",
     [("EA - SRC", "SRC", "EA"), ("SUP - SRC", "SRC", "SUP"),
      ("EA+SUP - SRC", "SRC", "EASUP"), ("SUP - EA", "EA", "SUP")], ()),
    # E4 re-ran only the arms that draw target trials; EA trains on no target
    # trial, so the share cannot enter it and the paper's EA logs serve.
    ("E4 repetition-matched share", "results/extended/e4_{ds}",
     [("SUP - EA", "EA", "SUP")], ("EA",)),
    # Post hoc, not in the plan.  The AdaBN scoring pass iterates the test
    # loader once more per fold, and every DataLoader iteration draws a seed
    # from torch's global generator, so the E1 SRC and SUP re-runs leave the
    # paper's random stream after their first fold while EXP, scored without
    # AdaBN, stays on it.  Against the paper's own SRC and SUP logs EXP keeps
    # the shared initialization the paper's pairing relies on.
    ("E1 post hoc, paper SRC/SUP", "results/extended/e1_{ds}",
     [("SUP - EXP", "EXP", "SUP"), ("EXP - SRC", "SRC", "EXP")],
     ("SRC", "SUP")),
)
E4_DATASETS = ("2a", "physionet")

# The question the plan carries forward: does supervision against a label-free
# procedure change sign between 2a and PhysionetMI?
REVERSAL_QUESTIONS = (
    ("E3 ShallowConvNet", "SUP - EA"),
    ("E2 AdaBN", "SUP - SRC+AdaBN"),
    ("E4 repetition-matched share", "SUP - EA"),
)


def load_dir(pattern):
    """{arm: {run: {subject: record}}}; AdaBN scores become arms of their own."""

    table = defaultdict(lambda: defaultdict(dict))
    for path in sorted(glob.glob(os.path.join(ROOT, pattern, "*.json"))):
        with open(path, encoding="utf-8") as handle:
            log = json.load(handle)
        if log.get("schema_version") != 4 or log.get("status") != "completed":
            continue
        arm = condition_of(log)
        for subject, rec in log["per_subject"].items():
            table[arm][log["seed"]][subject] = rec
            if "adabn" in rec:
                table[arm + "+AdaBN"][log["seed"]][subject] = rec["adabn"]
    return table


def subject_means(table, arm):
    runs = sorted(table.get(arm, {}))
    per_subject = defaultdict(list)
    for run in runs:
        for subject, rec in table[arm][run].items():
            per_subject[subject].append(float(rec["main_accuracy"]))
    return {s: float(np.mean(v)) for s, v in per_subject.items()}, runs


def family_table(ds, pattern, paper_arms):
    table = load_dir(pattern.format(ds=ds))
    if paper_arms:
        paper = load_dir(PAPER[ds])
        for arm in paper_arms:
            table[arm] = paper.get(arm, {})
    return table


def analyse_family(ds, family, pattern, contrasts, paper_arms=()):
    table = family_table(ds, pattern, paper_arms)
    rows, missing = [], []
    means = {}
    for label, left, right in contrasts:
        for arm in (left, right):
            if arm not in means:
                means[arm] = subject_means(table, arm)
        (a_map, a_runs), (b_map, b_runs) = means[left], means[right]
        complete = tuple(a_runs) == RUNS and tuple(b_runs) == RUNS
        shared = sorted(set(a_map) & set(b_map), key=int)
        if not shared:
            missing.append(dict(contrast=label, runs_left=a_runs,
                                runs_right=b_runs))
            continue
        rows.append(dict(contrast=label, left=left, right=right,
                         subjects=shared, runs_left=a_runs, runs_right=b_runs,
                         complete=complete,
                         a=np.array([a_map[s] for s in shared]),
                         b=np.array([b_map[s] for s in shared])))
    if not rows:
        return dict(family=family, dataset=ds, rows=[], missing=missing)

    # One resampling plan per dataset and family, over the subjects every
    # contrast in the family shares, as the paper does within a dataset.
    common = sorted(set.intersection(*(set(r["subjects"]) for r in rows)), key=int)
    R = Resampler(len(common), SEED)
    out = []
    for r in rows:
        idx = [r["subjects"].index(s) for s in common]
        a, b = r["a"][idx], r["b"][idx]
        out.append(dict(contrast=r["contrast"], left=r["left"],
                        right=r["right"], n_subjects=len(common),
                        runs_left=r["runs_left"], runs_right=r["runs_right"],
                        complete=r["complete"],
                        mean_left=float(a.mean()), mean_right=float(b.mean()),
                        delta=paired_delta(a, b, R),
                        p_raw=permutation_p(a, b, R),
                        paired_t=paired_t(a, b)))
    adjusted = holm([o["p_raw"] for o in out], [o["contrast"] for o in out])
    for o in out:
        o["p_holm"] = adjusted[o["contrast"]]
        o["resolved"] = bool(o["p_holm"] < ALPHA)
    return dict(family=family, dataset=ds, rows=out, missing=missing)


def reproducibility():
    """Compare the re-run SRC and SUP predictions with the paper's logs."""

    out = []
    for ds, _name in DATASETS:
        new = load_dir(f"results/extended/e1_{ds}")
        old = load_dir(PAPER[ds])
        for arm in ("SRC", "SUP"):
            same = total = 0
            for run, subjects in new.get(arm, {}).items():
                for subject, rec in subjects.items():
                    ref = old.get(arm, {}).get(run, {}).get(subject)
                    if ref is None:
                        continue
                    total += 1
                    same += rec["test_predictions"] == ref["test_predictions"]
            out.append(dict(dataset=ds, arm=arm, identical=same, compared=total))
    return out


def reversal(results):
    verdicts = []
    for family, contrast in REVERSAL_QUESTIONS:
        ends = {}
        for res in results:
            if res["family"] != family:
                continue
            for row in res["rows"]:
                if row["contrast"] == contrast:
                    ends[res["dataset"]] = row
        if "2a" not in ends or "physionet" not in ends:
            verdict = "incomplete"
        else:
            a, p = ends["2a"], ends["physionet"]
            if not (a["complete"] and p["complete"]):
                verdict = "incomplete"
            elif a["resolved"] and p["resolved"] and \
                    np.sign(a["delta"]["point"]) != np.sign(p["delta"]["point"]):
                verdict = "reproduces"
            elif a["resolved"] and p["resolved"]:
                verdict = "does not reproduce (same sign at both ends)"
            else:
                verdict = "unresolved at one or both ends"
        verdicts.append(dict(family=family, contrast=contrast, verdict=verdict,
                             ends={k: dict(delta_pp=pct(v["delta"]["point"]),
                                           p_holm=v["p_holm"])
                                   for k, v in ends.items()}))
    return verdicts


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default=None)
    args = p.parse_args(argv)

    results = []
    for family, pattern, contrasts, paper_arms in FAMILIES:
        for ds, name in DATASETS:
            if family.startswith("E4") and ds not in E4_DATASETS:
                continue
            res = analyse_family(ds, family, pattern, contrasts, paper_arms)
            results.append(res)
            print("\n%s | %s" % (family, name))
            for m in res["missing"]:
                print("  %-18s no logs yet (runs: %s vs %s)" % (
                    m["contrast"], m["runs_left"], m["runs_right"]))
            for o in res["rows"]:
                d = o["delta"]
                print("  %-18s %+6.2f pp [%+6.2f, %+6.2f]  p=%.4f Holm %.4f "
                      "%s  helped %d/%d%s" % (
                          o["contrast"], pct(d["point"]), pct(d["lo"]),
                          pct(d["hi"]), o["p_raw"], o["p_holm"],
                          "resolved  " if o["resolved"] else "unresolved",
                          d["n_improved"], d["n"],
                          "" if o["complete"] else
                          "  INCOMPLETE runs %s/%s" % (o["runs_left"],
                                                       o["runs_right"])))

    print("\nReversal between 2a and PhysionetMI:")
    verdicts = reversal(results)
    for v in verdicts:
        print("  %-30s %-16s %s  %s" % (v["family"], v["contrast"], v["verdict"],
                                        v["ends"]))

    print("\nRe-run SRC/SUP against the paper's logs (identical per-trial "
          "predictions):")
    repro = reproducibility()
    for r in repro:
        print("  %-10s %-4s %d / %d subject-runs identical" % (
            r["dataset"], r["arm"], r["identical"], r["compared"]))

    if args.out:
        payload = dict(results=results, reversal=verdicts, reproducibility=repro)
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=1, default=float)
        print("written:", args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
