"""LaTeX tables for the leakage severity ladder."""
from __future__ import annotations

import argparse
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from figures.ladder_io import (  # noqa: E402
    RUNG_EXPOSURE, RUNG_ORDER, load_ladder, paired_effect,
)

# Plain text, not math mode: the rung names contain words, and math mode would
# render them as spaced italic variables.
LATEX_NAMES = {
    "CLEAN": r"\textsc{clean}",
    "POOL": r"\textsc{pool}",
    "ALIGN": r"\textsc{align}",
    "SEL": r"\textsc{sel}",
    "SPLIT": r"\textsc{split}",
}


def summarize(pattern, base):
    """Per-rung accuracy, paired effect and relative between-subject spread."""

    ladder = load_ladder(pattern, base)
    missing = [r for r in RUNG_ORDER if r not in ladder]
    if missing:
        raise ValueError(f"incomplete ladder for {pattern}: missing {missing}")
    clean = ladder["CLEAN"]
    clean_sd = st.pstdev(list(clean.values()))
    out = {}
    for rung in RUNG_ORDER:
        means = list(ladder[rung].values())
        entry = {"accuracy": st.mean(means),
                 "spread": st.pstdev(means) / clean_sd}
        if rung != "CLEAN":
            entry["effect"] = paired_effect(ladder[rung], clean)
        out[rung] = entry
    return out


def ladder_table(summaries):
    """One row per rung, one column pair per dataset.

    Putting both datasets in the same table is the argument: the effect columns
    disagree by an order of magnitude while the spread columns agree.
    """

    lines = [
        r"BSbegin{table*}[t]",
        r"BScentering",
        r"BScaption{The severity ladder on three datasets. $BSDelta$ is the "
        r"subject-paired gain over the clean arm in percentage points, seeds "
        r"matched; $^{*}$ marks a 95BS% interval excluding zero. BStextit{Spr.} is "
        r"the between-subject standard deviation relative to the clean arm. No "
        r"magnitude survives a change of dataset---the split crossing spans "
        r"$+12.0$ to $+1.4$ and BStextsc{pool} changes sign---yet the split "
        r"crossing is the only rung that compresses the spread, on all three.}",
        r"BSlabel{tab:ladder}",
        r"BSsmall",
        r"BSsetlength{BStabcolsep}{3.5pt}",
        r"BSbegin{tabular}{lrrrrrr}",
        r"BStoprule",
        r"& BSmulticolumn{2}{c}{2a ($n{=}9$)} & "
        r"BSmulticolumn{2}{c}{2014-002 ($n{=}14$)} & "
        r"BSmulticolumn{2}{c}{PhysionetMI ($n{=}105$)} BSBS",
        r"BScmidrule(lr){2-3} BScmidrule(lr){4-5} BScmidrule(lr){6-7}",
        r"Rung & $BSDelta$ & Spr. & $BSDelta$ & Spr. & $BSDelta$ & Spr. BSBS",
        r"BSmidrule",
    ]
    for rung in RUNG_ORDER:
        cells = []
        for summary in summaries:
            entry = summary[rung]
            if rung == "CLEAN":
                cells.append(f"{entry['accuracy']:.4f}")
            else:
                e = entry["effect"]
                # Three datasets will not fit with inline intervals; the
                # significance marker carries whether the interval excludes zero.
                star = "$^{*}$" if e["low"] * e["high"] > 0 else ""
                cells.append(f"${e['delta']*100:+.2f}${star}")
            cells.append(f"{entry['spread']:.2f}$BStimes$")
        lines.append(f"{LATEX_NAMES[rung]} & " + " & ".join(cells) + " BSBS")
        if rung == "CLEAN":
            lines.append(r"BSmidrule")
    lines += [r"BSbottomrule", r"BSend{tabular}", r"BSend{table*}"]
    return chr(10).join(lines).replace("BS", chr(92)) + chr(10)


def base_sensitivity_table(strong, weak):
    """Effect sizes at two clean baselines of different strength."""

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{The same crossings against two clean baselines that differ "
        r"only in preprocessing and by 1.5 accuracy points. The separation "
        r"between label-consuming and signal-only crossings is preserved; "
        r"individual magnitudes move by at most 2.3 points with no consistent "
        r"direction, and the two near-null rungs swap rank.}",
        r"\label{tab:basesensitivity}",
        r"\small",
        r"\begin{tabular}{lrr}",
        r"\toprule",
        r"Rung & $\Delta$ vs strong (pp) & $\Delta$ vs weak (pp) \\",
        r"\midrule",
    ]
    s_clean, w_clean = strong["CLEAN"], weak["CLEAN"]
    lines.append(
        f"CLEAN accuracy & {st.mean(list(s_clean.values())):.4f} & "
        f"{st.mean(list(w_clean.values())):.4f} \\\\")
    lines.append(r"\midrule")
    for rung in RUNG_ORDER:
        if rung == "CLEAN":
            continue
        if rung not in strong or rung not in weak:
            continue
        se = paired_effect(strong[rung], s_clean)
        we = paired_effect(weak[rung], w_clean)
        lines.append(
            f"{LATEX_NAMES[rung]} & ${se['delta']*100:+.2f}$ & "
            f"${we['delta']*100:+.2f}$ \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(lines) + "\n"


def base_sensitivity_unavailable(reason):
    """Emit an explicit placeholder rather than let the table vanish silently.

    A missing input file is a compile error; a silently omitted table is worse,
    because the surrounding prose still refers to it by label.
    """

    return chr(10).join([
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Baseline-sensitivity comparison unavailable: " + reason + r".}",
        r"\label{tab:basesensitivity}",
        r"\end{table}",
        "",
    ])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-2a", default="results/ladder_logs/*.json")
    parser.add_argument("--base-2a", default="within_trial_global")
    parser.add_argument("--logs-002", default="results/ladder_logs_002/*.json")
    parser.add_argument("--logs-phys", default="results/ladder_logs_physionet/*.json")
    parser.add_argument("--base-phys", default="within_trial_global")
    parser.add_argument("--weak-logs", default="results/ladder_logs_weakbase/*.json")
    parser.add_argument("--weak-base", default="within_trial")
    parser.add_argument("--output-dir", default="figures")
    args = parser.parse_args()

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)

    summaries = [summarize(args.logs_2a, args.base_2a),
                 summarize(args.logs_002, "within_trial_global"),
                 summarize(args.logs_phys, args.base_phys)]
    path = out / "TABLE_ladder.tex"
    path.write_text(ladder_table(summaries), encoding="utf-8")
    print(f"[saved] {path}")

    path = out / "TABLE_base_sensitivity.tex"
    strong = load_ladder(args.logs_2a, args.base_2a)
    weak = load_ladder(args.weak_logs, args.weak_base) if args.weak_logs else {}
    missing = [r for r in RUNG_ORDER if r not in weak]
    if missing:
        reason = ("the weaker-baseline ladder is incomplete (missing "
                  + ", ".join(missing) + ")")
        path.write_text(base_sensitivity_unavailable(reason), encoding="utf-8")
        print(f"[stub ] {path}: {reason}")
    else:
        path.write_text(base_sensitivity_table(strong, weak), encoding="utf-8")
        print(f"[saved] {path}")

if __name__ == "__main__":
    main()
