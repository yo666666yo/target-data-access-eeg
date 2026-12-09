"""Table: the reference-strength control.

Claim 3 rests on four leakage-free levers failing to lift the clean arm. Stating
those numbers in prose makes them hard to check; a table makes the whole control
scannable, which matters because this is the claim a sceptical reader attacks
first.
"""
import pathlib

B = chr(92)
ROWS = [
    ("Normalization", "per-channel within-trial $z$", "0.4441"),
    ("", "outer-train scaler", "0.4645"),
    ("", "per-trial global $z$ (adopted)", r"BStextbf{0.4722}"),
    ("Budget / schedule", "200 epochs, cosine", "0.4473"),
    ("", "500 epochs, cosine", "0.4439"),
]

lines = [
    r"BSbegin{table}[t]",
    r"BScentering",
    r"BScaption{Reference-strength control on BCI IV 2a. No leakage-free lever "
    r"lifts the clean arm: annealing over a longer budget is worse than the "
    r"50-epoch default, and alignment (rung BStextsc{align}) is within noise.}",
    r"BSlabel{tab:reference}",
    r"BSsmall",
    r"BSbegin{tabular}{llr}",
    r"BStoprule",
    r"Lever & Setting & Accuracy BSBS",
    r"BSmidrule",
]
prev = None
for group, setting, acc in ROWS:
    if group and prev is not None:
        lines.append(r"BSmidrule")
    lines.append(f"{group} & {setting} & {acc} BSBS")
    prev = group or prev
lines += [r"BSbottomrule", r"BSend{tabular}", r"BSend{table}"]

out = pathlib.Path("paper/figures/TABLE_reference.tex")
out.write_text(chr(10).join(lines).replace("BS", B) + chr(10), encoding="utf-8")
print(f"[saved] {out}")
