# Extended checks: analysis plan, fixed before any run

Written 2026-12-03, before any of the runs below was started. It extends the
paper's checks to the scope questions the paper leaves open (a second decoder
family, a second label-free adaptation, labels against exposure, the target
share), under the paper's controls. Anything decided after a result was seen
will be labelled post hoc where it is reported.

## Held fixed

Everything the paper fixes stays fixed: leave-one-subject-out on BCI IV 2a
(official GDF), BNCI2014-002 and PhysionetMI; the random class-stratified 50/50
division of each held-out subject into C_s and T_s; one stratified 80/20 source
split shared by all arms, with source-only checkpoint selection; every arm
draws as many samples per epoch as the source training set holds; Adam
(1e-3, weight decay 1e-4), batch 64, at most 50 epochs, StepLR(15, 0.5),
patience 10, class-balanced loss, `outer_train_scaler`; seeds 0, 1 and 2. The
decoder is our EEGNet unless stated. All runs use the lab machine and Python
environment that produced the paper's logs.

## Experiments

**E1. Label-free exposure arm (EXP).** C_s enters the training batches at the
same declared share as SUP (0.10), through the same sampler, but its labels are
withheld: they are replaced by the loss's ignore index before training, and the
class weights are computed from source labels only. EXP therefore matches SUP
in batch composition, source draws per epoch, BatchNorm exposure to target
signals and stopping rule, and differs from it only in the target labels.
Contrasts: SUP - EXP (what the labels add) and EXP - SRC (what exposure without
labels does). SRC and SUP are re-run in the same source snapshot.

**E2. AdaBN as a second label-free adaptation.** After training, the selected
checkpoint's BatchNorm statistics are re-estimated on the signals of C_s alone
(no labels) and T_s is scored again. The ordinary score of the same run is
kept unchanged. Applied to the SRC and SUP runs of E1. Contrasts:
SRC+AdaBN - SRC, and SUP - SRC+AdaBN (the analogue of the paper's SUP - EA).

**E3. ShallowConvNet.** braindecode 0.8.1 `ShallowFBCSPNet` with the library's
architecture defaults and `final_conv_length='auto'`, trained under the same
policy as EEGNet with no tuning, on the full 2x2 (SRC, EA, SUP, EA+SUP).
Contrasts: EA - SRC, SUP - SRC, EA+SUP - SRC, SUP - EA.

**E4. Repetition-matched target share.** SUP and EA+SUP at a share of 0.156 on
2a and 0.012 on PhysionetMI, so each available trial is drawn about 2.0 times
per epoch, as on BNCI2014-002 at the default 0.10 (2.1). Contrast: SUP - EA,
with EA from the paper's logs (EA trains on no target trials, so the share does
not enter it).

## Decision rule

The paper's rule, unchanged: each subject's accuracy averaged over the three
runs; paired within-subject differences; two-sided sign-flip permutation test
with 10^4 draws, shared resampling indices within a dataset, Holm-corrected
within each family below; 95% percentile bootstrap intervals for magnitude
only. A difference is stated only if its Holm-adjusted p is below 0.05.

Families, each per dataset: E1 {SUP - EXP, EXP - SRC}; E2 {SRC+AdaBN - SRC,
SUP - SRC+AdaBN}; E3 the four contrasts above; E4 {SUP - EA}.

The question carried forward is whether supervision against a
label-free procedure changes sign between 2a and PhysionetMI, as SUP - EA does
in the paper. It is asked of three contrasts: E3 SUP - EA, E2 SUP - SRC+AdaBN
and E4 SUP - EA. "Reproduces" means both endpoints are resolved under the rule
and have opposite signs; otherwise the result is reported as not reproducing,
or as unresolved, with its numbers.

## Reporting commitment

Every contrast listed here is reported in `results/extended/`, whatever its
sign; any shorter summary carries as many as it has room for and does not
choose among them by outcome. No arm is re-run with changed settings after its
result is seen. The SRC and SUP re-runs are also compared with the paper's own
logs, and any difference in per-trial predictions is reported.
