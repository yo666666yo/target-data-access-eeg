# Extended checks

The plan was fixed in [PLAN.md](PLAN.md) on 2026-12-03, before any of these runs
started. Every run keeps the paper's controls and training policy. The statistics
come from `analysis/extended_stats.py` and are saved in `stats.json`.

Units are percentage points (pp). **Bold** marks a Holm-adjusted p below 0.05
within the contrast's family, which is the paper's decision rule. The intervals
are unadjusted 95% percentile bootstrap intervals and indicate magnitude only.
"Helped" counts the subjects whose accuracy rose.

## What the checks say

- **Labels against exposure (E1).** EXP draws the available half C_s into
  training batches at SUP's share, with every label withheld. It is not
  resolved from SRC on any dataset (+0.98, +1.10, +0.15 pp). SUP exceeds EXP
  on all three datasets (+8.68, +4.70, +3.90 pp, all resolved). The supervised
  gain is mostly the labels'. A post hoc analysis (deviation 3 below) finds a
  small exposure effect on PhysionetMI.
- **Does the EEGNet reversal carry over?** The plan asked this of three
  contrasts:
  - With ShallowConvNet (E3) it **does not reproduce**. Supervision leads EA on
    2a (+13.85 pp) and on PhysionetMI (+11.17 pp). EA's own effect on
    PhysionetMI is negative (-2.11 pp, resolved); with EEGNet it is +9.12 pp.
  - With AdaBN (E2) as the label-free procedure it is **unresolved**.
    Supervision leads on all three datasets (+5.38, +3.81, +1.13 pp), but the
    lead is resolved on 2a only.
  - At repetition-matched shares (E4) it **reproduces**. With EEGNet and EA,
    supervision leads by +10.24 pp on 2a and trails by 6.11 pp on PhysionetMI,
    both resolved. Each available trial is drawn about twice per epoch on both
    datasets, so per-trial repetition does not explain the reversal.

So the reversal holds within EEGNet under every control tried, but the ordering
also moves with the decoder family and with the label-free procedure.

## All pre-specified contrasts

**E1 labels vs exposure** (SRC and SUP re-run with AdaBN scoring; EXP new)

| Contrast | Dataset | Δ pp [95% CI] | Holm p | Helped |
|---|---|---|---|---|
| SUP - EXP | BCI IV 2a | **+8.68** [+5.44, +11.69] | 0.0078 | 9/9 |
| EXP - SRC | BCI IV 2a | +0.98 [-0.21, +2.52] | 0.4011 | 4/9 |
| SUP - EXP | BNCI2014-002 | **+4.70** [+2.29, +7.41] | 0.0050 | 12/14 |
| EXP - SRC | BNCI2014-002 | +1.10 [-0.30, +2.35] | 0.1397 | 10/14 |
| SUP - EXP | PhysionetMI | **+3.90** [+2.46, +5.41] | 0.0002 | 69/105 |
| EXP - SRC | PhysionetMI | +0.15 [-0.72, +1.00] | 0.7487 | 49/105 |

**E2 AdaBN** (BatchNorm statistics re-estimated on C_s signals, same checkpoints)

| Contrast | Dataset | Δ pp [95% CI] | Holm p | Helped |
|---|---|---|---|---|
| SRC+AdaBN - SRC | BCI IV 2a | **+4.28** [+1.35, +7.28] | 0.0350 | 8/9 |
| SUP - SRC+AdaBN | BCI IV 2a | **+5.38** [+2.67, +7.88] | 0.0230 | 8/9 |
| SRC+AdaBN - SRC | BNCI2014-002 | +1.99 [-0.00, +4.38] | 0.1230 | 9/14 |
| SUP - SRC+AdaBN | BNCI2014-002 | +3.81 [+0.63, +7.47] | 0.1082 | 9/14 |
| SRC+AdaBN - SRC | PhysionetMI | **+2.92** [+1.83, +4.04] | 0.0002 | 75/105 |
| SUP - SRC+AdaBN | PhysionetMI | +1.13 [-0.36, +2.62] | 0.1364 | 59/105 |

**E3 ShallowConvNet** (braindecode `ShallowFBCSPNet`, full 2x2, untuned)

| Contrast | Dataset | Δ pp [95% CI] | Holm p | Helped |
|---|---|---|---|---|
| EA - SRC | BCI IV 2a | **+2.04** [+0.62, +3.32] | 0.0306 | 8/9 |
| SUP - SRC | BCI IV 2a | **+15.90** [+13.05, +18.61] | 0.0156 | 9/9 |
| EA+SUP - SRC | BCI IV 2a | **+19.52** [+16.76, +22.00] | 0.0156 | 9/9 |
| SUP - EA | BCI IV 2a | **+13.85** [+10.84, +17.22] | 0.0156 | 9/9 |
| EA - SRC | BNCI2014-002 | +4.82 [+0.86, +8.87] | 0.1119 | 9/14 |
| SUP - SRC | BNCI2014-002 | +3.84 [+0.74, +7.74] | 0.1119 | 10/14 |
| EA+SUP - SRC | BNCI2014-002 | +7.29 [+2.08, +12.95] | 0.0956 | 10/14 |
| SUP - EA | BNCI2014-002 | -0.98 [-3.48, +1.61] | 0.4790 | 6/14 |
| EA - SRC | PhysionetMI | **-2.11** [-3.59, -0.57] | 0.0190 | 36/105 |
| SUP - SRC | PhysionetMI | **+9.06** [+7.82, +10.35] | 0.0004 | 99/105 |
| EA+SUP - SRC | PhysionetMI | +0.50 [-1.16, +2.23] | 0.5691 | 46/105 |
| SUP - EA | PhysionetMI | **+11.17** [+9.79, +12.55] | 0.0004 | 99/105 |

Source-only accuracy with ShallowConvNet is 0.433, 0.679 and 0.476 on the
three datasets, against 0.450, 0.687 and 0.444 for the paper's EEGNet, so the
decoder trained normally.

**E4 repetition-matched share** (SUP at 0.156 on 2a and 0.012 on PhysionetMI;
EA from the paper's logs)

| Contrast | Dataset | Δ pp [95% CI] | Holm p | Helped |
|---|---|---|---|---|
| SUP - EA | BCI IV 2a | **+10.24** [+6.65, +13.94] | 0.0039 | 9/9 |
| SUP - EA | PhysionetMI | **-6.11** [-7.58, -4.63] | 0.0001 | 14/105 |

## Controls and tests

- `experiments/verify_controls.py` audited all five conditions (the 2x2 and
  EXP) on each dataset before the runs. It covered both E4 shares and passed
  every time (`audit/a1` to `a5`). On every dataset EXP draws exactly SUP's
  target trials, carries none of their labels, and counts only source labels
  in its class weights.
- The original lab run reported 86 passing tests and one skip, using
  earlier-pipeline files from the lab workspace. The [public test
  suite](../../README.md#checking-a-fresh-checkout) now uses only files in
  this repository. It independently recomputes this bundle from the public
  logs without the original workspace or retraining.

## Deviations from the plan

1. **Restart on another GPU.** The three PhysionetMI EXP runs shared a GPU with
   another user's job at full load. After 40 of 105 folds they were stopped
   and restarted with identical settings on an idle GPU. No EXP contrast had
   been computed at that point.
2. **AdaBN shifts the random stream.** The AdaBN scoring pass iterates the test
   loader once more per fold, and every DataLoader iteration draws a seed from
   torch's global generator. The E1 SRC and SUP runs carry AdaBN scores, so
   after their first fold they leave the paper's random stream: their per-trial
   predictions match the paper's logs on fold 1 only (table below). Without
   AdaBN, the modified runner reproduces the paper's predictions exactly. For
   2a seed 0, SRC and SUP both give 9/9 identical subjects, the same selected
   epochs and the same mean accuracy (`verify_rng/`). EXP carries no AdaBN
   scores and stays on the paper's stream.
3. **Post hoc E1 against the paper's own logs.** Pairing EXP with the paper's
   SRC and SUP logs restores the shared initialization per fold that the
   paper's pairing assumes. On 2a and BNCI2014-002 this agrees with the
   pre-specified analysis. On PhysionetMI it resolves a small exposure effect
   that the pre-specified analysis does not.

| Contrast | Dataset | Δ pp [95% CI] | Holm p | Helped |
|---|---|---|---|---|
| SUP - EXP | BCI IV 2a | **+8.91** [+5.62, +12.10] | 0.0078 | 9/9 |
| EXP - SRC | BCI IV 2a | +0.54 [-0.55, +1.80] | 0.4687 | 4/9 |
| SUP - EXP | BNCI2014-002 | **+4.58** [+2.11, +7.23] | 0.0062 | 11/14 |
| EXP - SRC | BNCI2014-002 | +1.93 [-0.30, +3.81] | 0.1080 | 11/14 |
| SUP - EXP | PhysionetMI | **+3.90** [+2.43, +5.42] | 0.0002 | 70/105 |
| EXP - SRC | PhysionetMI | **+0.99** [+0.07, +1.88] | 0.0323 | 63/105 |

Re-run SRC and SUP (with AdaBN scoring) against the paper's logs, counted as
subject-runs with identical per-trial predictions:

| Dataset | SRC | SUP |
|---|---|---|
| BCI IV 2a | 3/27 | 3/27 |
| BNCI2014-002 | 3/42 | 4/42 |
| PhysionetMI | 3/315 | 3/315 |

Each 3 is the first fold of each of the three runs. The fourth match on
BNCI2014-002 is a later fold that matches by coincidence.

## Runs

E1 has 27 runs, E3 36 and E4 12, all complete with no failures apart from the
three runs restarted under deviation 1. E4 ran the unmodified runner. E1 and E3
ran the runner with the new flags (`--target_label_free_exposure`,
`--adabn_eval`, `--variant braindecode-shallow`). Every log records the source
snapshot that produced it.

Before release, the absolute paths recorded on the lab machine were replaced,
as in the paper's own logs:

| Original workspace | Replaced by |
|---|---|
| environment and data cache | `/home/USER/eeg-eval` |
| unmodified copy that E4 ran from | `/home/USER/eeg-eval-head` |
| copy with the new flags that E1 and E3 ran from | `/home/USER/eeg-eval-extended` |

The same substitution was applied to the default paths in
`scripts/run_queue.sh` and `scripts/run_audits.sh`, so those two files differ
from the versions the source snapshots record. Nothing else in the logs was
altered.
