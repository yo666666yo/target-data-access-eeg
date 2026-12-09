"""Audit per-subject prediction collapse across all logged runs.

For each subject in BNCI2014_001, compute:
    - mean accuracy across all (variant, seed) runs
    - max class-frequency in predicted distribution (collapse indicator)
    - n runs where the model collapsed to predicting <= 2 classes

Writes a markdown table to results/collapse_audit.md.
"""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

LOGS = Path('logs')
OUT = Path('results/collapse_audit.md')
OUT.parent.mkdir(parents=True, exist_ok=True)

# (subject, variant, seed) -> {accuracy, predicted_class_dist, n_distinct_classes_used}
records = []
for jf in LOGS.glob('*BNCI2014_001*.json'):
    rid = jf.stem
    with open(jf) as fh:
        d = json.load(fh)
    variant = d['variant']
    weighting = d['weighting']
    seed = d['seed']
    for subj, r in d['per_subject'].items():
        cm = r.get('confusion_matrix')
        if cm is None:
            continue
        cm = np.array(cm)
        # column sum = how many times each class was predicted
        pred_dist = cm.sum(axis=0)
        total_pred = int(pred_dist.sum())
        if total_pred == 0:
            continue
        max_pred_frac = float(pred_dist.max() / total_pred)
        n_classes_predicted = int((pred_dist > 0).sum())
        records.append({
            'subj': int(subj),
            'variant': variant,
            'weighting': weighting,
            'seed': seed,
            'acc': r['main_accuracy'],
            'max_pred_frac': max_pred_frac,
            'n_classes_predicted': n_classes_predicted,
            'pred_dist': pred_dist.tolist(),
            'n_classes_actual': cm.shape[0],
        })

# Per-subject summary
by_subj = defaultdict(list)
for r in records:
    by_subj[r['subj']].append(r)

print(f"# Per-subject collapse audit (BNCI2014_001)\n")
print(f"Loaded {len(records)} (subject, variant, seed) cells from {len(set((r['variant'], r['weighting'], r['seed']) for r in records))} runs.\n")

lines = ["# Per-subject collapse audit (BNCI2014_001)\n",
         f"Loaded {len(records)} (subject, variant, seed) cells "
         f"from {len(set((r['variant'], r['weighting'], r['seed']) for r in records))} runs.\n",
         "## Subject summary (across all variants × seeds)\n",
         "| Subj | Mean Acc | Mean MaxPredFrac | Mean #classes used | Collapse rate |",
         "|------|----------|------------------|--------------------|---------------|"]

for subj in sorted(by_subj.keys()):
    rs = by_subj[subj]
    accs = [r['acc'] for r in rs]
    mpf = [r['max_pred_frac'] for r in rs]
    ncp = [r['n_classes_predicted'] for r in rs]
    n_collapsed = sum(1 for r in rs if r['max_pred_frac'] >= 0.7)  # 70%+ on one class = collapse
    n_total = len(rs)
    lines.append(f"| {subj} | {np.mean(accs):.3f} | {np.mean(mpf):.2f} | "
                 f"{np.mean(ncp):.1f} / {rs[0]['n_classes_actual']} | "
                 f"{n_collapsed}/{n_total} |")

# Per-variant breakdown for hardest subjects
hardest = sorted(by_subj.keys(), key=lambda s: np.mean([r['acc'] for r in by_subj[s]]))[:4]

lines.append("\n## Hardest subjects: per-variant breakdown\n")
for subj in hardest:
    lines.append(f"\n### Subject {subj} (mean acc {np.mean([r['acc'] for r in by_subj[subj]]):.3f})\n")
    lines.append("| Variant | Weighting | Seed | Acc | MaxPredFrac | #classes used | Pred dist |")
    lines.append("|---------|-----------|------|-----|-------------|---------------|-----------|")
    rs_sorted = sorted(by_subj[subj], key=lambda r: (r['variant'], r['weighting'], r['seed']))
    for r in rs_sorted:
        lines.append(f"| {r['variant']} | {r['weighting']} | {r['seed']} | "
                     f"{r['acc']:.3f} | {r['max_pred_frac']:.2f} | "
                     f"{r['n_classes_predicted']}/{r['n_classes_actual']} | "
                     f"{r['pred_dist']} |")

# Cross-variant agreement: for each subject, do all variants collapse on the same predicted class?
lines.append("\n## Cross-variant collapse pattern\n")
lines.append("If `max_pred_frac >= 0.7` for the same subject across most variants, it's a data/preprocessing issue, not a model issue.\n")
lines.append("| Subj | n collapsed runs | top-predicted class (mode) | top-predicted-class fraction (mean) |")
lines.append("|------|------------------|----------------------------|--------------------------------------|")
for subj in sorted(by_subj.keys()):
    rs = by_subj[subj]
    collapsed = [r for r in rs if r['max_pred_frac'] >= 0.7]
    if not collapsed:
        lines.append(f"| {subj} | 0/{len(rs)} | n/a | n/a |")
        continue
    top_cls_each = [int(np.argmax(r['pred_dist'])) for r in collapsed]
    from collections import Counter
    top = Counter(top_cls_each).most_common(1)[0][0]
    mean_frac = np.mean([r['max_pred_frac'] for r in collapsed])
    lines.append(f"| {subj} | {len(collapsed)}/{len(rs)} | class {top} | {mean_frac:.2f} |")

content = "\n".join(lines) + "\n"
OUT.write_text(content, encoding='utf-8')
print(content)
print(f"\n[wrote] {OUT}")
