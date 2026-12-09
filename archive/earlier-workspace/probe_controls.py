"""Reproduce the v3 fold construction for every rung and report actual indices.

No training: this replays only the bookkeeping that ``run()`` performs before
the optimizer is built, using the same snapshot code that produced
``results/ladder_v3_*``.  It answers, per rung and per held-out subject:

  * how many source trials the rung actually trains on,
  * whether the held-out subject's crossing trials land in the validation set,
  * what fraction of the training set is target data,
  * whether Euclidean Alignment's reference covariance saw the reserved test
    trials.
"""
import sys, json, glob, os
from collections import OrderedDict
import numpy as np

ROOT = '/home/USER/eeg-eval'
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'experiments'))

import paper_runner as pr
from sklearn.preprocessing import LabelEncoder

RESDIR = sys.argv[1]

def rung_of(d):
    leg = d['legacy_loso']; norm = d['normalization']
    sl = d['split_level']; align = d['protocol'].get('euclidean_alignment', False)
    if sl == 'trial':
        return 'SPLIT'
    if leg:
        return 'SEL'
    if norm == 'pooled_all_subject_scaler':
        return 'POOL'
    if align:
        return 'ALIGN'
    return 'CLEAN'

# One log per rung, seed 0.
logs = {}
for f in sorted(glob.glob(os.path.join(RESDIR, '*.json'))):
    d = json.load(open(f))
    if d['seed'] != 0:
        continue
    logs.setdefault(rung_of(d), (f, d))

print('rungs found:', sorted(logs))
parser = pr.build_parser()

report = OrderedDict()
blocks_cache = {}

for rung in ['CLEAN', 'POOL', 'ALIGN', 'SEL', 'SPLIT']:
    if rung not in logs:
        continue
    f, d = logs[rung]
    argv = d['provenance']['command'][2:]          # drop python + script
    args = parser.parse_args(argv)
    cfg = pr.make_config(args)
    ds = pr.build_data_source(cfg, args)
    subjects = list(ds.subject_list)
    if getattr(args, 'max_subjects', None):
        subjects = subjects[:args.max_subjects]

    align = bool(getattr(args, 'euclidean_alignment', False))
    split_level = getattr(args, 'split_level', 'subject') or 'subject'
    legacy = bool(getattr(args, 'legacy_loso', False))
    norm = pr._resolve_normalization(
        getattr(args, 'normalization', 'within_trial'),
        getattr(args, 'legacy_norm', None))

    # --- EA reference scope check, done on raw per-subject data ---
    ea_note = 'n/a'
    if align:
        key = ('raw', subjects[0])
        Xs, ys, _ = ds.get_data([subjects[0]])
        Xs = np.asarray(Xs); ys = np.asarray(ys)
        from sklearn.model_selection import train_test_split
        idx_cross, idx_test = train_test_split(
            np.arange(len(ys)), test_size=pr.TARGET_TEST_FRACTION,
            stratify=ys, random_state=args.seed * 1000 + int(subjects[0]))
        # what the runner actually does: align the whole subject, then split
        X_all_aligned = pr.euclidean_align(Xs)
        # what a leak-free version would do: reference from crossing half only
        cov = np.einsum('nct,ndt->ncd', Xs[idx_cross], Xs[idx_cross]) / Xs.shape[2]
        ref_c = cov.mean(axis=0)
        cov_all = np.einsum('nct,ndt->ncd', Xs, Xs) / Xs.shape[2]
        ref_all = cov_all.mean(axis=0)
        rel = np.linalg.norm(ref_all - ref_c) / np.linalg.norm(ref_c)
        ea_note = ('reference fitted on ALL %d trials (crossing %d + reserved test %d); '
                   'relative difference vs crossing-only reference = %.4f'
                   % (len(ys), len(idx_cross), len(idx_test), rel))

    rows = []
    for (subj, X_outer, y_outer, X_cross, y_cross, X_te, y_te) in \
            pr._iter_evaluation_folds(ds, subjects, args.seed, align):
        le = LabelEncoder()
        y_outer_enc = le.fit_transform(y_outer)
        y_cross_enc = le.transform(y_cross)
        n_outer = len(y_outer_enc); n_cross = len(y_cross_enc); n_test = len(y_te)

        if split_level == 'trial':
            y_pool = np.concatenate((y_outer_enc, y_cross_enc), axis=0)
        else:
            y_pool = y_outer_enc
        # mark provenance of every pooled trial: 0 = source, 1 = target crossing
        origin = np.zeros(len(y_pool), dtype=int)
        if split_level == 'trial':
            origin[n_outer:] = 1

        if legacy:
            tr_idx = np.arange(len(y_pool))
            val_origin = np.ones(n_cross, dtype=int)   # val IS the target crossing set
            n_val = n_cross
        else:
            tr_idx, vi_idx = pr._split_outer_train(y_pool, args.seed)
            val_origin = origin[vi_idx]
            n_val = len(vi_idx)

        tr_origin = origin[tr_idx]
        rows.append(dict(
            subject=int(subj),
            n_outer=n_outer, n_cross=n_cross, n_test=n_test,
            n_train=len(tr_idx), n_val=n_val,
            train_source=int((tr_origin == 0).sum()),
            train_target=int((tr_origin == 1).sum()),
            val_target=int((val_origin == 1).sum()),
        ))
        if len(rows) >= 3:
            break

    r0 = rows[0]
    report[rung] = dict(
        run_id=d['run_id'], legacy_loso=legacy, normalization=norm,
        split_level=split_level, align=align,
        ea=ea_note, folds=rows,
        train_target_frac=(r0['train_target'] / max(1, r0['n_train'])),
    )

print()
print('=' * 78)
print('DATASET DIR:', RESDIR)
print('=' * 78)
for rung, r in report.items():
    f0 = r['folds'][0]
    print()
    print('[%s] %s' % (rung, r['run_id']))
    print('  legacy_loso=%s norm=%s split_level=%s align=%s'
          % (r['legacy_loso'], r['normalization'], r['split_level'], r['align']))
    print('  fold(subj=%d): outer=%d crossing=%d reserved_test=%d'
          % (f0['subject'], f0['n_outer'], f0['n_cross'], f0['n_test']))
    print('  TRAIN n=%d  (source=%d, target=%d -> target frac %.4f)'
          % (f0['n_train'], f0['train_source'], f0['train_target'],
             r['train_target_frac']))
    print('  VAL   n=%d  (target trials in val = %d)'
          % (f0['n_val'], f0['val_target']))
    if r['align']:
        print('  EA: %s' % r['ea'])

json.dump(report, open(os.path.join(RESDIR, '_control_probe.json'), 'w'), indent=1)
print()
print('written:', os.path.join(RESDIR, '_control_probe.json'))
