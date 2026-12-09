"""Prefetch MOABB datasets to the local MNE cache so training runs are fast.

Run this once per server. Subsequent experiment runs will hit the cache.
Emits progress messages so it can be tailed via `tail -f`.
"""

import sys
import time

DATASETS = [
    ('BNCI2014_001', 'MotorImagery'),
    ('BNCI2015_004', 'MotorImagery'),
    ('BNCI2014_009', 'P300'),
]


def main():
    from moabb.datasets import BNCI2014_001, BNCI2015_004, BNCI2014_009
    from moabb.paradigms import MotorImagery, P300

    registry = {
        'BNCI2014_001': (BNCI2014_001, MotorImagery),
        'BNCI2015_004': (BNCI2015_004, MotorImagery),
        'BNCI2014_009': (BNCI2014_009, P300),
    }

    for name, _paradigm_name in DATASETS:
        ds_cls, par_cls = registry[name]
        print(f"\n[{time.strftime('%H:%M:%S')}] Prefetching {name} ...", flush=True)
        t0 = time.time()
        ds = ds_cls()
        paradigm = par_cls()
        for subj in ds.subject_list:
            tsub = time.time()
            try:
                X, y, _ = paradigm.get_data(dataset=ds, subjects=[subj])
                dt = time.time() - tsub
                print(f"  subj={subj} X.shape={X.shape if hasattr(X, 'shape') else '?'} "
                      f"time={dt:.1f}s", flush=True)
            except Exception as e:
                print(f"  subj={subj} FAILED: {e}", flush=True)
        print(f"[{time.strftime('%H:%M:%S')}] {name} done in {time.time()-t0:.1f}s", flush=True)
    print("[done]")


if __name__ == '__main__':
    main()
