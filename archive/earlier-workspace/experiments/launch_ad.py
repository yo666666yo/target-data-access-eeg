"""Launch blocks A-D (deduped across blocks) on 8 GPUs for BNCI2014_001.

Block E is handled separately by watchdog_e.sh once BNCI2015_004 and
BNCI2014_009 finish prefetching, to avoid GPU contention.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import run_all  # noqa: E402

SEEDS = [0, 1, 2]
DATASET = 'BNCI2014_001'


def main():
    runs = []
    runs.extend(run_all.block_A(SEEDS, DATASET))
    runs.extend(run_all.block_B(SEEDS, DATASET))
    runs.extend(run_all.block_C(SEEDS, DATASET))
    runs.extend(run_all.block_D(SEEDS, DATASET))
    runs = list(run_all.dedup(runs))
    print(f"[plan] {len(runs)} runs total (blocks A-D, deduped)")
    for i, r in enumerate(runs):
        print(f"  [{i+1:2d}] {r['run_id']}")

    extra = ['--epochs', '50', '--batch_size', '64']
    run_all.run_parallel(runs, extra, dry_run=False, nproc=8,
                         gpu_ids=[0, 1, 2, 3, 4, 5, 6, 7])


if __name__ == '__main__':
    main()
