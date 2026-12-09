"""Orchestrator that enumerates all experiment blocks for the paper.

Blocks correspond to the 5 empirical claims in IDEA_REPORT.md:

  Block A — Main comparison (claim C1): difficulty-mtl vs single / recon / metric.
  Block B — Weighting scheme ablation (claim C2): 5 schemes on difficulty-mtl.
  Block C — Attention ablation (claim C3): per-head vs no-attn vs shared-attn.
  Block D — Architecture ablation (general): w/ and w/o transformer.
  Block E — Cross-dataset (claim C4-compat): difficulty-mtl on 3 MOABB datasets.

By default, runs 3 seeds × the matrix above. Use --dry-run to preview commands.
Use --block to run just one block. Use --parallel to run multiple commands
concurrently (e.g., on a multi-GPU box).

Example (on an 8-GPU box):
    python experiments/run_all.py --block A --parallel 4
    python experiments/run_all.py --block B --parallel 4
    python experiments/run_all.py --all --parallel 8

Outputs: one JSON per (variant, weighting, dataset, seed) in logs/.
Aggregate the JSONs with `experiments/aggregate.py`.
"""

import argparse
import itertools
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNNER = str(Path(__file__).with_name('paper_runner.py'))
sys.path.insert(0, str(ROOT))

from experiments.schema import (  # noqa: E402
    NORMALIZATION_MODES,
    build_run_id,
    protocol_id,
)

DEFAULT_SEEDS = [0, 1, 2]


def block_A(seeds, dataset):
    """Main comparison: difficulty-mtl vs single / recon / metric."""
    for variant in ['difficulty-mtl', 'single', 'recon', 'metric']:
        for seed in seeds:
            # Non-mtl variants: use 'equal' weighting (no-op for 1-task)
            weighting = 'kendall' if variant == 'difficulty-mtl' else 'equal'
            yield {'variant': variant, 'weighting': weighting,
                   'dataset': dataset, 'seed': seed}


def block_B(seeds, dataset):
    """Weighting scheme ablation — only on difficulty-mtl."""
    for weighting in ['kendall', 'fixed', 'equal', 'gradnorm', 'dwa']:
        for seed in seeds:
            yield {'variant': 'difficulty-mtl', 'weighting': weighting,
                   'dataset': dataset, 'seed': seed}


def block_C(seeds, dataset):
    """Attention ablation — difficulty-mtl with different attention configs."""
    for variant in ['difficulty-mtl', 'no-channel-attn', 'shared-channel-attn']:
        for seed in seeds:
            yield {'variant': variant, 'weighting': 'kendall',
                   'dataset': dataset, 'seed': seed}


def block_D(seeds, dataset):
    """Architecture ablation — with/without transformer refinement."""
    for variant in ['difficulty-mtl', 'no-transformer']:
        for seed in seeds:
            yield {'variant': variant, 'weighting': 'kendall',
                   'dataset': dataset, 'seed': seed}


def block_E(seeds):
    """Cross-dataset: difficulty-mtl on all three datasets."""
    for dataset in ['BNCI2014_001', 'BNCI2015_004', 'BNCI2014_009']:
        for seed in seeds:
            yield {'variant': 'difficulty-mtl', 'weighting': 'kendall',
                   'dataset': dataset, 'seed': seed}


def dedup(runs, legacy_loso=False, normalization='within_trial'):
    """Drop exact duplicates, including the protocol in the run identity."""
    seen = set()
    protocol = protocol_id(legacy_loso, normalization)
    for r in runs:
        rid = build_run_id(
            r['variant'], r['weighting'], r['dataset'], r['seed'], protocol
        )
        if rid in seen:
            continue
        seen.add(rid)
        r['run_id'] = rid
        r['protocol_id'] = protocol
        yield r


def cmd_for(run_cfg, extra_args):
    cmd = [PY, RUNNER,
           '--variant', run_cfg['variant'],
           '--weighting', run_cfg['weighting'],
           '--dataset', run_cfg['dataset'],
           '--seed', str(run_cfg['seed'])]
    cmd.extend(extra_args)
    return cmd


def run_serial(run_list, extra_args, dry_run):
    for i, cfg in enumerate(run_list):
        cmd = cmd_for(cfg, extra_args)
        print(f"\n[{i+1}/{len(run_list)}] {cfg['run_id']}")
        print(f"    $ {' '.join(cmd)}")
        if dry_run:
            continue
        t0 = time.time()
        rc = subprocess.call(cmd)
        print(f"    exit={rc} wall={time.time()-t0:.1f}s")


def run_parallel(run_list, extra_args, dry_run, nproc, gpu_ids=None, log_dir='logs'):
    """Simple process pool. Assigns CUDA_VISIBLE_DEVICES round-robin.
    gpu_ids defaults to [0, 1, ..., nproc-1] if not provided."""
    if gpu_ids is None:
        gpu_ids = list(range(nproc))
    queue = list(enumerate(run_list))
    running = {}  # gpu_id -> (Popen, cfg, start_time)

    def launch(gpu, idx, cfg):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = cmd_for(cfg, extra_args)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        log_stream = open(Path(log_dir) / f"{cfg['run_id']}.stdout.txt", 'w')
        print(f"[launch] gpu={gpu} {cfg['run_id']}  ({idx+1}/{len(run_list)})")
        if dry_run:
            log_stream.close()
            return None
        p = subprocess.Popen(cmd, env=env, stdout=log_stream, stderr=subprocess.STDOUT)
        return (p, cfg, time.time(), log_stream)

    # Fill
    while queue and len(running) < nproc:
        idx, cfg = queue.pop(0)
        gpu = [g for g in gpu_ids if g not in running][0]
        r = launch(gpu, idx, cfg)
        if r is not None:
            running[gpu] = r

    while running:
        time.sleep(5)
        for gpu in list(running.keys()):
            p, cfg, t0, stream = running[gpu]
            if p.poll() is not None:
                stream.close()
                print(f"[done]   gpu={gpu} {cfg['run_id']} "
                      f"exit={p.returncode} wall={time.time()-t0:.1f}s")
                del running[gpu]
                if queue:
                    idx, cfg2 = queue.pop(0)
                    r = launch(gpu, idx, cfg2)
                    if r is not None:
                        running[gpu] = r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--block', choices=['A', 'B', 'C', 'D', 'E'],
                    help='Single block to run. If omitted, use --all')
    ap.add_argument('--all', action='store_true')
    ap.add_argument('--dataset', default='BNCI2014_001',
                    help='Dataset for blocks A/B/C/D (E uses all three)')
    ap.add_argument('--data-source', choices=['moabb', 'official-gdf'], default='moabb',
                    help='Declared runner data source; official-gdf supports BNCI2014_001 only.')
    ap.add_argument('--official-gdf-root', default='.cache/bciciv_2a',
                    help='Directory containing the official BCI Competition IV 2a archives.')
    ap.add_argument('--seeds', type=int, nargs='+', default=DEFAULT_SEEDS)
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--max_subjects', type=int, default=None)
    ap.add_argument('--normalization', choices=NORMALIZATION_MODES,
                    default='within_trial')
    ap.add_argument('--legacy_loso', action='store_true',
                    help='Use held-out subject for model selection (audit-only).')
    ap.add_argument('--log_dir', default='logs')
    ap.add_argument('--overwrite', action='store_true')
    ap.add_argument('--parallel', type=int, default=1,
                    help='Number of concurrent GPUs. 1 = serial.')
    ap.add_argument('--gpus', type=int, nargs='+', default=None,
                    help='Specific GPU indices (else 0..parallel-1)')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    runs = []
    if args.all or args.block is None:
        runs.extend(block_A(args.seeds, args.dataset))
        runs.extend(block_B(args.seeds, args.dataset))
        runs.extend(block_C(args.seeds, args.dataset))
        runs.extend(block_D(args.seeds, args.dataset))
        runs.extend(block_E(args.seeds))
    else:
        block_fn = {'A': block_A, 'B': block_B, 'C': block_C, 'D': block_D}.get(args.block)
        if args.block == 'E':
            runs.extend(block_E(args.seeds))
        else:
            runs.extend(block_fn(args.seeds, args.dataset))

    runs = list(dedup(runs, args.legacy_loso, args.normalization))
    print(f"\n[plan] {len(runs)} runs total")

    extra = ['--epochs', str(args.epochs),
            '--batch_size', str(args.batch_size),
            '--normalization', args.normalization,
            '--log_dir', args.log_dir,
            '--data-source', args.data_source,
            '--official-gdf-root', args.official_gdf_root]
    if args.legacy_loso:
        extra.append('--legacy_loso')
    if args.overwrite:
        extra.append('--overwrite')
    if args.max_subjects is not None:
        extra.extend(['--max_subjects', str(args.max_subjects)])

    if args.parallel > 1:
        run_parallel(runs, extra, args.dry_run, args.parallel, args.gpus, args.log_dir)
    else:
        run_serial(runs, extra, args.dry_run)


if __name__ == '__main__':
    main()
