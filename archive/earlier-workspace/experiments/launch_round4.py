"""Round 4 final-round audit experiments per reviewer (round 3 verdict 4/10, almost).

Three job groups, run on GPUs 0-5 (avoid GPU 7 hardware fault).

  (A) 2x2 protocol factorization on EEGNet, BNCI2014_001:
        legacy_loso  ∈ {True, False}
        legacy_norm  ∈ {True, False}
        seeds        ∈ {0, 1, 2}
      = 12 runs. Decomposes the 0.479 → 0.427 drop.

  (B) Core corrected ablations on BNCI2014_001 (legacy_loso=False, legacy_norm=False):
        variants ∈ {single, difficulty-mtl, recon, no-transformer, no-channel-attn}
        seeds    ∈ {0, 1, 2}
      = 15 runs. Tests whether MTL/SE/transformer help under the harder eval.

  (C) Breadth on BNCI2014_009 (P300, stable dataset), corrected protocol:
        variants ∈ {eegnet, minimal, difficulty-mtl}
        seeds    ∈ {0, 1, 2}
      = 9 runs. Confirms audit story replicates on a second paradigm.

  Total: 36 runs.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
RUNNER = str(Path(__file__).with_name('paper_runner.py'))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.schema import build_run_id, protocol_id  # noqa: E402

R4_RUNS = []

# Group A: 2x2 protocol factorization on EEGNet
for leg_loso in [False, True]:
    for leg_norm in [False, True]:
        for seed in [0, 1, 2]:
            cfg = {
                'variant': 'eegnet',
                'weighting': 'equal',
                'dataset': 'BNCI2014_001',
                'seed': seed,
                'legacy_loso': leg_loso,
                'normalization': 'outer_train_scaler' if leg_norm else 'within_trial',
            }
            cfg['run_id'] = build_run_id(
                cfg['variant'], cfg['weighting'], cfg['dataset'], seed,
                protocol_id(leg_loso, cfg['normalization'])
            )
            R4_RUNS.append(cfg)

# Group B: core corrected ablations on BNCI2014_001
for variant, weighting in [('single', 'equal'),
                           ('difficulty-mtl', 'kendall'),
                           ('recon', 'equal'),
                           ('no-transformer', 'kendall'),
                           ('no-channel-attn', 'kendall')]:
    for seed in [0, 1, 2]:
        R4_RUNS.append({
            'variant': variant,
            'weighting': weighting,
            'dataset': 'BNCI2014_001',
            'seed': seed,
            'legacy_loso': False,
            'normalization': 'within_trial',
        })
        R4_RUNS[-1]['run_id'] = build_run_id(
            variant, weighting, 'BNCI2014_001', seed,
            protocol_id(False, 'within_trial')
        )

# Group C: breadth on BNCI2014_009 (P300)
for variant, weighting in [('eegnet', 'equal'),
                           ('minimal', 'equal'),
                           ('difficulty-mtl', 'kendall')]:
    for seed in [0, 1, 2]:
        R4_RUNS.append({
            'variant': variant,
            'weighting': weighting,
            'dataset': 'BNCI2014_009',
            'seed': seed,
            'legacy_loso': False,
            'normalization': 'within_trial',
        })
        R4_RUNS[-1]['run_id'] = build_run_id(
            variant, weighting, 'BNCI2014_009', seed,
            protocol_id(False, 'within_trial')
        )

PARALLEL = 6
GPUS = [0, 1, 2, 3, 4, 5]
EPOCHS = 100


def cmd_for(cfg):
    cmd = [PY, RUNNER,
           '--variant', cfg['variant'],
           '--weighting', cfg['weighting'],
           '--dataset', cfg['dataset'],
           '--seed', str(cfg['seed']),
           '--epochs', str(EPOCHS)]
    if cfg.get('legacy_loso'):
        cmd.append('--legacy_loso')
    cmd.extend(['--normalization', cfg.get('normalization', 'within_trial')])
    return cmd


def main():
    print(f"[r4] {len(R4_RUNS)} runs, parallel={PARALLEL}, epochs={EPOCHS}")
    queue = list(enumerate(R4_RUNS))
    running = {}

    def launch(gpu, idx, cfg):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = cmd_for(cfg)
        Path('logs').mkdir(parents=True, exist_ok=True)
        log = open(Path('logs') / f"{cfg['run_id']}.stdout.txt", 'w')
        print(f"[launch] gpu={gpu} {cfg['run_id']}  ({idx+1}/{len(R4_RUNS)})  cmd={' '.join(cmd[1:])}")
        p = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        return (p, cfg, time.time(), log)

    while queue and len(running) < PARALLEL:
        idx, cfg = queue.pop(0)
        gpu = [g for g in GPUS if g not in running][0]
        running[gpu] = launch(gpu, idx, cfg)

    while running:
        time.sleep(5)
        for gpu in list(running.keys()):
            p, cfg, t0, log = running[gpu]
            if p.poll() is not None:
                log.close()
                print(f"[done] gpu={gpu} {cfg['run_id']} exit={p.returncode} wall={time.time()-t0:.1f}s")
                del running[gpu]
                if queue:
                    idx, cfg2 = queue.pop(0)
                    running[gpu] = launch(gpu, idx, cfg2)
    print("[r4] complete")


if __name__ == '__main__':
    main()
