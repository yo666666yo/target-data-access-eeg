"""Round-2 staged re-evaluation under the corrected LOSO + within-trial-zscore protocol.

Per reviewer (round 2): IF the gate (eegnet, minimal) recovers to ~0.55+, then
re-test these in order before re-opening the full ablation table:

  - single             (single-task, full hybrid arch)            x 3 seeds
  - no-transformer     (single-task, no transformer)              x 3 seeds
  - no-channel-attn    (single-task, full hybrid no SE attention) x 3 seeds
  - difficulty-mtl     (full flagship + kendall, ONE MTL variant) x 3 seeds

12 runs total. ~10-20 min/run x 12 / 6 GPUs ~= 20-40 min wall.

Only re-opens block-A/B/C/D variants if difficulty-mtl shows a meaningful gain.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
RUNNER = str(Path(__file__).with_name('paper_runner.py'))

S2_RUNS = []
for variant, weighting in [('single', 'equal'),
                           ('no-transformer', 'kendall'),
                           ('no-channel-attn', 'kendall'),
                           ('difficulty-mtl', 'kendall')]:
    for seed in [0, 1, 2]:
        S2_RUNS.append({
            'variant': variant,
            'weighting': weighting,
            'dataset': 'BNCI2014_001',
            'seed': seed,
            'run_id': f"{variant}_{weighting}_BNCI2014_001_s{seed}",
        })

PARALLEL = 6
GPUS = [0, 1, 2, 3, 4, 5]
EPOCHS = 100


def cmd_for(cfg):
    return [PY, RUNNER,
            '--variant', cfg['variant'],
            '--weighting', cfg['weighting'],
            '--dataset', cfg['dataset'],
            '--seed', str(cfg['seed']),
            '--epochs', str(EPOCHS)]


def main():
    print(f"[stage2] {len(S2_RUNS)} runs, parallel={PARALLEL}, epochs={EPOCHS}")
    queue = list(enumerate(S2_RUNS))
    running = {}

    def launch(gpu, idx, cfg):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = cmd_for(cfg)
        log = open(Path('logs') / f"{cfg['run_id']}.stdout.txt", 'w')
        print(f"[launch] gpu={gpu} {cfg['run_id']}  ({idx+1}/{len(S2_RUNS)})")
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
    print("[stage2] complete")


if __name__ == '__main__':
    main()
