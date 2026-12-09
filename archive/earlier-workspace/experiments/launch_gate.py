"""Round-1 review gate: run EEGNet + minimal-baseline on BNCI2014_001 LOSO.

Reviewer (gpt-5.4 xhigh, round 1) recommended this as the single most informative
diagnostic to distinguish "MTL is wrong" from "training pipeline is broken":

  - eegnet (stock EEGNet-8,2)  x 3 seeds   on BNCI2014_001
  - minimal (single + no-tf + no-attn) x 3 seeds   on BNCI2014_001

If EEGNet hits ~0.55-0.60 (literature SOTA), the MTL-stack is the problem.
If EEGNet also lands at ~0.47, the preprocessing pipeline is the problem.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNNER = str(Path(__file__).with_name('paper_runner.py'))

GATE_RUNS = []
for variant in ['eegnet', 'minimal']:
    for seed in [0, 1, 2]:
        GATE_RUNS.append({
            'variant': variant,
            'weighting': 'equal',
            'dataset': 'BNCI2014_001',
            'seed': seed,
            'run_id': f"{variant}_equal_BNCI2014_001_s{seed}",
        })

PARALLEL = 6  # 6 runs total; map 1-to-1 to GPUs 0..5
GPUS = [0, 1, 2, 3, 4, 5]
EPOCHS = 100  # bump from 50 to give EEGNet a fair shot
PATIENCE_NOTE = "patience stays at 10 (config default); reviewer deferred this"


def cmd_for(cfg):
    return [PY, RUNNER,
            '--variant', cfg['variant'],
            '--weighting', cfg['weighting'],
            '--dataset', cfg['dataset'],
            '--seed', str(cfg['seed']),
            '--epochs', str(EPOCHS)]


def main():
    print(f"[gate] {len(GATE_RUNS)} runs, parallel={PARALLEL}, epochs={EPOCHS}")
    print(f"[note] {PATIENCE_NOTE}")
    queue = list(enumerate(GATE_RUNS))
    running = {}

    def launch(gpu, idx, cfg):
        env = os.environ.copy()
        env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        cmd = cmd_for(cfg)
        log = open(Path('logs') / f"{cfg['run_id']}.stdout.txt", 'w')
        print(f"[launch] gpu={gpu} {cfg['run_id']}  ({idx+1}/{len(GATE_RUNS)})")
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
    print("[gate] complete")


if __name__ == '__main__':
    main()
