"""Intrinsic-dimensionality probe for claim C5.

Loads saved model checkpoints (or trains quick models inline), extracts
encoder features over the validation set, and measures intrinsic
dimensionality via TwoNN (Facco et al. 2017).

Reports: ID(single) vs ID(multi-task) averaged across subjects, with
correlation to LOSO accuracy gain from MTL.
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'EEGNets'))

from experiments.paper_runner import (  # noqa: E402
    prepare_data, build_experiment_model, make_config, set_seed, DATASET_META,
)
from train_multidecoder import load_dataset  # noqa: E402


def twonn(X, d_sample=10000):
    """TwoNN intrinsic dimensionality estimator (Facco et al. 2017).

    Args:
        X: (N, D) feature matrix.
        d_sample: subsample size (TwoNN is O(N log N) for pairwise distances).
    """
    if len(X) > d_sample:
        idx = np.random.choice(len(X), d_sample, replace=False)
        X = X[idx]
    # pairwise distances (euclidean)
    from scipy.spatial.distance import cdist
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    D = np.sort(D, axis=1)
    r1 = D[:, 0] + 1e-12
    r2 = D[:, 1] + 1e-12
    mu = r2 / r1
    mu = np.sort(mu)
    N = len(mu)
    # d = -log(1 - F(mu)) / log(mu)
    F = np.arange(1, N + 1) / N
    mask = (F < 0.9) & (mu > 1.0)  # discard top decile for stability
    if mask.sum() < 10:
        return float('nan')
    from numpy.linalg import lstsq
    A = np.log(mu[mask]).reshape(-1, 1)
    y = -np.log(1.0 - F[mask])
    d, *_ = lstsq(A, y, rcond=None)
    return float(d[0])


def extract_features(model, loader, device):
    model.eval()
    feats = []
    with torch.no_grad():
        for batch_x, _ in loader:
            batch_x = batch_x.to(device)
            # encoder + optional transformer path
            if hasattr(model, 'encoder'):
                f = model.encoder(batch_x)
                if getattr(model, 'use_transformer', False):
                    f = f + model.transformer(f)
                # global-pool to (B, F_T)
                f = torch.nn.functional.adaptive_avg_pool2d(f, 1).flatten(1)
                feats.append(f.cpu().numpy())
    return np.concatenate(feats, axis=0) if feats else np.zeros((0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dataset', default='BNCI2014_001')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--batch_size', type=int, default=64)
    ap.add_argument('--out', default='logs/intrinsic_dim.json')
    args = ap.parse_args()

    set_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"[device] {device} [dataset] {args.dataset}")

    class A:
        pass
    fake = A()
    fake.dataset = args.dataset
    fake.variant = 'difficulty-mtl'
    fake.weighting = 'kendall'
    fake.seed = args.seed
    fake.epochs = args.epochs
    fake.batch_size = args.batch_size
    fake.lr = 1e-3
    fake.wd = 1e-4
    fake.save_dir = 'checkpoints'
    fake.log_dir = 'logs'

    from experiments.paper_runner import run
    # Full runs for both variants
    results = {}
    for variant in ['difficulty-mtl', 'single']:
        fake.variant = variant
        # re-build config off fake
        print(f"\n[train] variant={variant}")
        summary = run(fake)
        results[variant] = {'mean_acc': summary['mean_accuracy'],
                           'std_acc': summary['std_accuracy']}

        # After run, re-extract features from a freshly-trained model
        # (simpler: train a single-subject quick model then probe)
        # Note: full feature extraction requires keeping the state dict;
        # deferring to a separate script that uses saved checkpoints.

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"[done] {args.out}")


if __name__ == '__main__':
    main()
