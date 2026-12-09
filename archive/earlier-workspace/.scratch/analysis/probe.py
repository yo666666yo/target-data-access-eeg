import argparse, time, numpy as np
from experiments.paper_runner import (
    MoabbDataSource, make_config, _subject_blocks, within_trial_global_zscore, _tensorize)

ns = argparse.Namespace(dataset="PhysionetMI", variant="eegnet", weighting="equal",
                        batch_size=64, epochs=1, lr=1e-3, wd=0.0, save_dir="checkpoints",
                        lr_step_size=15, lr_gamma=0.5, patience=10)
t=time.time(); src = MoabbDataSource(make_config(ns)); print(f"construct {time.time()-t:.1f}s", flush=True)
subs = list(src.subject_list); print("subjects", len(subs), flush=True)

t=time.time(); blocks = _subject_blocks(src, subs, False); print(f"_subject_blocks {time.time()-t:.1f}s", flush=True)

train = subs[1:]
t=time.time(); X = np.concatenate([blocks[s][0] for s in train], axis=0); print(f"concat {time.time()-t:.1f}s shape={X.shape} {X.dtype} {X.nbytes/1e9:.2f}GB", flush=True)
t=time.time(); Xn = within_trial_global_zscore(X); print(f"zscore {time.time()-t:.1f}s", flush=True)
t=time.time(); T = _tensorize(Xn); print(f"tensorize {time.time()-t:.1f}s", flush=True)
