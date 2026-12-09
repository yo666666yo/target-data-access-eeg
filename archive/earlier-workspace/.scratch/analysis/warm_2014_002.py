import time
from experiments.paper_runner import MoabbDataSource, make_config
import argparse
ns = argparse.Namespace(dataset="BNCI2014_002", variant="eegnet", weighting="equal",
                        batch_size=64, epochs=1, lr=1e-3, wd=0.0, save_dir="checkpoints",
                        lr_step_size=15, lr_gamma=0.5, patience=10)
src = MoabbDataSource(make_config(ns))
print("subjects:", len(src.subject_list), flush=True)
t0 = time.time()
for i, s in enumerate(src.subject_list, 1):
    X, y, _ = src.get_data([s])
    if i % 15 == 0:
        print(f"{i}/{len(src.subject_list)} t={time.time()-t0:.0f}s", flush=True)
print(f"[warm] done in {time.time()-t0:.0f}s", flush=True)
