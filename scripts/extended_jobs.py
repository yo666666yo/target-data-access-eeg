"""Write the job queue for one experiment of results/extended/PLAN.md.

    python scripts/extended_jobs.py e4 > results/extended/q_e4.txt
    scripts/run_queue.sh results/extended/q_e4.txt "2 3 6" 3

One line per run, ``name|log_dir|runner arguments``, longest jobs first
(PhysionetMI folds take hours; the other two datasets minutes).  Every run uses
the paper's training policy; only the flags named in the plan change.
"""

import argparse
import os

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

COMMON = ("--weighting equal --normalization outer_train_scaler --epochs 50 "
          "--batch_size 64 --lr 0.001 --wd 0.0001")

DATASETS = {
    "physionet": ("PhysionetMI", ""),
    "2a": ("BNCI2014_001",
           "--data-source official-gdf --official-gdf-root "
           + os.path.join(ROOT, ".cache", "bciciv_2a")),
    "002": ("BNCI2014_002", ""),
}
LONGEST_FIRST = ("physionet", "2a", "002")
SEEDS = (0, 1, 2)

ARMS = {
    "SRC": "",
    "EA": "--euclidean_alignment",
    "SUP": "--target_supervised",
    "EASUP": "--euclidean_alignment --target_supervised",
}

# E4: shares at which each available trial is drawn about 2.0 times per epoch,
# as on BNCI2014-002 at the default share (Sec. 2.2 of the paper).
E4_SHARES = {"2a": 0.156, "physionet": 0.012}


def _line(name, log_dir, *parts):
    args = " ".join(p for p in parts if p)
    return f"{name}|{log_dir}|{args}"


def jobs_e1():
    """SRC and SUP re-run with AdaBN scoring (E2), plus the label-free arm."""
    arms = {
        "SRC": "--adabn_eval",
        "SUP": "--target_supervised --adabn_eval",
        "EXP": "--target_label_free_exposure",
    }
    for key in LONGEST_FIRST:
        dataset, dsargs = DATASETS[key]
        for arm, armargs in arms.items():
            for seed in SEEDS:
                yield _line(f"e1_{key}_{arm}_s{seed}", f"results/extended/e1_{key}",
                            "--variant eegnet", f"--dataset {dataset}", dsargs,
                            COMMON, armargs, f"--seed {seed}")


def jobs_e3():
    for key in LONGEST_FIRST:
        dataset, dsargs = DATASETS[key]
        for arm, armargs in ARMS.items():
            for seed in SEEDS:
                yield _line(f"e3_{key}_{arm}_s{seed}", f"results/extended/e3_{key}",
                            "--variant braindecode-shallow", f"--dataset {dataset}",
                            dsargs, COMMON, armargs, f"--seed {seed}")


def jobs_e4():
    for key in ("physionet", "2a"):
        dataset, dsargs = DATASETS[key]
        for arm in ("SUP", "EASUP"):
            for seed in SEEDS:
                yield _line(f"e4_{key}_{arm}_s{seed}", f"results/extended/e4_{key}",
                            "--variant eegnet", f"--dataset {dataset}", dsargs,
                            COMMON, ARMS[arm],
                            f"--target_sample_weight {E4_SHARES[key]}",
                            f"--seed {seed}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("experiment", choices=("e1", "e3", "e4"))
    args = p.parse_args()
    for line in {"e1": jobs_e1, "e3": jobs_e3, "e4": jobs_e4}[args.experiment]():
        print(line)


if __name__ == "__main__":
    main()
