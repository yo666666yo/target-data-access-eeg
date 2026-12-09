# Earlier workspace

Everything from the lab machine's working copy of this study that is not
already in the repository: earlier code and figure scripts, the run logs of
the v3 "ladder" design that the paper's controls replaced, launcher and
watchdog scripts, control-audit outputs and scratch analyses. It is kept for
the record and is not needed to reproduce the paper; the current code is at
the repository root, the paper's logs are in `results/v4_*` and the later
checks in `results/extended/`.

Files are laid out under their original relative paths. Files the repository
already holds, in the same or a newer form, were left out, as were the Python
environment, the decoded-trial cache and the raw public datasets, which the
loaders fetch again.

Absolute paths were replaced before release: the lab machine's workspace by
`/home/USER/eeg-eval` (and other home-directory paths by `/home/USER/...`),
the cluster workspace in the slurm scripts by `/cluster/USER/eeg-eval`, and
environment paths by `/data/envs/USER`. Nothing else was altered, so scripts
here expect those placeholders to be edited before they run.
