"""Run one queued job, reading its arguments from a file.

    python scripts/job.py <job file>

On a shared machine the process table is readable by every user, and a
runner's flags name the datasets and arms.  Going through this wrapper, the
table shows only this script and a job file.  The target script still sees
exactly the argv a direct invocation would give it, so the command the runner
records in its provenance is unchanged.

The job file holds the arguments for experiments/paper_runner.py.  A first
token of the form ``--entry=<path>`` (relative to the repository root) runs
another script instead, e.g. ``--entry=experiments/verify_controls.py``.
"""

import os
import runpy
import shlex
import sys


def main():
    if len(sys.argv) != 2:
        raise SystemExit("usage: job.py <job file>")
    with open(sys.argv[1], encoding="utf-8") as handle:
        args = shlex.split(handle.read())
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    entry = os.path.join("experiments", "paper_runner.py")
    if args and args[0].startswith("--entry="):
        entry = args.pop(0).split("=", 1)[1]
    script = os.path.join(root, entry)
    sys.argv = [script, *args]
    # A script run directly gets its own directory as sys.path[0].
    sys.path[0] = os.path.dirname(script)
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
