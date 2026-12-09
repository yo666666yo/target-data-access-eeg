"""Run and verify the paper's schema-v2 evidence gate.

The gate is intentionally separate from the historical ``logs/`` directory.
It runs only explicit, full-subject jobs and refuses to aggregate a partial or
unversioned set.  The default source is the locally cached official BCI
Competition IV 2a GDF release; a P300 run is deliberately not included because
the official loader currently covers BNCI2014_001 only.

Examples
--------
    python experiments/launch_formal_gate.py --scope anchor --parallel 6 \
        --gpus 0 1 2 3 4 5
    python experiments/launch_formal_gate.py --scope all --parallel 6 \
        --gpus 0 1 2 3 4 5
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.aggregate import aggregate, load_logs  # noqa: E402
from experiments.schema import (  # noqa: E402
    DATASET_EXPECTED_SUBJECT_IDS,
    RUNNER_VERSION,
    build_run_id,
    protocol_id,
    validate_log,
)


DATASET = "BNCI2014_001"
EXPECTED_SOURCE_SNAPSHOT_SHA256 = (
    "fd6f0dc7198d900ab577c7faffa398d0227d34e164b3a3e636d2dd7cf3022943"
)
EXPECTED_DATA_SOURCE_SHA256 = (
    "d59580c77dd2ea9d867a5b3737d6d1aa13aea982a6c2b3707071cd92d28bdbce"
)
EXPECTED_SOURCE_KIND = {
    "official-gdf": "official_bciciv_2a_gdf",
    "moabb": "moabb",
}
CORRECTED_VARIANTS = (
    ("eegnet", "equal"),
    ("minimal", "equal"),
    ("single", "equal"),
    ("recon", "equal"),
    ("metric", "equal"),
    ("difficulty-mtl", "kendall"),
    ("no-transformer", "kendall"),
    ("no-channel-attn", "kendall"),
    ("shared-channel-attn", "kendall"),
)
# EEGNet/equal under the corrected protocol is already part of the anchor.
# Keeping it out of the ablation arm makes --scope all a 36-identity design:
# 12 anchor cells plus 24 non-overlapping corrected ablation identities.
CORRECTED_ABLATION_VARIANTS = tuple(
    item for item in CORRECTED_VARIANTS if item[0] != "eegnet"
)


# Candidate leak-free preprocessings for the reference-strength control.  The
# first two differ only in the reduction axes of the same z-score, so the
# contrast isolates whether preserving the inter-channel amplitude ratio (which
# carries ERD/ERS lateralization) changes the result.
REFERENCE_NORMALIZATIONS = (
    "within_trial",
    "within_trial_global",
    "outer_train_scaler",
)


def build_ladder_runs(
    seeds: list[int], base_normalization: str
) -> list[dict[str, object]]:
    """Return the severity ladder: one clean arm plus three boundary crossings.

    Every arm shares the same architecture, budget and fold count.  Each of L1,
    L2 and L3 changes exactly one thing about what the pipeline is allowed to
    see, so their effects are directly comparable against the clean arm.
    """

    # Ordered by what the held-out subject exposes: nothing, then signals, then
    # labels, then labelled training trials.
    arms = (
        # rung, legacy_loso, normalization,               split_level, align
        ("CLEAN", False, base_normalization, "subject", False),
        ("ALIGN", False, base_normalization, "subject", True),
        ("POOL", False, "pooled_all_subject_scaler", "subject", False),
        ("SEL", True, base_normalization, "subject", False),
        ("SPLIT", False, base_normalization, "trial", False),
    )
    runs: list[dict[str, object]] = []
    for rung, legacy_loso, normalization, split_level, align in arms:
        protocol = protocol_id(legacy_loso, normalization, split_level, align)
        for seed in seeds:
            runs.append({
                "rung": rung,
                "variant": "eegnet",
                "weighting": "equal",
                "dataset": DATASET,
                "seed": seed,
                "legacy_loso": legacy_loso,
                "normalization": normalization,
                "split_level": split_level,
                "euclidean_alignment": align,
                "run_id": build_run_id("eegnet", "equal", DATASET, seed, protocol),
            })
    return runs


def build_runs(
    scope: str, seeds: list[int], base_normalization: str = "within_trial_global"
) -> list[dict[str, object]]:
    """Return the exact run matrix for a formal evidence scope."""

    runs: list[dict[str, object]] = []
    if scope == "reference":
        # Establishes that the paper's reference pipeline is at literature
        # strength before any audit claim is attached to it.
        for normalization in REFERENCE_NORMALIZATIONS:
            protocol = protocol_id(False, normalization, "subject")
            for seed in seeds:
                runs.append({
                    "variant": "eegnet",
                    "weighting": "equal",
                    "dataset": DATASET,
                    "seed": seed,
                    "legacy_loso": False,
                    "normalization": normalization,
                    "split_level": "subject",
                    "run_id": build_run_id(
                        "eegnet", "equal", DATASET, seed, protocol
                    ),
                })
        return runs
    if scope == "ladder":
        return build_ladder_runs(seeds, base_normalization)
    if scope in {"anchor", "all"}:
        for legacy_loso in (False, True):
            for normalization in ("within_trial", "outer_train_scaler"):
                protocol = protocol_id(legacy_loso, normalization)
                for seed in seeds:
                    runs.append({
                        "variant": "eegnet",
                        "weighting": "equal",
                        "dataset": DATASET,
                        "seed": seed,
                        "legacy_loso": legacy_loso,
                        "normalization": normalization,
                        "run_id": build_run_id(
                            "eegnet", "equal", DATASET, seed, protocol
                        ),
                    })
    if scope in {"ablation", "all"}:
        protocol = protocol_id(False, "within_trial")
        for variant, weighting in CORRECTED_ABLATION_VARIANTS:
            for seed in seeds:
                runs.append({
                    "variant": variant,
                    "weighting": weighting,
                    "dataset": DATASET,
                    "seed": seed,
                    "legacy_loso": False,
                    "normalization": "within_trial",
                    "run_id": build_run_id(
                        variant, weighting, DATASET, seed, protocol
                    ),
                })
    return runs


def command_for(run: dict[str, object], args: argparse.Namespace, log_dir: Path) -> list[str]:
    command = [
        sys.executable,
        str(ROOT / "experiments" / "paper_runner.py"),
        "--variant", str(run["variant"]),
        "--weighting", str(run["weighting"]),
        "--dataset", DATASET,
        "--seed", str(run["seed"]),
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--normalization", str(run["normalization"]),
        "--split_level", str(run.get("split_level", "subject")),
        "--data-source", args.data_source,
        "--official-gdf-root", args.official_gdf_root,
        "--log_dir", str(log_dir),
    ]
    if run["legacy_loso"]:
        command.append("--legacy_loso")
    if run.get("euclidean_alignment"):
        command.append("--euclidean_alignment")
    if args.overwrite:
        command.append("--overwrite")
    return command


def run_jobs(runs: list[dict[str, object]], args: argparse.Namespace, log_dir: Path) -> None:
    """Run jobs with bounded GPU concurrency and preserve per-run stdout."""

    if args.dry_run:
        for run in runs:
            print("$", subprocess.list2cmdline(command_for(run, args, log_dir)))
        return

    gpu_ids = args.gpus or list(range(args.parallel))
    if len(gpu_ids) < args.parallel:
        raise ValueError("--gpus must provide at least --parallel GPU IDs")
    queue = list(runs)
    running: dict[int, tuple[subprocess.Popen[bytes], dict[str, object], float, object]] = {}

    def launch(gpu: int, run: dict[str, object]):
        stdout_path = log_dir / f"{run['run_id']}.stdout.txt"
        stream = stdout_path.open("wb")
        environment = os.environ.copy()
        environment["CUDA_VISIBLE_DEVICES"] = str(gpu)
        process = subprocess.Popen(
            command_for(run, args, log_dir),
            cwd=str(ROOT),
            env=environment,
            stdout=stream,
            stderr=subprocess.STDOUT,
        )
        print(f"[launch] gpu={gpu} {run['run_id']}")
        return process, run, time.time(), stream

    log_dir.mkdir(parents=True, exist_ok=True)
    while queue and len(running) < args.parallel:
        gpu = gpu_ids[len(running)]
        running[gpu] = launch(gpu, queue.pop(0))

    failures: list[tuple[str, int]] = []
    while running:
        time.sleep(2)
        for gpu in list(running):
            process, run, started, stream = running[gpu]
            return_code = process.poll()
            if return_code is None:
                continue
            stream.close()
            del running[gpu]
            print(
                f"[done] gpu={gpu} {run['run_id']} exit={return_code} "
                f"wall={time.time() - started:.1f}s"
            )
            if return_code != 0:
                failures.append((str(run["run_id"]), int(return_code)))
            if queue:
                running[gpu] = launch(gpu, queue.pop(0))
    if failures:
        details = ", ".join(f"{run_id} (exit {code})" for run_id, code in failures)
        raise RuntimeError(f"formal gate jobs failed: {details}")


def verify_expected_logs(
    runs: list[dict[str, object]],
    log_dir: Path,
    *,
    data_source: str,
) -> None:
    """Reject missing, partial, malformed, or mismatched formal evidence."""

    expected_source_kind = EXPECTED_SOURCE_KIND[data_source]
    expected_by_id = {str(run["run_id"]): run for run in runs}
    if len(expected_by_id) != len(runs):
        raise RuntimeError("formal gate planning contains duplicate run identities")
    observed, skipped, duplicates = load_logs(log_dir, protocol_filter="all")
    if duplicates:
        raise RuntimeError(f"formal gate contains duplicate identities: {duplicates}")
    if len(observed) != len({str(log.get("run_id")) for log in observed}):
        raise RuntimeError("formal gate contains duplicate run_id values")
    by_id = {str(log.get("run_id")): log for log in observed}
    missing = sorted(set(expected_by_id) - set(by_id))
    unexpected = sorted(set(by_id) - set(expected_by_id))
    if missing or unexpected:
        raise RuntimeError(
            f"formal gate log set mismatch; missing={missing}, unexpected={unexpected}"
        )
    if skipped:
        raise RuntimeError(f"formal gate rejected logs: {skipped[:3]}")
    expected_subjects = list(DATASET_EXPECTED_SUBJECT_IDS[DATASET])
    snapshot_hashes = set()
    data_source_hashes = set()
    for run_id, log in by_id.items():
        errors = validate_log(log, path=log_dir / f"{run_id}.json")
        if errors:
            raise RuntimeError(f"formal log {run_id} failed validation: {errors}")
        planned = expected_by_id[run_id]
        for field in ("variant", "weighting", "seed", "legacy_loso", "normalization"):
            if log.get(field) != planned.get(field):
                raise RuntimeError(
                    f"formal log {run_id} has {field}={log.get(field)!r}; "
                    f"planned {planned.get(field)!r}"
                )
        # Every protocol dimension must be re-derived here.  Omitting one lets a
        # log whose run_id matches the plan carry a different protocol, which is
        # exactly the mislabelling this gate exists to prevent.
        planned_protocol = protocol_id(
            bool(planned["legacy_loso"]),
            str(planned["normalization"]),
            str(planned.get("split_level", "subject")),
            bool(planned.get("euclidean_alignment", False)),
        )
        if log.get("protocol", {}).get("protocol_id") != planned_protocol:
            raise RuntimeError(
                f"formal log {run_id} has protocol mismatch: "
                f"{log.get('protocol', {}).get('protocol_id')!r} != {planned_protocol!r}"
            )
        if log.get("runner_version") != RUNNER_VERSION:
            raise RuntimeError(
                f"formal log {run_id} has runner_version={log.get('runner_version')!r}; "
                f"expected {RUNNER_VERSION!r}"
            )
        if list(log["subjects"]) != expected_subjects:
            raise RuntimeError(
                f"formal log {run_id} is not full-subject evidence: {log['subjects']}"
            )
        source = log["provenance"]["data_source"]
        if source.get("dataset_id") != DATASET:
            raise RuntimeError(f"formal log {run_id} has wrong data source: {source}")
        if source.get("kind") != expected_source_kind:
            raise RuntimeError(
                f"formal log {run_id} has source kind {source.get('kind')!r}; "
                f"expected {expected_source_kind!r} for --data-source {data_source}"
            )
        snapshot_hash = log["provenance"]["source_snapshot"]["sha256"]
        data_source_hash = source["source_sha256"]
        snapshot_hashes.add(snapshot_hash)
        data_source_hashes.add(data_source_hash)
        if data_source == "official-gdf" and snapshot_hash != EXPECTED_SOURCE_SNAPSHOT_SHA256:
            raise RuntimeError(
                f"formal log {run_id} has source snapshot {snapshot_hash!r}; "
                f"expected frozen snapshot {EXPECTED_SOURCE_SNAPSHOT_SHA256!r}"
            )
        if data_source == "official-gdf" and data_source_hash != EXPECTED_DATA_SOURCE_SHA256:
            raise RuntimeError(
                f"formal log {run_id} has official data SHA {data_source_hash!r}; "
                f"expected {EXPECTED_DATA_SOURCE_SHA256!r}"
            )
    if data_source == "official-gdf":
        if snapshot_hashes != {EXPECTED_SOURCE_SNAPSHOT_SHA256}:
            raise RuntimeError(f"formal gate mixes source snapshots: {sorted(snapshot_hashes)}")
        if data_source_hashes != {EXPECTED_DATA_SOURCE_SHA256}:
            raise RuntimeError(f"formal gate mixes official data sources: {sorted(data_source_hashes)}")


def write_release_evidence(results_dir: Path, manifest: dict[str, object], scope: str) -> None:
    """Record the hardware continuation boundary beside the release manifest."""

    if scope != "all":
        return
    results_dir.mkdir(parents=True, exist_ok=True)
    note = (
        "# Formal evidence hardware boundary\n\n"
        "The 36-identity official-GDF release bundle was completed across a\n"
        "hardware continuation boundary. The 12 EEGNet anchor identities and\n"
        "the three corrected `minimal/equal` identities were completed locally\n"
        "on the RTX 4060. The remaining 21 non-overlapping corrected-ablation\n"
        "identities were completed as Slurm job `1020790` on `gpu12` with\n"
        "8x V100 GPUs through `school-jump -> gpu22`.\n\n"
        "This boundary is disclosed for reproducibility; no hardware effect is\n"
        "estimated or used as a scientific factor. The gate requires every log\n"
        "to be schema-v2, full-subject (`1..9`), and consistent with the same\n"
        f"runner version `{RUNNER_VERSION}`, frozen source snapshot\n"
        f"`{EXPECTED_SOURCE_SNAPSHOT_SHA256}`, and official data SHA\n"
        f"`{EXPECTED_DATA_SOURCE_SHA256}`. The corresponding manifest is\n"
        f"`{manifest['manifest_id']}` with `{len(manifest['entries'])}` entries.\n"
    )
    (results_dir / "cross_hardware_boundary.md").write_text(
        note,
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scope",
        choices=("anchor", "ablation", "all", "reference", "ladder"),
        default="all",
    )
    parser.add_argument(
        "--base-normalization",
        choices=REFERENCE_NORMALIZATIONS,
        default="within_trial_global",
        help=("Leak-free preprocessing shared by every rung of the ladder. "
              "Set this to whichever arm the --scope reference control selects."),
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=64)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument("--gpus", type=int, nargs="+", default=None)
    parser.add_argument("--data-source", choices=("official-gdf", "moabb"), default="official-gdf")
    parser.add_argument("--official-gdf-root", default=str(ROOT / ".cache" / "bciciv_2a"))
    parser.add_argument("--log-dir", default=str(ROOT / ".scratch" / "formal_gate" / "logs"))
    parser.add_argument("--results-dir", default=str(ROOT / ".scratch" / "formal_gate" / "results"))
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--skip-run", action="store_true", help="Only verify and aggregate existing logs.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.parallel < 1:
        raise ValueError("--parallel must be positive")
    if args.data_source == "official-gdf" and not Path(args.official_gdf_root).exists():
        raise FileNotFoundError(f"official data root does not exist: {args.official_gdf_root}")

    runs = build_runs(args.scope, args.seeds, args.base_normalization)
    if not runs:
        raise ValueError("the selected scope produced no runs")
    log_dir = Path(args.log_dir)
    results_dir = Path(args.results_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[gate] scope={args.scope} source={args.data_source} "
        f"runs={len(runs)} seeds={args.seeds} log_dir={log_dir}"
    )
    if args.dry_run:
        run_jobs(runs, args, log_dir)
        return
    if not args.skip_run:
        run_jobs(runs, args, log_dir)
    verify_expected_logs(runs, log_dir, data_source=args.data_source)
    manifest = aggregate(
        log_dir=log_dir,
        out_dir=results_dir,
        protocol_filter="all",
        allow_partial=False,
    )
    write_release_evidence(results_dir, manifest, args.scope)
    print(
        f"[gate] PASS accepted={len(manifest['entries'])} "
        f"manifest={manifest['manifest_id']} results={results_dir}"
    )


if __name__ == "__main__":
    main()
