"""Load only validated schema-v2 runs referenced by a result manifest."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.aggregate import manifest_identity_payload  # noqa: E402
from experiments.schema import SCHEMA_VERSION, canonical_sha256, validate_log  # noqa: E402


def load_manifest(results_dir="results"):
    path = Path(results_dir) / "run_manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"schema-v2 manifest not found: {path}")
    with open(path, encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest.get("schema_version_required") != SCHEMA_VERSION:
        raise ValueError(f"unsupported manifest schema: {manifest.get('schema_version_required')}")
    manifest_id = manifest.get("manifest_id")
    manifest_payload = manifest_identity_payload(manifest)
    if not isinstance(manifest_id, str) or canonical_sha256(manifest_payload) != manifest_id:
        raise ValueError(f"manifest integrity check failed: {path}")
    manifest["_path"] = str(path.resolve())
    return manifest


def load_manifest_logs(results_dir="results", **filters):
    """Return manifest-backed, validated logs matching exact metadata filters."""
    manifest = load_manifest(results_dir)
    log_root = Path(manifest["log_dir"])
    if not log_root.is_absolute():
        log_root = Path(manifest["_path"]).parent / log_root
    logs = []
    for entry in manifest.get("entries", []):
        if entry.get("legacy_unversioned"):
            continue
        if any(entry.get(key) != value for key, value in filters.items() if value is not None):
            continue
        path = log_root / entry["path"]
        if not path.exists():
            raise FileNotFoundError(f"manifest references missing log: {path}")
        if entry.get("sha256"):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            if digest != entry["sha256"]:
                raise ValueError(f"log hash differs from manifest: {path}")
        with open(path, encoding="utf-8") as f:
            log = json.load(f)
        errors = validate_log(log, path=path)
        if errors:
            raise ValueError("; ".join(errors))
        expected_values = {
            "schema_version": log.get("schema_version"),
            "runner_version": log.get("runner_version"),
            "run_id": log.get("run_id"),
            "protocol_id": log.get("protocol", {}).get("protocol_id"),
            "dataset": log.get("dataset"),
            "variant": log.get("variant"),
            "weighting": log.get("weighting"),
            "seed": log.get("seed"),
            "metric": log.get("metric"),
        }
        for key, value in expected_values.items():
            if entry.get(key) != value:
                raise ValueError(
                    f"manifest metadata differs from log for {path}: {key}"
                )
        logs.append(log)
    if not logs:
        description = ", ".join(f"{key}={value}" for key, value in filters.items())
        raise ValueError(f"no validated logs match {description}")
    return manifest, logs


def mean_by_subject(logs, field="main_accuracy"):
    values = {}
    for log in logs:
        for subject, result in log["per_subject"].items():
            values.setdefault(str(subject), []).append(float(result[field]))
    return {subject: sum(items) / len(items) for subject, items in values.items()}


FACTORIZATION_CELLS = (
    (False, False),
    (False, True),
    (True, False),
    (True, True),
)


def factorization_cell(log):
    """Map a declared audit protocol to ``(heldout_selection, scaler_regime)``."""

    protocol = log["protocol"]
    normalization = protocol["normalization_mode"]
    if normalization not in {"within_trial", "outer_train_scaler"}:
        raise ValueError(
            "2x2 factorization accepts only within_trial or outer_train_scaler runs"
        )
    # A trial-split audit run declares the same selection_mode and
    # normalization_mode as a clean leave-one-subject-out run, so it would map
    # onto a legitimate cell and be averaged into it.  Refuse loudly instead.
    split_level = protocol.get("split_level", "subject")
    if split_level != "subject":
        raise ValueError(
            f"2x2 factorization accepts only subject-level folds, got split_level={split_level!r}"
        )
    return (
        protocol["selection_mode"] == "heldout_subject",
        normalization == "outer_train_scaler",
    )


def require_complete_factorization(logs):
    """Validate the balanced 2x2 design and return logs indexed by cell.

    A chart must not hide a missing seed or subject behind a mean.  This helper
    therefore enforces exactly the same seed set and held-out subject set for
    every protocol cell before any figure computes effects.
    """

    by_cell = {cell: [] for cell in FACTORIZATION_CELLS}
    for log in logs:
        by_cell[factorization_cell(log)].append(log)
    missing = [cell for cell in FACTORIZATION_CELLS if not by_cell[cell]]
    if missing:
        raise ValueError(f"incomplete 2x2 factorization; missing cells: {missing}")
    seed_sets = {
        cell: {int(log["seed"]) for log in by_cell[cell]}
        for cell in FACTORIZATION_CELLS
    }
    if len({tuple(sorted(values)) for values in seed_sets.values()}) != 1:
        raise ValueError(f"factorization seed sets differ: {seed_sets}")
    # Comparing seed *sets* would hide a cell that holds the same seed twice,
    # which is exactly what an accidentally duplicated arm looks like.
    duplicated = {
        cell: len(by_cell[cell])
        for cell in FACTORIZATION_CELLS
        if len(by_cell[cell]) != len(seed_sets[cell])
    }
    if duplicated:
        raise ValueError(f"factorization cells contain duplicate seeds: {duplicated}")
    subject_sets = {
        cell: {tuple(sorted(map(str, log["subjects"]))) for log in by_cell[cell]}
        for cell in FACTORIZATION_CELLS
    }
    if any(len(values) != 1 for values in subject_sets.values()) or len(
        {next(iter(values)) for values in subject_sets.values()}
    ) != 1:
        raise ValueError("factorization held-out subject sets differ across protocol cells")
    return by_cell


def factorization_subject_means(by_cell, field="main_accuracy"):
    """Return seed-averaged subject values per validated factorization cell."""

    values = {}
    for cell, logs in by_cell.items():
        values[cell] = mean_by_subject(logs, field=field)
    return values


def sort_subjects(subjects):
    """Sort numeric subject IDs naturally while preserving nonnumeric IDs."""

    def key(value):
        text = str(value)
        return (0, int(text)) if text.isdigit() else (1, text)

    return sorted(subjects, key=key)
