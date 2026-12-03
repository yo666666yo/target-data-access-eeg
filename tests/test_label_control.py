"""Tests for the masked label control of the supervised arm.

The control is only worth running if it differs from SUP in the label gradient
and in nothing else.  So these check that: the masked trials are drawn, batched
and scored exactly as under SUP; no target label reaches the loss, not even as
a class count; the masked arm can never share an identifier or a log name with
SUP, nor be read back as SUP by the analysis; and the default path, and every
identifier issued before the mode existed, are unchanged.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "EEGNets"))
sys.path.insert(0, str(ROOT / "configs"))

import torch  # noqa: E402
from torch import nn  # noqa: E402

from analysis.v4_stats import condition_of  # noqa: E402
from experiments import paper_runner as pr  # noqa: E402
from experiments.schema import (  # noqa: E402
    TARGET_ACCESS_MODES,
    protocol_id_v4,
    target_access_mode,
    validate_log,
)

RELEASED_SUP_LOG = (
    ROOT / "results" / "v4_2a" /
    "eegnet_equal_BNCI2014_001_s0__cross-subject-loso-v4-align-0-targetsup-1-"
    "normalization-outer_train_scaler.json")


class SchemaTests(unittest.TestCase):

    def test_default_identifiers_are_those_already_issued(self):
        # Every released log was named before the mode existed; the default
        # must reproduce those names exactly or they stop pairing.
        self.assertEqual(
            protocol_id_v4(False, True, "outer_train_scaler"),
            "cross-subject-loso-v4-align-0-targetsup-1-"
            "normalization-outer_train_scaler")
        self.assertEqual(
            protocol_id_v4(False, True, "outer_train_scaler",
                           target_label_mode="supervised"),
            protocol_id_v4(False, True, "outer_train_scaler"))

    def test_masked_identifier_cannot_collide_with_sup(self):
        sup = protocol_id_v4(False, True, "outer_train_scaler")
        masked = protocol_id_v4(False, True, "outer_train_scaler",
                                target_label_mode="masked")
        self.assertNotEqual(sup, masked)
        self.assertTrue(masked.endswith("-targetlabels-masked"))
        self.assertTrue(masked.startswith(sup))

    def test_masking_needs_target_trials_in_training(self):
        with self.assertRaises(ValueError):
            protocol_id_v4(False, False, "outer_train_scaler",
                           target_label_mode="masked")
        with self.assertRaises(ValueError):
            target_access_mode(True, False, "masked")

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            protocol_id_v4(False, True, "outer_train_scaler",
                           target_label_mode="shuffled")

    def test_masked_access_is_label_free(self):
        self.assertEqual(target_access_mode(False, True, "masked"), "signals")
        self.assertEqual(target_access_mode(True, True, "masked"), "signals")
        self.assertIn("signals", TARGET_ACCESS_MODES)
        # The four grid conditions keep their names.
        self.assertEqual(target_access_mode(False, False), "none")
        self.assertEqual(target_access_mode(True, False), "signals")
        self.assertEqual(target_access_mode(False, True), "labels")
        self.assertEqual(target_access_mode(True, True), "signals_and_labels")

    @unittest.skipUnless(RELEASED_SUP_LOG.exists(), "released logs not present")
    def test_validator_rederives_a_masked_log_with_its_own_mode(self):
        log = json.loads(RELEASED_SUP_LOG.read_text(encoding="utf-8"))
        baseline = set(validate_log(log))

        masked = json.loads(json.dumps(log))
        p = masked["protocol"]
        p["target_label_mode"] = "masked"
        p["protocol_id"] = protocol_id_v4(False, True, "outer_train_scaler",
                                          target_label_mode="masked")
        p["target_access"] = target_access_mode(False, True, "masked")
        masked["run_id"] = masked["run_id"].replace(
            "outer_train_scaler", "outer_train_scaler-targetlabels-masked")
        # Whatever the validator says about the released log, a consistently
        # declared masked log must not add a protocol complaint to it.
        self.assertEqual(set(validate_log(masked)) - baseline, set())

        # A masked log that kept SUP's identifier or access is caught.
        wrong_id = json.loads(json.dumps(masked))
        wrong_id["protocol"]["protocol_id"] = log["protocol"]["protocol_id"]
        self.assertTrue(any("protocol_id mismatch" in e
                            for e in validate_log(wrong_id)))
        wrong_access = json.loads(json.dumps(masked))
        wrong_access["protocol"]["target_access"] = "labels"
        self.assertTrue(any("target_access" in e
                            for e in validate_log(wrong_access)))


class AnalysisTests(unittest.TestCase):

    @staticmethod
    def _log(align, sup, mode=None):
        protocol = {"normalization_mode": "outer_train_scaler",
                    "test_subject_used_for_model_selection": False,
                    "euclidean_alignment": align, "target_supervised": sup}
        if mode is not None:
            protocol["target_label_mode"] = mode
        return {"protocol": protocol}

    def test_masked_runs_are_never_read_as_sup(self):
        self.assertEqual(condition_of(self._log(False, True, "masked")), "SUPMASK")
        self.assertEqual(condition_of(self._log(True, True, "masked")), "EASUPMASK")

    def test_logs_without_the_field_keep_their_condition(self):
        self.assertEqual(condition_of(self._log(False, True)), "SUP")
        self.assertEqual(condition_of(self._log(True, True)), "EASUP")
        self.assertEqual(condition_of(self._log(False, False)), "SRC")
        self.assertEqual(condition_of(self._log(False, True, "supervised")), "SUP")

    @unittest.skipUnless(RELEASED_SUP_LOG.exists(), "released logs not present")
    def test_decomposition_is_exact_on_a_relabelled_copy_of_sup(self):
        # A "masked" arm that is really SUP must split the SUP gain into a
        # zero label term and an exposure term equal to the whole gain, and the
        # whole gain must be Table 2's.  This exercises the pairing, the seed
        # intersection and the sign conventions on real logs.
        from analysis import label_control as lc

        with tempfile.TemporaryDirectory() as tmp:
            for path in (ROOT / "results" / "v4_2a").glob(
                    "*align-0-targetsup-1-normalization-outer_train_scaler.json"):
                log = json.loads(path.read_text(encoding="utf-8"))
                log["protocol"]["target_label_mode"] = "masked"
                (Path(tmp) / path.name.replace(".json", "-masked.json")
                 ).write_text(json.dumps(log), encoding="utf-8")
            res = lc.analyse("BCI IV 2a", "results/v4_2a/*.json",
                             str(Path(tmp) / "*.json"))

        rows = {r["contrast"]: r for r in res["contrasts"]}
        total = rows["total: SUP - SRC"]["delta_pp"]
        self.assertAlmostEqual(rows["labels: SUP - SUPMASK"]["delta_pp"], 0.0)
        self.assertAlmostEqual(rows["exposure: SUPMASK - SRC"]["delta_pp"], total)
        self.assertAlmostEqual(total, 9.45, places=2)
        self.assertEqual(res["seeds"], [0, 1, 2])
        self.assertEqual(res["n_subjects"], 9)
        self.assertEqual(res["sup_source"], "main grid")


class LabelHelperTests(unittest.TestCase):

    def test_supervised_keeps_the_labels(self):
        y = np.array([0, 1, 1, 0])
        np.testing.assert_array_equal(pr._target_training_labels(y, "supervised"), y)

    def test_masked_replaces_every_label(self):
        y = np.array([0, 1, 1, 0], dtype=np.int64)
        got = pr._target_training_labels(y, "masked")
        self.assertEqual(got.shape, y.shape)
        self.assertEqual(got.dtype, y.dtype)
        self.assertTrue(np.all(got == pr.IGNORE_INDEX))

    def test_unknown_mode_is_refused(self):
        with self.assertRaises(ValueError):
            pr._target_training_labels(np.array([0, 1]), "shuffled")

    def test_class_weights_never_count_a_masked_trial(self):
        y = np.array([0, 0, 1, pr.IGNORE_INDEX, pr.IGNORE_INDEX])
        np.testing.assert_array_equal(pr._class_weight_labels(y), [0, 0, 1])
        clean = np.array([0, 1, 1])
        np.testing.assert_array_equal(pr._class_weight_labels(clean), clean)

    def test_masked_rows_add_nothing_to_the_loss_or_its_gradient(self):
        # The property the whole control rests on, checked on the loss the
        # runner actually builds: a class-weighted CrossEntropyLoss.
        torch.manual_seed(0)
        weights = torch.tensor([0.7, 1.3])
        ce = nn.CrossEntropyLoss(weight=weights)
        logits = torch.randn(8, 2, requires_grad=True)
        y_src = torch.tensor([0, 1, 1, 0, 1, 0])
        y_all = torch.cat([y_src, torch.full((2,), pr.IGNORE_INDEX)])

        loss_all = ce(logits, y_all)
        loss_src = ce(logits[:6], y_src)
        self.assertTrue(torch.allclose(loss_all, loss_src))
        loss_all.backward()
        self.assertTrue(torch.all(logits.grad[6:] == 0))
        self.assertTrue(torch.any(logits.grad[:6] != 0))


class SyntheticSource:
    """A small deterministic stand-in for a MOABB dataset."""

    def __init__(self, n_subjects=4, n_trials=40, n_chan=6, n_time=256,
                 n_classes=2, seed=7):
        self.subject_list = list(range(1, n_subjects + 1))
        self._blocks = {}
        rng = np.random.default_rng(seed)
        for s in self.subject_list:
            mixing = rng.normal(size=(n_chan, n_chan)) + 3.0 * np.eye(n_chan)
            latent = rng.normal(size=(n_trials, n_chan, n_time))
            X = np.einsum("cd,ndt->nct", mixing, latent).astype(np.float32)
            y = np.tile(np.arange(n_classes), n_trials // n_classes)
            self._blocks[s] = (X, y)

    def get_data(self, subjects):
        return (np.concatenate([self._blocks[s][0] for s in subjects]),
                np.concatenate([self._blocks[s][1] for s in subjects]), None)

    def provenance(self):
        return {"kind": "synthetic", "dataset_id": "BNCI2014_002",
                "source_urls": [], "source_sha256": "0" * 64}


class RunnerTests(unittest.TestCase):
    """Both arms on synthetic data, two epochs, on CPU."""

    def _run(self, log_dir, *extra):
        args = pr.build_parser().parse_args([
            "--variant", "eegnet", "--weighting", "equal",
            "--dataset", "BNCI2014_002", "--normalization", "outer_train_scaler",
            "--seed", "0", "--epochs", "2", "--log_dir", log_dir, *extra])
        seen = []
        real_train = pr.train_one_epoch

        def spy(model, criterion, optimizer, loader, *a, **k):
            seen.append(loader.dataset.tensors[1].numpy().copy())
            return real_train(model, criterion, optimizer, loader, *a, **k)

        with mock.patch.object(pr, "build_data_source",
                               return_value=SyntheticSource()), \
                mock.patch.object(pr, "train_one_epoch", spy), \
                mock.patch("torch.cuda.is_available", return_value=False):
            summary = pr.run(args)
        return summary, seen

    def test_masked_arm_differs_from_sup_in_the_labels_alone(self):
        with tempfile.TemporaryDirectory() as tmp:
            sup, sup_labels = self._run(tmp, "--target_supervised")
            masked, masked_labels = self._run(
                tmp, "--target_supervised", "--target_label_mode", "masked")

            self.assertEqual(sup["protocol"]["target_label_mode"], "supervised")
            self.assertEqual(masked["protocol"]["target_label_mode"], "masked")
            self.assertTrue(masked["run_id"].endswith("-targetlabels-masked"))
            self.assertEqual(masked["protocol"]["target_access"], "signals")
            # Two arms, two log files: the masked one cannot overwrite SUP's.
            self.assertEqual(len(list(Path(tmp).glob("*.json"))), 2)

        for subj, rec_sup in sup["per_subject"].items():
            rec_mask = masked["per_subject"][subj]
            c_sup, c_mask = rec_sup["controls"], rec_mask["controls"]
            # Drawn, batched and scored exactly as under SUP...
            for key in ("n_source_train", "n_source_val", "n_target_train",
                        "n_test", "samples_drawn_per_epoch", "steps_per_epoch",
                        "realized_target_fraction"):
                self.assertEqual(c_sup[key], c_mask[key], msg=key)
            self.assertEqual(rec_sup["test_labels"], rec_mask["test_labels"])
            # ...but no target label reaches the loss.
            self.assertEqual(c_sup["n_target_labelled"], c_sup["n_target_train"])
            self.assertEqual(c_mask["n_target_labelled"], 0)

        # Every training set the masked arm handed the optimizer carried
        # exactly its target trials as IGNORE_INDEX, and SUP's carried none.
        n_target = next(iter(sup["per_subject"].values()))["controls"]["n_target_train"]
        for labels in masked_labels:
            self.assertEqual(int(np.sum(labels == pr.IGNORE_INDEX)), n_target)
            self.assertTrue(np.all(labels[-n_target:] == pr.IGNORE_INDEX))
        for labels in sup_labels:
            self.assertFalse(np.any(labels == pr.IGNORE_INDEX))

    def test_masking_without_target_trials_is_refused_before_any_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = pr.build_parser().parse_args([
                "--variant", "eegnet", "--weighting", "equal",
                "--dataset", "BNCI2014_002", "--normalization",
                "outer_train_scaler", "--log_dir", tmp,
                "--target_label_mode", "masked"])
            with mock.patch.object(pr, "build_data_source") as source:
                with self.assertRaises(ValueError):
                    pr.run(args)
                source.assert_not_called()

    def test_masking_is_refused_where_an_aux_loss_reads_the_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            args = pr.build_parser().parse_args([
                "--variant", "metric", "--weighting", "equal",
                "--dataset", "BNCI2014_002", "--normalization",
                "outer_train_scaler", "--log_dir", tmp,
                "--target_supervised", "--target_label_mode", "masked"])
            with mock.patch.object(pr, "build_data_source") as source:
                with self.assertRaises(ValueError):
                    pr.run(args)
                source.assert_not_called()


if __name__ == "__main__":
    unittest.main()
