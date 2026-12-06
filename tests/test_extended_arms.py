"""Tests for the arms added after the paper's grid.

The label-free exposure arm is only a control if it matches the supervised arm
in everything but the labels, AdaBN is only label-free if its statistics come
from the reference trials alone, and neither addition may change an identifier
or a training set that the paper's logs already record.  Those are the
properties asserted here.
"""

from __future__ import annotations

import argparse
import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments import paper_runner as pr  # noqa: E402
from experiments.mtl_weighting import build_criterion  # noqa: E402
from experiments.schema import protocol_id_v4, target_access_mode  # noqa: E402


class ProtocolIdentity(unittest.TestCase):

    def test_identifiers_written_before_the_new_arms_are_unchanged(self):
        self.assertEqual(
            protocol_id_v4(False, True, "outer_train_scaler"),
            "cross-subject-loso-v4-align-0-targetsup-1-"
            "normalization-outer_train_scaler")
        self.assertEqual(
            protocol_id_v4(True, False, "outer_train_scaler", True),
            "cross-subject-loso-v4-align-1-targetsup-0-"
            "normalization-outer_train_scaler-selection-heldout_subject")

    def test_exposure_arm_has_an_identifier_of_its_own(self):
        pid = protocol_id_v4(False, False, "outer_train_scaler",
                             target_exposure=True)
        self.assertTrue(pid.endswith("-targetexposure-1"))
        self.assertNotEqual(pid, protocol_id_v4(False, False,
                                                "outer_train_scaler"))

    def test_exposure_excludes_supervision(self):
        with self.assertRaises(ValueError):
            protocol_id_v4(False, True, "outer_train_scaler",
                           target_exposure=True)
        with self.assertRaises(ValueError):
            target_access_mode(False, True, True)

    def test_exposure_reads_signals_only(self):
        self.assertEqual(target_access_mode(False, False, True), "signals")
        self.assertEqual(target_access_mode(False, True), "labels")


class TrainingSetAssembly(unittest.TestCase):

    def setUp(self):
        rng = np.random.default_rng(0)
        self.Xs = rng.normal(size=(20, 3, 8)).astype(np.float32)
        self.ys = np.arange(20, dtype=np.int64) % 2
        self.Xa = rng.normal(size=(6, 3, 8)).astype(np.float32)
        self.ya = np.array([0, 1, 0, 1, 0, 1], dtype=np.int64)

    def test_source_only_set_is_passed_through_untouched(self):
        X, y, n = pr._assemble_training_set(
            self.Xs, self.ys, self.Xa, self.ya, False, False)
        self.assertIs(X, self.Xs)
        self.assertIs(y, self.ys)
        self.assertEqual(n, 0)

    def test_supervised_set_is_what_the_paper_runs_built(self):
        X, y, n = pr._assemble_training_set(
            self.Xs, self.ys, self.Xa, self.ya, True, False)
        np.testing.assert_array_equal(X, np.concatenate((self.Xs, self.Xa)))
        np.testing.assert_array_equal(y, np.concatenate((self.ys, self.ya)))
        self.assertEqual(n, len(self.ya))

    def test_exposure_matches_supervision_except_the_labels(self):
        Xs, ys, ns = pr._assemble_training_set(
            self.Xs, self.ys, self.Xa, self.ya, True, False)
        Xe, ye, ne = pr._assemble_training_set(
            self.Xs, self.ys, self.Xa, self.ya, False, True)
        np.testing.assert_array_equal(Xs, Xe)
        self.assertEqual(ns, ne)
        np.testing.assert_array_equal(ye[:len(self.ys)], ys[:len(self.ys)])
        self.assertTrue((ye[len(self.ys):] == pr.IGNORE_LABEL).all())
        np.testing.assert_array_equal(pr._labelled(ye), self.ys)

    def test_supervision_and_exposure_are_exclusive(self):
        with self.assertRaises(ValueError):
            pr._assemble_training_set(
                self.Xs, self.ys, self.Xa, self.ya, True, True)


class WithheldLabelsCarryNoLoss(unittest.TestCase):

    def test_loss_and_gradient_ignore_withheld_trials(self):
        torch.manual_seed(0)
        logits = torch.randn(10, 3, requires_grad=True)
        y = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2, 0])
        masked = y.clone()
        masked[6:] = pr.IGNORE_LABEL
        w = torch.tensor([1.0, 2.0, 0.5])
        loss = nn.CrossEntropyLoss(weight=w)(logits, masked)
        reference = nn.CrossEntropyLoss(weight=w)(logits[:6], y[:6])
        self.assertTrue(torch.allclose(loss, reference))
        loss.backward()
        self.assertTrue(torch.all(logits.grad[6:] == 0))

    def test_a_batch_of_withheld_trials_is_skipped_not_nan(self):
        class Tiny(nn.Module):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(4, 2)

            def forward(self, x):
                return {"main": self.fc(x.flatten(1))}

        torch.manual_seed(0)
        model = Tiny()
        before = [p.detach().clone() for p in model.parameters()]
        tasks = [pr.TaskConfig(name="main", n_classes=2, loss_weight=1.0)]
        criterion, _ = build_criterion(scheme="equal", task_names=["main"],
                                       n_cls_list=[2], initial_weights=[1.0])
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        X = torch.randn(8, 1, 2, 2)
        y = torch.full((8,), pr.IGNORE_LABEL, dtype=torch.long)
        loss, _ = pr.train_one_epoch(
            model, criterion, optimizer, DataLoader(TensorDataset(X, y),
                                                    batch_size=4),
            tasks, 2, "cpu", "eegnet")
        self.assertFalse(np.isnan(loss))
        for p, q in zip(model.parameters(), before):
            self.assertTrue(torch.equal(p, q))


class AdaBN(unittest.TestCase):

    def _model(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(5, 4), nn.BatchNorm1d(4),
                              nn.Dropout(0.5), nn.Linear(4, 2))
        model.train()
        with torch.no_grad():
            for _ in range(5):
                model(torch.randn(32, 5))
        return model

    def test_statistics_come_from_the_reference_alone(self):
        model = self._model()
        reference = torch.randn(40, 5) * 3.0 + 2.0
        adapted = pr._adapt_batchnorm(copy.deepcopy(model), reference, "cpu")
        with torch.no_grad():
            h = adapted[0](reference)
        bn = adapted[1]
        self.assertTrue(torch.allclose(bn.running_mean, h.mean(0), atol=1e-5))
        self.assertTrue(torch.allclose(bn.running_var, h.var(0, unbiased=True),
                                       atol=1e-4))
        self.assertFalse(adapted.training)

    def test_weights_and_the_original_model_are_untouched(self):
        model = self._model()
        original = copy.deepcopy(model.state_dict())
        adapted = pr._adapt_batchnorm(copy.deepcopy(model),
                                      torch.randn(40, 5) + 5.0, "cpu")
        for key, value in model.state_dict().items():
            self.assertTrue(torch.equal(value, original[key]), key)
        for key in ("0.weight", "0.bias", "1.weight", "1.bias", "3.weight"):
            self.assertTrue(torch.equal(adapted.state_dict()[key],
                                        original[key]), key)

    def test_a_model_without_batchnorm_is_refused(self):
        with self.assertRaises(ValueError):
            pr._adapt_batchnorm(nn.Linear(5, 2), torch.randn(4, 5), "cpu")


class ShallowDecoder(unittest.TestCase):

    def test_builds_and_scores_one_logit_per_class(self):
        try:
            import braindecode  # noqa: F401
        except Exception as exc:  # pragma: no cover - optional dependency
            self.skipTest("braindecode unavailable: %s" % exc)
        args = argparse.Namespace(
            variant="braindecode-shallow", dataset="BNCI2014_001",
            weighting="equal", batch_size=64, epochs=1, lr=1e-3, wd=1e-4,
            lr_step_size=15, lr_gamma=0.5, patience=10, save_dir="unused")
        config = pr.make_config(args)
        self.assertFalse(config.transformer.use_transformer)
        model = pr.build_experiment_model(config, args, n_chan=22, T_input=1000)
        out = model(torch.randn(2, 1, 22, 1000))["main"]
        self.assertEqual(tuple(out.shape), (2, 4))
        self.assertTrue(any(isinstance(m, nn.modules.batchnorm._BatchNorm)
                            for m in model.modules()))


if __name__ == "__main__":
    unittest.main()
