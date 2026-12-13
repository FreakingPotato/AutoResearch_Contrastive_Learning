"""Synthetic driver tests for the fixed contrast. No estimator is fitted."""

from copy import deepcopy
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import probe_sensitivity_time_to_performance as run


def fast_fixture(task, score):
    row = dict.fromkeys(run.COMMON_FIELDS, "fixture")
    return {**row, "dataset": "fixture", "target": task, "seed": run.SEEDS[0], "task": task,
            "score": score, "reference_validation_mean": 0.5, "reference_validation_std": 0.25}


def fit_fixture(*args):
    return {"score": 0.75, "training_centered_rms": 0.1, "seconds": 1.0, "iteration_limit_count": 0,
            "labels": [{"label_index": 0, "selected_c": 0.01, "iter_limit_reached": False, "fit_seconds": 1.0}]}


class TestDriver(unittest.TestCase):
    def test_dispatch_and_cache_preserve_prior_and_ridge_rows(self):
        model = SimpleNamespace(fit_validation=Mock(side_effect=fit_fixture), utc=lambda: "fixture")
        identity = {**dict.fromkeys(run.FIT_FIELDS, "fixture"),
                    "weights": {cell: {"score_sha256": cell} for cell in run.CELLS}}
        cv_key = "fixture", "classification", run.SEEDS[0]
        reg_key = "fixture", "regression", run.SEEDS[0]
        fast = {cell: {cv_key: fast_fixture("classification", 0.6), reg_key: fast_fixture("regression", 0.4)}
                for cell in run.CELLS}
        prior = {cv_key: {"score": 0.83, "arm": "B", "prior_receipt": True},
                 reg_key: fast[run.REUSE_CELL][reg_key]}
        features = {(cell, "fixture"): object() for cell in run.NEW_CELLS}
        with TemporaryDirectory() as directory, patch.object(run, "OUTPUT", Path(directory)), \
                patch.object(run, "load_panel", return_value={"datasets": {"fixture": {}}}):
            first = run.fit_new_cells(model, identity, fast, features, {cv_key: object()}, {cv_key: 1}, prior)
            self.assertEqual(model.fit_validation.call_count, 3)
            self.assertIs(first[run.REUSE_CELL], prior)
            for cell in run.NEW_CELLS:
                self.assertIs(first[cell][reg_key], fast[cell][reg_key])
                self.assertEqual(first[cell][cv_key]["arm"], cell)
                self.assertEqual(first[cell][cv_key]["z"], 1.0)
            self.assertFalse((run.OUTPUT / "progress" / run.REUSE_CELL).exists())
            self.assertEqual(run.fit_new_cells(model, identity, fast, features,
                                              {cv_key: object()}, {cv_key: 1}, prior), first)
            self.assertEqual(model.fit_validation.call_count, 3)
            corrupted = deepcopy(first["B-s1"][cv_key])
            corrupted["arm"] = "B"
            run.atomic_json(run.progress_path("B-s1", cv_key), corrupted)
            with self.assertRaisesRegex(ValueError, "provenance"):
                run.fit_new_cells(model, identity, fast, features, {cv_key: object()}, {cv_key: 1}, prior)

    def test_reject_wrong_launch_hash_before_audit_or_fit(self):
        with TemporaryDirectory() as directory, patch.object(run, "OUTPUT", Path(directory)), \
                patch.object(run, "evidence") as audit, patch.object(run, "fit_new_cells") as fit:
            run.atomic_json(run.OUTPUT / "input-lock.json", {"fictional": True})
            with self.assertRaisesRegex(ValueError, "reviewed input-lock"):
                run.run({}, object(), "not-the-locked-sha")
            audit.assert_not_called()
            fit.assert_not_called()

    def test_release_requires_review_and_preserves_originals(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "diagnostic"
            inputs = output / "inputs" / "B-s0"
            inputs.mkdir(parents=True)
            entries = [(inputs / name, root / name) for name in ("a.npy", "a.json")]
            for path, source in entries:
                source.write_text("original feature fixture")
                os.link(source, path)
            with patch.object(run, "OUTPUT", output), patch.object(run, "feature_entries", return_value=entries):
                pins = output / "pin-lock.json"
                run.atomic_json(pins, {str(path.relative_to(output)): run.inode(path) for path, _ in entries})
                lock = output / "input-lock.json"
                run.atomic_json(lock, {"private_feature_pin_sha256": run.sha(pins)})
                completion = output / "completion.json"
                run.atomic_json(completion, {"complete": True, "result_sha256": {
                    pins.name: run.sha(pins), lock.name: run.sha(lock),
                }})
                probe = SimpleNamespace(utc=lambda: "fixture")
                self.assertRaisesRegex(ValueError, "reviewed completion", run.release_inputs, {}, probe, "wrong")
                altered, original = entries[-1]
                altered.unlink()
                altered.write_text("foreign inode")
                self.assertRaisesRegex(ValueError, "retained feature path", run.release_inputs, {}, probe, run.sha(completion))
                self.assertTrue(all(path.is_file() for path, _ in entries))
                altered.unlink()
                os.link(original, altered)
                run.release_inputs({}, probe, run.sha(completion))
                self.assertFalse((output / "inputs").exists())
                self.assertTrue(all(source.read_text() == "original feature fixture" for _, source in entries))

    def test_train_seed_pairs_and_pair_mean_are_distinct_from_split_seeds(self):
        panel = run.load_panel()
        arms, fast, fitted = {}, {}, {}
        shift = {"B-s0": (0.75, 0.65), "B-s1": (0.60, 0.70), "B0-s0": (0.70, 0.70), "B0-s1": (0.62, 0.65)}
        for cell, (fixed_score, cv_score) in shift.items():
            base = {(dataset, target, seed): {"dataset": dataset, "task": spec["task"], "score": fixed_score}
                    for dataset, spec in panel["datasets"].items() for target in spec["targets"] for seed in run.SEEDS}
            fast[cell] = base
            fitted[cell] = {key: {**row, "score": cv_score} for key, row in base.items()}

            def method(score):
                return {"validation_z": score, "validation_z_by_seed": dict.fromkeys(map(str, run.SEEDS), score),
                        "validation_z_by_source": dict.fromkeys((d["group"] for d in panel["datasets"].values()), score),
                        "validation_z_by_dataset": dict.fromkeys(panel["datasets"], score),
                        "raw_metric_by_dataset": dict.fromkeys(panel["datasets"], score)}

            arms[cell] = {"fast": method(fixed_score), "five_fold": method(cv_score)}
        rows = run.contrasts(arms, fast, fitted)
        self.assertEqual(len(rows), 531)
        overall = {row["training_seed"]: row for row in rows if row["scope"] == "overall"}
        self.assertEqual(set(overall), {0, 1, "paired_mean"})
        for seed in (0, 1):
            self.assertTrue(overall[seed]["direction_reversed"])
        self.assertAlmostEqual(overall["paired_mean"]["fast_delta"], 0.015)
        self.assertAlmostEqual(overall["paired_mean"]["five_fold_delta"], 0.0)
        self.assertTrue({row["metric"] for row in rows} >= {"auprc", "micro_auprc", "pearson_r", "validation_z"})
        self.assertFalse(any("time" in row for row in rows))


if __name__ == "__main__":
    unittest.main()
