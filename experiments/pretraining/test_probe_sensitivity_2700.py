"""Check the six-cell wrapper with synthetic values and a fake fit callable."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import probe_sensitivity_2700 as run
import probe_sensitivity_time_to_performance as prior_driver


def score_row(base, task):
    return {**dict.fromkeys(base.COMMON_FIELDS, "fixture"), "dataset": "fixture", "target": task,
            "seed": base.SEEDS[0], "task": task, "score": 0.6, "reference_validation_mean": 0.5,
            "reference_validation_std": 0.25}


def fit_fixture(*args):
    return {"score": 0.75, "training_centered_rms": 0.1, "seconds": 1.0, "iteration_limit_count": 0,
            "labels": [{"label_index": 0, "selected_c": 0.01, "iter_limit_reached": False, "fit_seconds": 1.0}]}


class Test2700Driver(unittest.TestCase):
    def test_dispatch_four_cells_and_resume_without_touching_prior_driver(self):
        original_cells, original_output = prior_driver.CELLS.copy(), prior_driver.OUTPUT
        with TemporaryDirectory() as directory:
            base = run.runtime(Path(directory))
            probe = SimpleNamespace(fit_validation=Mock(side_effect=fit_fixture), utc=lambda: "fixture")
            identity = {**dict.fromkeys(base.FIT_FIELDS, "fixture"),
                        "weights": {cell: {"score_sha256": cell} for cell in run.CELLS}}
            cv, ridge = (("fixture", name, base.SEEDS[0]) for name in ("classification", "regression"))
            fast = {cell: {cv: score_row(base, "classification"), ridge: score_row(base, "regression")} for cell in run.CELLS}
            retained = {cell: {cv: {"score": 0.87, "arm": cell}, ridge: fast[cell][ridge]} for cell in run.REUSED}
            features = {(cell, "fixture"): object() for cell in run.NEW_CELLS}
            inputs = identity, fast, features, {cv: object()}, {cv: 1}, retained, {}, {}
            with patch.object(base, "load_panel", return_value={"datasets": {"fixture": {}}}):
                first = run.fit_all(base, probe, inputs)
                self.assertEqual(probe.fit_validation.call_count, 4)
                for cell in run.REUSED:
                    self.assertIs(first[cell], retained[cell])
                    self.assertFalse((base.OUTPUT / "progress" / cell).exists())
                for cell in run.NEW_CELLS:
                    self.assertIs(first[cell][ridge], fast[cell][ridge])
                    self.assertEqual(first[cell][cv]["arm"], cell)
                self.assertEqual(run.fit_all(base, probe, inputs), first)
                self.assertEqual(probe.fit_validation.call_count, 4)
                run.atomic_json(base.progress_path("A-s0", cv), {**first["A-s0"][cv], "arm": "B-s0"})
                with self.assertRaisesRegex(ValueError, "provenance"):
                    run.fit_all(base, probe, inputs)
        self.assertEqual(prior_driver.CELLS, original_cells)
        self.assertEqual(prior_driver.OUTPUT, original_output)

    def test_unreviewed_hash_rejected_before_any_audit_or_fit(self):
        with TemporaryDirectory() as directory, patch.object(run, "evidence") as audit, patch.object(run, "fit_all") as fit:
            base = run.runtime(Path(directory))
            run.atomic_json(base.OUTPUT / "input-lock.json", {"fixture": True})
            with self.assertRaisesRegex(ValueError, "reviewed input-lock"):
                run.run(base, object(), {}, "incorrect")
            audit.assert_not_called()
            fit.assert_not_called()

    def test_named_contrasts_keep_prior_b1800_separate(self):
        base = run.runtime()
        panel = run.load_panel()
        cells = {"B0-s0": (0.70, 0.71), "B0-s1": (0.72, 0.73), "A-s0": (0.75, 0.76), "A-s1": (0.76, 0.77),
                 "B-s0": (0.73, 0.78), "B-s1": (0.74, 0.79), "B1800-s0": (0.68, 0.72), "B1800-s1": (0.67, 0.73)}
        arms, fast, fitted = {}, {}, {}
        for cell, (fixed, cv) in cells.items():
            fast[cell] = {(d, t, s): {"dataset": d, "task": spec["task"], "score": fixed}
                          for d, spec in panel["datasets"].items() for t in spec["targets"] for s in base.SEEDS}
            fitted[cell] = {key: {**row, "score": cv} for key, row in fast[cell].items()}

            def stats(score):
                return {"validation_z": score, "validation_z_by_seed": dict.fromkeys(map(str, base.SEEDS), score),
                        "validation_z_by_source": dict.fromkeys((spec["group"] for spec in panel["datasets"].values()), score),
                        "validation_z_by_dataset": dict.fromkeys(panel["datasets"], score),
                        "raw_metric_by_dataset": dict.fromkeys(panel["datasets"], score)}

            arms[cell] = {"fast": stats(fixed), "five_fold": stats(cv)}
        report = run.contrast_rows(arms, fast, fitted, base.METRICS)
        self.assertEqual(len(report), 2124)
        self.assertEqual({row["contrast"] for row in report}, {"B-A", "A-B0", "B-B0", "B2700-B1800"})
        mean = {r["contrast"]: r for r in report if r["scope"] == "overall" and r["training_seed"] == "paired_mean"}
        self.assertAlmostEqual(mean["B-A"]["fast_delta"], -0.02)
        self.assertAlmostEqual(mean["B-A"]["five_fold_delta"], 0.02)
        self.assertTrue(mean["B-A"]["direction_reversed"])
        self.assertAlmostEqual(mean["B2700-B1800"]["fast_delta"], 0.06)
        self.assertAlmostEqual(mean["B2700-B1800"]["five_fold_delta"], 0.06)
        self.assertEqual({r["metric"] for r in report}, {"auprc", "micro_auprc", "pearson_r", "validation_z"})

    def test_full_export_binds_six_cells_and_separate_prior_receipts(self):
        from probe_sensitivity import write_temporary

        with TemporaryDirectory() as directory:
            base = run.runtime(Path(directory))
            probe = SimpleNamespace(utc=lambda: "fixture", write_temporary=write_temporary)
            panel = run.load_panel()
            identity = {**dict.fromkeys(base.FIT_FIELDS, "fixture"),
                        "weights": {cell: {"score_sha256": cell} for cell in run.CELLS},
                        "prior_reuse": {"validation": {cell: {"sha256": cell} for cell in run.PRIOR_B_CELLS}}}
            fast, cv, labels = {}, {}, {}
            for cell in run.CELLS:
                fast[cell], cv[cell] = {}, {}
                for dataset, spec in panel["datasets"].items():
                    for target in spec["targets"]:
                        for seed in base.SEEDS:
                            key = dataset, target, seed
                            task = spec["task"]
                            row = {**score_row(base, task), "dataset": dataset, "group": spec["group"],
                                   "target": target, "seed": seed, "z": 0.4}
                            fast[cell][key] = row
                            labels[key] = 0 if task == "regression" else 5 if task == "multilabel" else 1
                            if task == "regression":
                                cv[cell][key] = row
                            else:
                                fit = fit_fixture()
                                report = [dict(fit["labels"][0], label_index=i) for i in range(labels[key])]
                                cv[cell][key] = {**base.fit_identity(row, cell, identity["weights"][cell], identity),
                                                **fit, "labels": report, "z": 1.0}
                                if cell in run.NEW_CELLS:
                                    path = base.progress_path(cell, key)
                                    path.parent.mkdir(parents=True, exist_ok=True)
                                    run.atomic_json(path, cv[cell][key])
            refs = {cell: cv[cell] for cell in run.REUSED}
            earlier_fast = {f"B1800-s{seed}": fast[f"B-s{seed}"] for seed in (0, 1)}
            earlier_cv = {f"B1800-s{seed}": cv[f"B-s{seed}"] for seed in (0, 1)}
            run.atomic_json(base.OUTPUT / "input-lock.json", identity)
            run.atomic_json(base.OUTPUT / "pin-lock.json", {})
            completion = run.export_results(base, probe, (identity, fast, {}, {}, labels, refs, earlier_fast, earlier_cv), cv, 0)
            self.assertEqual(len(completion["result_sha256"]), 538)
            self.assertEqual(completion["total_2700_rows_per_probe"], 864)
            self.assertEqual(completion["separate_reused_b_1800_rows_per_probe"], 288)
            summary = run.load_json(base.OUTPUT / "summary.json")
            self.assertEqual(set(summary["arms"]), set(run.CELLS))
            self.assertEqual(set(summary["earlier_B_1800"]), {"B1800-s0", "B1800-s1"})
            for cell in run.CELLS:
                self.assertEqual(len(run.load_json(base.OUTPUT / f"{cell}-validation-144.json")["results"]), 144)


if __name__ == "__main__":
    unittest.main()
