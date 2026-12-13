"""Run the registered post-hoc six-cell, 2700-step validation diagnostic."""

import argparse
from collections import Counter
import csv
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import json
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from time import monotonic

from panel_common import HERE, PANEL_SHA256, WIDTH, WORK, atomic_json, load_json, load_panel, sha


SOURCE = Path(__file__).resolve()
OUTPUT = HERE / "probe-sensitivity-2700"
PROTOCOL = HERE / "probe-sensitivity-2700.md"
PROTOCOL_SHA256 = "1ec0cd5e54ade78a576d210028ec63aaa8553d16363db4a8cd1f5885a671e99b"
EVIDENCE = HERE / "probe-sensitivity-2700-evidence.json"
EVIDENCE_SHA256 = "106587de8341f3cba142d4109930d9f388b37581519966662c7b98915314e9f1"
PRIOR_WRAPPER = HERE / "probe_sensitivity_time_to_performance.py"
PRIOR_WRAPPER_SHA256 = "6a67e45cf9501c4675c7f932842a2951d4d664dc590db57b3332f81204b1c914"
CELLS = {f"{method}-s{seed}": (method, seed, 2700) for method in ("B0", "A", "B") for seed in (0, 1)}
REUSED = ("B0-s0", "B0-s1")
NEW_CELLS = tuple(cell for cell in CELLS if cell not in REUSED)
PRIOR_B_CELLS = ("B-s0", "B-s1")
CONTRASTS = (("B-A", "B", "A", 2700), ("A-B0", "A", "B0", 2700), ("B-B0", "B", "B0", 2700),
             ("B2700-B1800", "B", "B", 1800))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def runtime(output=OUTPUT):
    """Configure an isolated instance of the frozen CPU driver helpers."""
    require(sha(PRIOR_WRAPPER) == PRIOR_WRAPPER_SHA256, "The previous reviewed driver changed.")
    spec = spec_from_file_location("_probe_2700_driver_helpers", PRIOR_WRAPPER)
    base = module_from_spec(spec)
    spec.loader.exec_module(base)
    base.OUTPUT = output
    base.CELLS = CELLS
    base.NEW_CELLS = NEW_CELLS
    base.REUSE_CELL = REUSED[0]
    return base


def locked_inputs(base):
    require(sha(PROTOCOL) == PROTOCOL_SHA256 and sha(EVIDENCE) == EVIDENCE_SHA256,
            "The registered protocol or evidence changed.")
    locked = load_json(EVIDENCE)
    reuse = locked["reuse"]
    require(locked["training_seeds"] == [0, 1] and locked["checkpoint_steps"] == {"B0": 2700, "A": 2700, "B": 2700}
            and locked["split_seeds"] == base.SEEDS and locked["cut"] == "validation"
            and set(locked["arms"]) == set(locked["lineage"]) == set(CELLS)
            and locked["new_refit_arms"] == list(NEW_CELLS) and reuse["reused_2700_arms"] == list(REUSED)
            and reuse["secondary_1800_arms"] == list(PRIOR_B_CELLS)
            and set(reuse["validation"]) == {*REUSED, *PRIOR_B_CELLS}
            and tuple(reuse[key] for key in ("classification_units_per_cell", "regression_units_per_cell",
                                             "label_level_cv_records_per_cell")) == (132, 12, 156),
            "The locked cells, reuse design or splits differ.")
    for name, digest in {**locked["source_sha256"], **base.SUPPORT_PINS}.items():
        base.verified_file({"file": name, "sha256": digest})
    base.verified_file(locked["fast_time_audit"])
    return locked


def native_audit(base, locked):
    sys.path.insert(0, str(base.PRETRAINING))
    from adaptive_evidence import audit_stage, paired_difference, stage_id

    panel = load_panel()
    plan = load_json(base.PRETRAINING / "trials.json")
    jobs = {job["id"]: job for job in plan["jobs"]}
    states = load_json(base.PRETRAINING / "trials.state.json")["jobs"]
    stages, weights = {}, {}
    for cell, (method, seed, step) in CELLS.items():
        arm, parents = locked["arms"][cell], locked["lineage"][cell]
        require(len(parents) == 2 and parents[-1] == arm["parent"], f"Wrong lineage for {cell}.")
        chain = []
        for target, node in zip((900, 1800, step), [*parents, arm], strict=True):
            run = stage_id(method, seed, target)
            require(node["run"] == run and node.get("step", target) == target, f"Unexpected {cell} lineage stage.")
            for field in ("checkpoint", "manifest", "panel_input", "scores"):
                base.verified_file(node[field])
            stage = audit_stage(base.PRETRAINING, plan, panel, jobs[run], states[run], stages)
            receipt = stage.receipt()
            require((receipt["seed"], receipt["step"]) == (seed, target)
                    and stage.checkpoint == (base.PRETRAINING / node["checkpoint"]["file"]).resolve()
                    and (stage.checkpoint_sha, stage.encoder_sha, stage.score_sha) == (
                        node["checkpoint"]["sha256"], node["encoder_sha256"], node["scores"]["sha256"]),
                    f"Native evidence differs for {run}.")
            stages[run] = stage
            chain.append({**receipt, "checkpoint": node["checkpoint"]["file"]})
        base.verified_file(arm["independent_audit"])
        weights[cell] = {**chain[-1], "parent": chain[-2], "lineage": chain[:-1]}
    for seed in (0, 1):
        for step in (900, 1800, 2700):
            baseline, a, b = (stages[stage_id(method, seed, step)] for method in ("B0", "A", "B"))
            for left, right in ((baseline, a), (baseline, b), (a, b)):
                paired_difference(left, right)
    print(json.dumps(weights), flush=True)


def validation_inputs(base, locked, weights, retained):
    import numpy as np
    from validation_probe import label_rows, published_validation, split_for, split_rows

    panel = load_panel()
    require(len(panel["datasets"]) == 10 and panel["exploration_seeds"] == base.SEEDS, "Panel scope changed.")
    paths = list(base.feature_entries(locked))
    require(len(paths) == 120, "Expected 60 feature matrices and 60 metadata sidecars.")
    if retained:
        pins = load_json(base.OUTPUT / "pin-lock.json")
        require(pins.keys() == {str(path.relative_to(base.OUTPUT)) for path, _ in paths}, "The private pin coverage differs.")
        for path, _ in paths:
            base.verify_pin(path, pins)
    fast = {cell: base.units(load_json(base.verified_file(locked["arms"][cell]["scores"]))["results"]) for cell in CELLS}
    features, splits, labels, byte_count = {}, {}, {}, 0
    standards = published_validation(panel)
    for name, spec in panel["datasets"].items():
        frame, rows = label_rows(name, spec)
        splitter = split_for(spec, panel)
        for cell in CELLS:
            feature = locked["arms"][cell]["features"][name]
            local = base.OUTPUT / "inputs" / cell / f"{name}.npy" if retained else None
            path = base.verified_file(feature, local)
            metadata = load_json(base.verified_file(feature["metadata"], local.with_suffix(".json") if retained else None))
            track = metadata["identity"]
            require(all(track[field] == weights[cell][field] for field in ("checkpoint_sha256", "encoder_sha256", "step"))
                    and track["dataset"] == name and track["data_sha256"] == spec["data_sha256"]
                    and (track["embedding_width"], track["precision"]) == (WIDTH, "float32")
                    and metadata["feature_sha256"] == feature["sha256"], f"Feature provenance differs for {cell}/{name}.")
            matrix = np.load(path, mmap_mode="r", allow_pickle=False)
            require(matrix.shape == (rows, WIDTH) and matrix.dtype == np.float32 and feature["rows"] == rows,
                    f"Feature shape or dtype differs for {cell}/{name}.")
            features[cell, name] = matrix
            byte_count += path.stat().st_size
        for target in spec["targets"]:
            for seed in base.SEEDS:
                key = name, target, seed
                split = split_rows(frame, splitter, target, seed, spec.get("variant_delta", False))
                reference = standards.loc[key]
                for cell, cellscores in fast.items():
                    row = cellscores[key]
                    require(row["phase"] == "exploration" and row["cut"] == "validation" and row["task"] == spec["task"]
                            and row["data_sha256"] == spec["data_sha256"] and row["split_sha256"] == split[-1]
                            and row["checkpoint_sha256"] == weights[cell]["checkpoint_sha256"]
                            and row["feature_sha256"] == locked["arms"][cell]["features"][name]["sha256"]
                            and row["panel_sha256"] == PANEL_SHA256
                            and row["probe_source_sha256"] == locked["source_sha256"]["evaluation/validation_probe.py"]
                            and (row["n_train"], row["n_validation"]) == (len(split[2]), len(split[3]))
                            and abs(row["reference_validation_mean"] - float(reference["average"])) <= 1e-12
                            and abs(row["reference_validation_std"] - float(reference["scale"])) <= 1e-12
                            and row["reference_validation_models"] == int(reference["count"]),
                            f"Validation split or reference differs for {cell}/{key}.")
                labels[key] = np.stack(split[2]).shape[1] if spec["task"] == "multilabel" else int(spec["task"] == "classification")
                splits[key] = split
    require(len(splits) == 144 and len(features) == 60 and byte_count == locked["feature_matrix_bytes"]
            and sum(labels.values()) == 156 and sum(count == 0 for count in labels.values()) == 12,
            "The audited matrices or validation coverage differs.")
    return fast, features, splits, labels


def prior_rows(base, locked, weights, fast, labels, environment):
    reuse = locked["reuse"]
    old_completion_path = base.verified_file(reuse["completion"])
    old_completion = load_json(old_completion_path)
    old_lock = load_json(base.verified_file(reuse["input_lock"]))
    old_audit = load_json(base.verified_file(reuse["audit"]))
    old_evidence = load_json(base.verified_file(reuse["evidence"]))
    prior_dir = old_completion_path.parent
    old_hashes = old_completion["result_sha256"]
    require(old_completion["complete"] and len(old_hashes) == 404 and old_audit["status"] == "verified"
            and old_audit["files_sha256"][reuse["completion"]["file"]] == reuse["completion"]["sha256"]
            and old_hashes["input-lock.json"] == reuse["input_lock"]["sha256"]
            and old_lock["sensitivity_source_sha256"] == PRIOR_WRAPPER_SHA256
            and old_lock["environment"] == environment and old_lock["split_seeds"] == base.SEEDS
            and old_lock["panel_sha256"] == PANEL_SHA256 and old_lock["cut"] == "validation",
            "The prior diagnostic evidence or CV environment differs.")
    for name, digest in old_hashes.items():
        base.verified_file({"sha256": digest}, prior_dir / name)

    legacy_reuse = old_lock["prior_b_s0_reuse"]
    legacy_path = base.verified_file(legacy_reuse["validation"])
    legacy_lock = load_json(base.verified_file(legacy_reuse["input_lock"]))
    legacy = base.units(load_json(legacy_path)["results"])
    legacy_completion = load_json(base.verified_file(legacy_reuse["completion"]))
    base.verified_file(legacy_reuse["audit"])
    matching = tuple(field for field in base.COMMON_FIELDS if field not in ("feature_sha256", "checkpoint_sha256"))
    original_fast, original_fitted = {}, {}
    for cell, entry in reuse["validation"].items():
        path = base.verified_file(entry)
        direct = load_json(path)
        old_weight = old_lock["weights"][cell]
        native = weights[cell] if cell in REUSED else weights[cell]["parent"]
        require(old_hashes[path.name] == old_audit["arm_receipts_sha256"][cell]["cv_score"] == entry["sha256"]
                and direct["identity"] == old_weight
                and all(old_weight[field] == native[field] for field in (
                    "checkpoint_sha256", "encoder_sha256", "score_sha256", "step", "seed", "job")),
                f"Prior validation or native checkpoint differs for {cell}.")
        fast_entry = old_evidence["arms"][cell]["scores"]
        require(fast_entry["sha256"] == native["score_sha256"], f"Prior raw score digest differs for {cell}.")
        rows = base.units(load_json(base.verified_file(fast_entry))["results"])
        fitted = base.units(direct["results"])
        require(rows.keys() == fitted.keys() == fast[cell].keys(), f"Prior validation unit keys differ for {cell}.")
        if cell in REUSED:
            require(rows == fast[cell], f"The B0 fast records differ for {cell}.")
        for key, row in rows.items():
            require(all(row[field] == fast[cell][key][field] for field in matching), f"Prior split differs for {cell}/{key}.")
            record = fitted[key]
            if row["task"] == "regression":
                require(record == row, f"Prior RidgeCV evidence differs for {cell}/{key}.")
            else:
                dataset, target, seed = key
                origin = "B" if cell == "B-s0" else cell
                context = legacy_lock if cell == "B-s0" else old_lock
                progress = f"progress/{origin}/{dataset}/{target}--{seed}.json"
                directory, hashes = (legacy_path.parent, legacy_completion["result_sha256"]) if cell == "B-s0" else (prior_dir, old_hashes)
                progress_path = base.verified_file({"sha256": hashes[progress]}, directory / progress)
                require(load_json(progress_path) == record, f"Prior fit progress differs for {cell}/{key}.")
                base.verify_fit(record, base.fit_identity(row, origin, old_weight, context), labels[key])
        if cell == "B-s0":
            require(fitted == legacy, "B at 1800 steps, seed 0 no longer matches the original 144 CV rows.")
        original_fast[cell], original_fitted[cell] = rows, fitted

    baseline = {cell: original_fitted[cell] for cell in REUSED}
    earlier_fast = {f"B1800-s{seed}": original_fast[f"B-s{seed}"] for seed in (0, 1)}
    earlier_fitted = {f"B1800-s{seed}": original_fitted[f"B-s{seed}"] for seed in (0, 1)}
    return baseline, earlier_fast, earlier_fitted


def evidence(base, locked, retained=False):
    weights = json.loads(subprocess.check_output(
        [str(base.TRAIN_PYTHON), "-B", str(SOURCE), "--native-audit"], text=True, timeout=300,
    ))
    environment = base.cv_environment()
    fast, features, splits, labels = validation_inputs(base, locked, weights, retained)
    baseline, earlier_fast, earlier_fitted = prior_rows(base, locked, weights, fast, labels, environment)
    identity = {"analysis": "post_hoc_fixed_2700_validation_probe_sensitivity", "cut": "validation",
                "protocol_sha256": PROTOCOL_SHA256, "evidence_manifest_sha256": EVIDENCE_SHA256,
                "panel_sha256": PANEL_SHA256, "sensitivity_source_sha256": sha(SOURCE),
                "scientific_source_sha256": locked["source_sha256"]["evaluation/probe_sensitivity.py"],
                "fast_probe_sha256": locked["source_sha256"]["evaluation/validation_probe.py"],
                "official_probe_sha256": locked["source_sha256"]["evaluation/official_test.py"],
                "reused_driver_sha256": PRIOR_WRAPPER_SHA256, "environment": environment,
                "sklearn": environment["scikit-learn"], "worker_count": base.WORKERS,
                "worker_environment": base.ENVIRONMENT, "split_seeds": base.SEEDS, "weights": weights,
                "checked_feature_matrices": 60, "checked_validation_units_per_cell": 144, "prior_reuse": locked["reuse"]}
    if retained:
        identity["private_feature_pin_sha256"] = sha(base.OUTPUT / "pin-lock.json")
    return identity, fast, features, splits, labels, baseline, earlier_fast, earlier_fitted


def fit_all(base, probe, inputs):
    identity, fast, features, splits, labels, baseline, _, _ = inputs
    fitted = base.fit_new_cells(probe, identity, fast, features, splits, labels, baseline[REUSED[0]])
    fitted[REUSED[1]] = baseline[REUSED[1]]
    return fitted


def contrast_rows(arms, fast, fitted, metrics):
    def results(left, right):
        values = {}

        def append(scope, metric, unit, field, key=None):
            measures = (arms[cell][probe][field] for probe in ("fast", "five_fold") for cell in (left, right))
            values[scope, metric, unit] = tuple(v if key is None else v[key] for v in measures)

        append("overall", "validation_z", "all", "validation_z")
        group_fields = {"exploration_split": "validation_z_by_seed", "source": "validation_z_by_source",
                        "dataset": "validation_z_by_dataset"}
        for scope, field in group_fields.items():
            for key in arms[left]["fast"][field]:
                append(scope, "validation_z", key, field, key)
        require(fast[left].keys() == fast[right].keys() == fitted[left].keys() == fitted[right].keys(),
                f"Validation units differ for {left}/{right}.")
        datasets = {row["dataset"]: row["task"] for row in fast[left].values()}
        for name, task in datasets.items():
            append("dataset", metrics[task], name, "raw_metric_by_dataset", name)
        for key, row in fast[left].items():
            values["target_exploration_split", metrics[row["task"]], "/".join(map(str, key))] = tuple(
                records[cell][key]["score"] for records in (fast, fitted) for cell in (left, right)
            )
        return values

    def record(contrast, seed, key, values, deltas=None):
        scope, metric, unit = key
        left_fast, right_fast, left_cv, right_cv = values
        fixed, cv = (left_fast - right_fast, left_cv - right_cv) if deltas is None else deltas
        return {"contrast": contrast, "training_seed": seed, "scope": scope, "metric": metric, "unit": unit,
                "left_fast": left_fast, "right_fast": right_fast, "left_five_fold": left_cv, "right_five_fold": right_cv,
                "fast_delta": fixed, "five_fold_delta": cv, "delta_shift": cv - fixed, "direction_reversed": fixed * cv < 0}

    output = []
    for contrast, left, right, right_step in CONTRASTS:
        right_key = right if right_step == 2700 else f"{right}{right_step}"
        seed0, seed1 = (results(f"{left}-s{seed}", f"{right_key}-s{seed}") for seed in (0, 1))
        require(seed0.keys() == seed1.keys() and len(seed0) == 177, f"Contrast coverage differs for {contrast}.")
        for key in seed0:
            s0, s1 = record(contrast, 0, key, seed0[key]), record(contrast, 1, key, seed1[key])
            mean = tuple(fmean(pair) for pair in zip(seed0[key], seed1[key], strict=True))
            delta = tuple(fmean((s0[field], s1[field])) for field in ("fast_delta", "five_fold_delta"))
            output.extend((s0, s1, record(contrast, "paired_mean", key, mean, delta)))
    return output


def export_results(base, probe, inputs, fitted, elapsed):
    from validation_probe import aggregate

    identity, fast, _, _, labels, baseline, earlier_fast, earlier_fitted = inputs
    arms = {}
    files = ["input-lock.json", "pin-lock.json", "summary.json", "comparisons.csv"]
    for cell in CELLS:
        rows = fitted[cell]
        require(rows.keys() == fast[cell].keys() and len(rows) == 144, f"Incomplete validation for {cell}.")
        counts = Counter()
        if cell in REUSED:
            require(rows == baseline[cell], f"Previously fitted B0 rows changed for {cell}.")
            counts["previous_cv_rows"] = 144
        for key, row in rows.items():
            original = fast[cell][key]
            if original["task"] == "regression":
                require(row == original, f"A RidgeCV row changed for {cell}/{key}.")
                counts["ridgecv_rows"] += 1
                continue
            if cell in NEW_CELLS:
                base.verify_fit(row, base.fit_identity(original, cell, identity["weights"][cell], identity), labels[key])
                path = base.progress_path(cell, key)
                require(load_json(path) == row, f"Saved progress differs for {cell}/{key}.")
                files.append(str(path.relative_to(base.OUTPUT)))
                counts["new_classification_refits"] += 1
            counts["label_level_cv_records"] += len(row["labels"])
            counts["iteration_limit_count"] += row["iteration_limit_count"]
        expected_fits = 132 if cell in NEW_CELLS else 0
        require(counts["ridgecv_rows"] == 12 and counts["label_level_cv_records"] == 156
                and counts["new_classification_refits"] == expected_fits
                and sum(1 for _ in (base.OUTPUT / "progress" / cell).glob("*/*.json")) == expected_fits,
                f"Fit counts differ for {cell}.")
        method, seed, step = CELLS[cell]
        arms[cell] = {"method": method, "training_seed": seed, "checkpoint_step": step,
                      "fast": aggregate(fast[cell].values()), "five_fold": aggregate(rows.values()),
                      **{name: counts[name] for name in ("previous_cv_rows", "new_classification_refits", "ridgecv_rows",
                                                       "label_level_cv_records", "iteration_limit_count")}}
        name = f"{cell}-validation-144.json"
        atomic_json(base.OUTPUT / name, {"identity": identity["weights"][cell], "results": list(rows.values()), **arms[cell]})
        files.append(name)

    secondary = {}
    for seed in (0, 1):
        cell = f"B1800-s{seed}"
        secondary[cell] = {"method": "B", "training_seed": seed, "checkpoint_step": 1800,
                           "fast": aggregate(earlier_fast[cell].values()), "five_fold": aggregate(earlier_fitted[cell].values()),
                           "previous_cv_rows": 144,
                           "source_receipt": identity["prior_reuse"]["validation"][f"B-s{seed}"]}
    comparisons = contrast_rows({**arms, **secondary}, {**fast, **earlier_fast}, {**fitted, **earlier_fitted}, base.METRICS)
    require(len(comparisons) == 2124, "The diagnostic requires 2124 fixed contrast rows.")

    def export(handle):
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    probe.write_temporary(base.OUTPUT / "comparisons.csv", export)
    atomic_json(base.OUTPUT / "summary.json", {**identity, "complete": True, "arms": arms, "earlier_B_1800": secondary,
                "comparisons": [row for row in comparisons if row["scope"] != "target_exploration_split"],
                "fitting_wall_seconds_this_attempt": elapsed, "completed_at_utc": probe.utc()})
    return {"complete": True, "new_classification_refits": 528, "new_label_level_cv_records": 624,
            "reused_ridgecv_rows_in_refit_cells": 48, "reused_full_b0_2700_rows": 288,
            "total_2700_rows_per_probe": 864, "separate_reused_b_1800_rows_per_probe": 288,
            "comparison_rows": len(comparisons), "result_sha256": {name: sha(base.OUTPUT / name) for name in files}}


def prepare(base, probe, locked):
    require(not (base.OUTPUT / "completion.json").is_file(), "The diagnostic already completed.")
    base.pin_features(locked)
    identity = evidence(base, locked, retained=True)[0]
    path = base.OUTPUT / "input-lock.json"
    if path.is_file():
        require(load_json(path) == identity, "The prior prepared input identity changed.")
    else:
        atomic_json(path, identity)
    base.status(probe, "prepared", retained_feature_matrices=60, input_lock_sha256=sha(path))
    print(json.dumps({"input_lock": str(path), "sha256": sha(path), "new_fits_started": 0}), flush=True)


def run(base, probe, locked, reviewed):
    path = base.OUTPUT / "input-lock.json"
    require(path.is_file() and sha(path) == reviewed, "The independently reviewed input-lock SHA-256 is required.")
    expected = load_json(path)
    require(expected["sensitivity_source_sha256"] == sha(SOURCE), "The reviewed wrapper changed.")
    completion = base.OUTPUT / "completion.json"
    if completion.is_file():
        base.verified_completion(completion)
    else:
        inputs = evidence(base, locked, retained=True)
        require(inputs[0] == expected, "The prepared input identity has changed.")
        base.status(probe, "fitting", reviewed_input_lock_sha256=reviewed)
        started = monotonic()
        fitted = fit_all(base, probe, inputs)
        base.status(probe, "verifying")
        atomic_json(completion, export_results(base, probe, inputs, fitted, monotonic() - started))
    base.status(probe, "complete", completion_sha256=sha(completion), input_links_released=not (base.OUTPUT / "inputs").exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--preflight", action="store_true")
    modes.add_argument("--prepare", action="store_true")
    modes.add_argument("--run", action="store_true")
    modes.add_argument("--release-inputs", action="store_true")
    modes.add_argument("--native-audit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--reviewed-sha256")
    args = parser.parse_args()
    base = runtime()
    os.environ.update(base.ENVIRONMENT)
    priority = os.nice(0)
    if priority < 10:
        os.nice(10 - priority)
    locked = locked_inputs(base)
    if args.native_audit:
        native_audit(base, locked)
        return
    require(Path(os.path.abspath(sys.executable)) == base.CV_PYTHON, "Use the locked CV environment.")
    if args.preflight:
        print(json.dumps(evidence(base, locked)[0], indent=2), flush=True)
        return
    require(not (args.run or args.release_inputs) or args.reviewed_sha256, "The reviewed SHA-256 is required.")

    import probe_sensitivity as probe

    require(not base.OUTPUT.is_symlink(), "Unexpected output directory symlink.")
    base.OUTPUT.mkdir(exist_ok=True)
    with (base.OUTPUT / "diagnostic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.prepare:
                prepare(base, probe, locked)
            elif args.run:
                run(base, probe, locked, args.reviewed_sha256)
            else:
                base.release_inputs(locked, probe, args.reviewed_sha256)
        except Exception as error:
            base.status(probe, "failed", error=str(error))
            raise


if __name__ == "__main__":
    main()
