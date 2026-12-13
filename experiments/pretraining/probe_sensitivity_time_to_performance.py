"""Audit and run the CPU-only probe contrast at the four locked checkpoints."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import fcntl
from importlib.metadata import version
import json
from math import atanh, isclose, isfinite
import os
from pathlib import Path
from statistics import fmean
import subprocess
import sys
from time import monotonic

from panel_common import HERE, PANEL_SHA256, WIDTH, WORK, atomic_json, load_json, load_panel, sha


PRETRAINING = HERE.parent
SOURCE = Path(__file__).resolve()
OUTPUT = HERE / "probe-sensitivity-time-to-performance"
PROTOCOL = HERE / "probe-sensitivity-time-to-performance.md"
PROTOCOL_SHA256 = "d23121dea8075c313c38b99c25009920f775a358b10361901685eba2fccfe9a4"
EVIDENCE = HERE / "probe-sensitivity-time-to-performance-evidence.json"
EVIDENCE_SHA256 = "fcb6f4ccef413a5b45e30c4dc9b99d93973c00a4b2ba41a2b1438674d80abe84"
SUPPORT_PINS = {
    "adaptive_evidence.py": "ca532fcb821fd7a4d3b1d3b532457d1ab95e521d83f6885fa84ef2c439c6d5db",
    "evaluation/report.py": "480ae16543075558f8af89925451c5123444a9d9ae8694385a7e5f8adcb2ae0f",
}
TRAIN_PYTHON = WORK / "venv/bin/python"
CV_PYTHON = WORK / "mrnabench-eval/cv-env/bin/python"
CELLS = {"B-s0": ("B", 0, 1800), "B-s1": ("B", 1, 1800),
         "B0-s0": ("B0", 0, 2700), "B0-s1": ("B0", 1, 2700)}
REUSE_CELL = "B-s0"
NEW_CELLS = tuple(cell for cell in CELLS if cell != REUSE_CELL)
SEEDS = [2541, 2547, 413]
WORKERS = 16
ENVIRONMENT = {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
COMMON_FIELDS = ("dataset", "target", "seed", "task", "group", "split", "feature_sha256", "data_sha256",
                 "split_sha256", "checkpoint_sha256", "reference_validation_mean", "reference_validation_std",
                 "reference_validation_models", "n_train", "n_validation")
FIT_FIELDS = ("protocol_sha256", "panel_sha256", "sensitivity_source_sha256", "sklearn")
METRICS = {"classification": "auprc", "multilabel": "micro_auprc", "regression": "pearson_r"}
C_GRID = (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_file(entry, path=None):
    path = path if path is not None else PRETRAINING / entry["file"]
    require(sha(path) == entry["sha256"], f"Locked file changed: {path}.")
    return path


def locked_inputs():
    require(sha(PROTOCOL) == PROTOCOL_SHA256 and sha(EVIDENCE) == EVIDENCE_SHA256,
            "The registered protocol or evidence changed.")
    locked = load_json(EVIDENCE)
    require(locked["training_seeds"] == [0, 1] and locked["checkpoint_steps"] == {"B": 1800, "B0": 2700}
            and locked["split_seeds"] == SEEDS and locked["cut"] == "validation"
            and set(locked["arms"]) == set(locked["lineage"]) == set(CELLS)
            and locked["new_refit_arms"] == list(NEW_CELLS), "The locked cells or split design differ.")
    for name, digest in {**locked["source_sha256"], **SUPPORT_PINS}.items():
        verified_file({"file": name, "sha256": digest})
    verified_file(locked["fast_time_audit"])
    return locked


def native_audit(locked):
    sys.path.insert(0, str(PRETRAINING))
    from adaptive_evidence import audit_stage, paired_difference, stage_id

    panel = load_panel()
    plan = load_json(PRETRAINING / "trials.json")
    jobs = {job["id"]: job for job in plan["jobs"]}
    states = load_json(PRETRAINING / "trials.state.json")["jobs"]
    previous = {}
    result = {}
    for cell, (method, seed, step) in CELLS.items():
        arm = locked["arms"][cell]
        parents = locked["lineage"][cell]
        require(len(parents) == step // 900 - 1 and arm["parent"] == parents[-1],
                f"Wrong immediate parent or full lineage for {cell}.")
        chain_receipts = []
        for index, node in enumerate([*parents, arm], 1):
            target = index * 900
            run = node["run"]
            require(run == stage_id(method, seed, target) and node.get("step", target) == target,
                    f"Unexpected run or step in {cell} lineage.")
            for field in ("checkpoint", "manifest", "panel_input", "scores"):
                verified_file(node[field])
            stage = audit_stage(PRETRAINING, plan, panel, jobs[run], states[run], previous)
            receipt = stage.receipt()
            require(receipt["seed"] == seed and receipt["step"] == target
                    and stage.checkpoint == (PRETRAINING / node["checkpoint"]["file"]).resolve()
                    and stage.checkpoint_sha == node["checkpoint"]["sha256"]
                    and stage.encoder_sha == node["encoder_sha256"]
                    and stage.score_sha == node["scores"]["sha256"], f"Native evidence differs for {run}.")
            previous[run] = stage
            chain_receipts.append({**receipt, "checkpoint": node["checkpoint"]["file"]})
        verified_file(arm["independent_audit"])
        result[cell] = {**chain_receipts[-1], "parent": chain_receipts[-2], "lineage": chain_receipts[:-1]}
    for seed in (0, 1):
        for step in (900, 1800):
            paired_difference(previous[stage_id("B0", seed, step)], previous[stage_id("B", seed, step)])
    print(json.dumps(result), flush=True)


def units(rows):
    result = {(row["dataset"], row["target"], row["seed"]): row for row in rows}
    require(len(rows) == len(result) == 144, "Expected exactly 144 distinct validation units.")
    return result


def cv_environment():
    return {"python": sys.version, **{name: version(name) for name in (
        "numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "threadpoolctl",
    )}}


def fit_identity(row, arm, weight, context):
    return {**{key: row[key] for key in COMMON_FIELDS}, "arm": arm, "cut": "validation",
            "source_fast_score_sha256": weight["score_sha256"], **{key: context[key] for key in FIT_FIELDS}}


def verify_fit(row, expected, label_count):
    require(all(row.get(key) == value for key, value in expected.items()), "The five-fold row provenance differs.")
    score, z, scale = row["score"], row["z"], row["reference_validation_std"]
    require(isfinite(score) and 0 <= score <= 1 and isfinite(z)
            and isclose(z, (score - row["reference_validation_mean"]) / scale, rel_tol=0, abs_tol=1e-12)
            and isfinite(row["training_centered_rms"]) and row["training_centered_rms"] >= 0
            and isfinite(row["seconds"]) and row["seconds"] > 0
            and len(row["labels"]) == label_count, "Invalid five-fold score or label coverage.")
    for index, label in enumerate(row["labels"]):
        require(label["label_index"] == index
                and any(isclose(label["selected_c"], value, rel_tol=1e-12, abs_tol=0) for value in C_GRID)
                and type(label["iter_limit_reached"]) is bool
                and isfinite(label["fit_seconds"]) and label["fit_seconds"] > 0, "Invalid C selection receipt.")
    require(row["iteration_limit_count"] == sum(label["iter_limit_reached"] for label in row["labels"]),
            "The iteration-limit counters do not agree.")


def reused_rows(locked, weight, fast, label_counts, environment):
    spec = locked["reuse"]
    require((spec["arm"], spec["original_arm"], spec["classification_units"], spec["regression_units"],
             spec["label_level_cv_fits"]) == (REUSE_CELL, "B", 132, 12, 156), "Unexpected prior arm to reuse.")
    row_path = verified_file(spec["validation"])
    completion = load_json(verified_file(spec["completion"]))
    old_lock = load_json(verified_file(spec["input_lock"]))
    audit = load_json(verified_file(spec["audit"]))
    old_score = load_json(row_path)
    old_weight = old_lock["weights"]["B"]
    require(completion["complete"] is True and completion["result_sha256"][row_path.name] == spec["validation"]["sha256"]
            and completion["result_sha256"]["input-lock.json"] == spec["input_lock"]["sha256"]
            and audit["status"] == "verified" and audit["arm_receipts_sha256"]["B"]["cv_score"] == spec["validation"]["sha256"]
            and audit["files_sha256"][spec["completion"]["file"]] == spec["completion"]["sha256"]
            and old_score["identity"] == old_weight and old_lock["environment"] == environment
            and old_lock["cut"] == "validation" and old_lock["split_seeds"] == SEEDS
            and old_lock["sensitivity_source_sha256"] == locked["source_sha256"]["evaluation/probe_sensitivity_1800.py"]
            and old_lock["protocol_sha256"] == locked["source_sha256"]["evaluation/probe-sensitivity-1800.md"],
            "The prior five-fold provenance or CV environment differs.")
    for field in ("checkpoint_sha256", "encoder_sha256", "score_sha256", "seed", "step"):
        require(old_weight[field] == weight[field] and old_weight["parent"][field] == weight["parent"][field],
                f"The reused B checkpoint or parent differs in {field}.")
    old_rows = units(old_score["results"])
    require(old_rows.keys() == fast.keys(), "Prior B arm has different validation units.")
    counts = Counter()
    for key, row in old_rows.items():
        if fast[key]["task"] == "regression":
            require(row == fast[key], "A reused B regression row differs from the original RidgeCV row.")
            counts["regression"] += 1
        else:
            relative_progress = f"progress/B/{key[0]}/{key[1]}--{key[2]}.json"
            progress = row_path.parent / relative_progress
            require(sha(progress) == completion["result_sha256"][relative_progress] and load_json(progress) == row,
                    f"A prior B fit receipt differs: {relative_progress}.")
            verify_fit(row, fit_identity(fast[key], "B", old_weight, old_lock), label_counts[key])
            counts.update(classification=1, labels=len(row["labels"]))
    require(counts == {"classification": 132, "regression": 12, "labels": 156}, "Prior B fit counts differ.")
    return old_rows


def feature_entries(locked):
    expected_names = set(load_panel()["datasets"])
    for cell, arm in locked["arms"].items():
        require(arm["features"].keys() == expected_names, f"Feature dataset coverage differs for {cell}.")
        for name, feature in arm["features"].items():
            for suffix, entry in ((".npy", feature), (".json", feature["metadata"])):
                actual = PRETRAINING / entry["file"]
                expected = PRETRAINING / "runs" / arm["run"] / "panel/features" / (name + suffix)
                require(actual == expected, f"Unexpected feature path for {cell}/{name}.")
                yield OUTPUT / "inputs" / cell / actual.name, actual


def inode(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def verify_pin(path, pins):
    require(not any(item.is_symlink() for item in (path, path.parent, path.parent.parent))
            and path.is_file() and inode(path) == pins[str(path.relative_to(OUTPUT))],
            f"Unexpected retained feature path: {path}.")


def pin_features(locked):
    entries = list(feature_entries(locked))
    manifest = OUTPUT / "pin-lock.json"
    if not manifest.is_file():
        require(not os.path.lexists(OUTPUT / "inputs"), "The private input directory already exists.")
        atomic_json(manifest, {str(path.relative_to(OUTPUT)): inode(source) for path, source in entries})
    pins = load_json(manifest)
    require(pins.keys() == {str(path.relative_to(OUTPUT)) for path, _ in entries}, "Unexpected feature pin coverage.")
    for path, source in entries:
        require(not any(item.is_symlink() for item in (path.parent, path.parent.parent)),
                f"Unexpected input directory symlink: {path.parent}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(path):
            require(inode(source) == pins[str(path.relative_to(OUTPUT))], f"Source inode changed: {source}.")
            os.link(source, path)
        verify_pin(path, pins)


def evidence(locked, retained=False):
    import numpy as np
    from validation_probe import label_rows, published_validation, split_for, split_rows

    panel = load_panel()
    require(panel["exploration_seeds"] == SEEDS and len(panel["datasets"]) == 10,
            "The frozen exploration panel differs.")
    entries = list(feature_entries(locked))
    require(len(entries) == 80, "Expected 40 feature matrices and 40 sidecars.")
    pins = None
    if retained:
        pins = load_json(OUTPUT / "pin-lock.json")
        require(pins.keys() == {str(path.relative_to(OUTPUT)) for path, _ in entries}, "Wrong retained feature coverage.")
        for path, _ in entries:
            verify_pin(path, pins)

    raw = subprocess.check_output([str(TRAIN_PYTHON), "-B", str(SOURCE), "--native-audit"], text=True, timeout=180)
    weights = json.loads(raw)
    environment = cv_environment()
    identity = {
        "analysis": "post_hoc_fixed_checkpoint_validation_probe_sensitivity",
        "protocol_sha256": PROTOCOL_SHA256, "evidence_manifest_sha256": EVIDENCE_SHA256,
        "panel_sha256": PANEL_SHA256, "sensitivity_source_sha256": sha(SOURCE),
        "scientific_source_sha256": locked["source_sha256"]["evaluation/probe_sensitivity.py"],
        "fast_probe_sha256": locked["source_sha256"]["evaluation/validation_probe.py"],
        "official_probe_sha256": locked["source_sha256"]["evaluation/official_test.py"],
        "environment": environment, "sklearn": environment["scikit-learn"], "worker_count": WORKERS,
        "worker_environment": ENVIRONMENT, "split_seeds": SEEDS, "cut": "validation", "weights": weights,
        "checked_feature_matrices": 40, "checked_validation_units_per_cell": 144,
        "prior_b_s0_reuse": locked["reuse"], "original_fast_time_evidence": locked["fast_time_audit"],
    }
    if retained:
        identity["private_feature_pin_sha256"] = sha(OUTPUT / "pin-lock.json")
    fast = {cell: units(load_json(verified_file(arm["scores"]))["results"]) for cell, arm in locked["arms"].items()}
    standards = published_validation(panel)
    features, splits, labels = {}, {}, {}
    matrix_bytes = 0
    for name, spec in panel["datasets"].items():
        frame, row_count = label_rows(name, spec)
        splitter = split_for(spec, panel)
        for cell, arm in locked["arms"].items():
            feature = arm["features"][name]
            staged = OUTPUT / "inputs" / cell / f"{name}.npy" if retained else None
            path = verified_file(feature, staged)
            metadata_path = verified_file(feature["metadata"], staged.with_suffix(".json") if retained else None)
            metadata = load_json(metadata_path)
            track = metadata["identity"]
            require(track["checkpoint_sha256"] == weights[cell]["checkpoint_sha256"]
                    and track["encoder_sha256"] == weights[cell]["encoder_sha256"] and track["step"] == CELLS[cell][2]
                    and track["dataset"] == name and track["data_sha256"] == spec["data_sha256"]
                    and track["embedding_width"] == WIDTH and track["precision"] == "float32"
                    and metadata["feature_sha256"] == feature["sha256"], f"Feature provenance differs for {cell}/{name}.")
            matrix = np.load(path, mmap_mode="r", allow_pickle=False)
            require(matrix.shape == (row_count, WIDTH) and feature["rows"] == row_count and matrix.dtype == np.float32,
                    f"Feature shape or dtype differs for {cell}/{name}.")
            features[cell, name] = matrix
            matrix_bytes += path.stat().st_size
        for target in spec["targets"]:
            for seed in SEEDS:
                key = name, target, seed
                split = split_rows(frame, splitter, target, seed, spec.get("variant_delta", False))
                reference = standards.loc[key]
                require(float(reference["scale"]) > 0, f"Invalid reference normalization for {key}.")
                for cell, scores in fast.items():
                    row = scores[key]
                    require(row["phase"] == "exploration" and row["cut"] == "validation"
                            and row["task"] == spec["task"] and row["data_sha256"] == spec["data_sha256"]
                            and row["split_sha256"] == split[-1]
                            and row["feature_sha256"] == locked["arms"][cell]["features"][name]["sha256"]
                            and row["checkpoint_sha256"] == weights[cell]["checkpoint_sha256"]
                            and row["panel_sha256"] == PANEL_SHA256
                            and row["probe_source_sha256"] == identity["fast_probe_sha256"]
                            and row["n_train"] == len(split[2]) and row["n_validation"] == len(split[3])
                            and abs(row["reference_validation_mean"] - float(reference["average"])) <= 1e-12
                            and abs(row["reference_validation_std"] - float(reference["scale"])) <= 1e-12
                            and row["reference_validation_models"] == int(reference["count"]),
                            f"Validation split, row mask or reference differs for {cell}/{key}.")
                    raw_score = atanh(row["score"]) if spec["task"] == "regression" else row["score"]
                    require(abs((raw_score - float(reference["average"])) / float(reference["scale"]) - row["z"]) <= 1e-10,
                            f"The frozen score normalization differs for {cell}/{key}.")
                labels[key] = np.stack(split[2]).shape[1] if spec["task"] == "multilabel" else int(spec["task"] == "classification")
                splits[key] = split
    require(len(splits) == 144 and len(features) == 40 and matrix_bytes == locked["feature_matrix_bytes"]
            and sum(labels.values()) == 156 and sum(count == 0 for count in labels.values()) == 12,
            "The preflight feature bytes or validation coverage differ.")
    prior = reused_rows(locked, weights[REUSE_CELL], fast[REUSE_CELL], labels, environment)
    return identity, fast, features, splits, labels, prior


def fit_new_cells(probe, identity, fast, features, splits, labels, prior):
    from threadpoolctl import threadpool_limits

    fitted = {REUSE_CELL: prior}
    with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for cell in NEW_CELLS:
            fitted[cell] = {}
            for name in load_panel()["datasets"]:
                pending = {}
                for key, row in fast[cell].items():
                    if key[0] != name:
                        continue
                    if row["task"] == "regression":
                        fitted[cell][key] = row
                        continue
                    path = progress_path(cell, key)
                    expected = fit_identity(row, cell, identity["weights"][cell], identity)
                    if path.is_file():
                        record = load_json(path)
                        verify_fit(record, expected, labels[key])
                        fitted[cell][key] = record
                    else:
                        task = pool.submit(probe.fit_validation, features[cell, name], row["task"], splits[key])
                        pending[task] = key, path, expected
                for task in as_completed(pending):
                    key, path, expected = pending[task]
                    result = task.result()
                    z = (result["score"] - expected["reference_validation_mean"]) / expected["reference_validation_std"]
                    record = {**expected, **result, "z": z}
                    verify_fit(record, expected, labels[key])
                    path.parent.mkdir(parents=True, exist_ok=True)
                    atomic_json(path, record)
                    fitted[cell][key] = record
                status(probe, "fitting", current_cell=cell, current_dataset=name)
                print(f"{cell} {name}: {len(pending)} new fits", flush=True)
    return fitted


def progress_path(cell, key):
    dataset, target, seed = key
    return OUTPUT / "progress" / cell / dataset / f"{target}--{seed}.json"


def status(probe, state, **details):
    path = OUTPUT / "status.json"
    old = load_json(path) if path.is_file() else {}
    completed = {cell: sum(1 for _ in (OUTPUT / "progress" / cell).glob("*/*.json")) for cell in NEW_CELLS}
    old.update(status=state, updated_at_utc=probe.utc(), completed_new_refits=completed,
               expected_new_refits={cell: 132 for cell in NEW_CELLS}, **details)
    atomic_json(path, old)


def contrasts(arms, fast, fitted):
    """Only subtract B0@2700 from B@1800 within seed, then average the two contrasts."""
    def for_seed(seed):
        left, right = f"B-s{seed}", f"B0-s{seed}"
        cells = arms[left], arms[right]
        datasets = {row["dataset"]: row["task"] for row in fast[left].values()}
        entries = {}

        def add(scope, metric, unit, fixed, cv):
            entries[scope, metric, unit] = (*fixed, *cv)

        add("overall", "validation_z", "all", tuple(cell["fast"]["validation_z"] for cell in cells),
            tuple(cell["five_fold"]["validation_z"] for cell in cells))
        for scope in ("seed", "source", "dataset"):
            field = f"validation_z_by_{scope}"
            for unit in cells[0]["fast"][field]:
                add("exploration_split" if scope == "seed" else scope, "validation_z", unit,
                    tuple(cell["fast"][field][unit] for cell in cells),
                    tuple(cell["five_fold"][field][unit] for cell in cells))
        for name, task in datasets.items():
            field = "raw_metric_by_dataset"
            add("dataset", METRICS[task], name, tuple(cell["fast"][field][name] for cell in cells),
                tuple(cell["five_fold"][field][name] for cell in cells))
        require(fast[left].keys() == fast[right].keys() == fitted[left].keys() == fitted[right].keys(),
                f"Paired score unit coverage differs for training seed {seed}.")
        for key, row in fast[left].items():
            add("target_exploration_split", METRICS[row["task"]], "/".join(map(str, key)),
                (row["score"], fast[right][key]["score"]), (fitted[left][key]["score"], fitted[right][key]["score"]))
        return entries

    def row(training_seed, key, values, deltas=None):
        scope, metric, unit = key
        b_fast, b0_fast, b_cv, b0_cv = values
        fast_delta, cv_delta = deltas if deltas is not None else (b_fast - b0_fast, b_cv - b0_cv)
        return {"training_seed": training_seed, "scope": scope, "metric": metric, "unit": unit,
                "B_1800_fast": b_fast, "B0_2700_fast": b0_fast, "B_1800_five_fold": b_cv, "B0_2700_five_fold": b0_cv,
                "fast_delta": fast_delta, "five_fold_delta": cv_delta, "delta_shift": cv_delta - fast_delta,
                "direction_reversed": fast_delta * cv_delta < 0}

    seed_zero, seed_one = [for_seed(seed) for seed in (0, 1)]
    require(seed_zero.keys() == seed_one.keys() and len(seed_zero) == 177, "Fixed contrast coverage differs.")
    comparisons = []
    for key in seed_zero:
        left, right = row(0, key, seed_zero[key]), row(1, key, seed_one[key])
        paired = tuple(fmean(pair) for pair in zip(seed_zero[key], seed_one[key], strict=True))
        mean_deltas = tuple(fmean((left[field], right[field])) for field in ("fast_delta", "five_fold_delta"))
        comparisons.extend((left, right, row("paired_mean", key, paired, mean_deltas)))
    return comparisons


def export_results(probe, input_data, fitted, wall_seconds):
    from validation_probe import aggregate

    identity, fast, _, _, labels, prior = input_data
    arms = {}
    files = ["input-lock.json", "pin-lock.json", "comparisons.csv", "summary.json"]
    for cell in CELLS:
        rows = fitted[cell]
        require(rows.keys() == fast[cell].keys() and len(rows) == 144, f"Incomplete validation for {cell}.")
        counts = Counter()
        for key, row in rows.items():
            if fast[cell][key]["task"] == "regression":
                require(row == fast[cell][key], f"A RidgeCV row was changed for {cell}/{key}.")
                counts["ridgecv"] += 1
            elif cell == REUSE_CELL:
                require(row == prior[key], f"A prior five-fold row was changed for {cell}/{key}.")
                counts["prior_cv"] += 1
            else:
                verify_fit(row, fit_identity(fast[cell][key], cell, identity["weights"][cell], identity), labels[key])
                path = progress_path(cell, key)
                require(load_json(path) == row, f"The saved fit differs for {cell}/{key}.")
                files.append(str(path.relative_to(OUTPUT)))
                counts["new_cv"] += 1
            if fast[cell][key]["task"] != "regression":
                counts.update(labels=len(row["labels"]), iteration_limits=row["iteration_limit_count"])
        expected_count = (counts["prior_cv"], counts["new_cv"], counts["ridgecv"], counts["labels"])
        require(expected_count == ((132, 0, 12, 156) if cell == REUSE_CELL else (0, 132, 12, 156)),
                f"Unexpected fit or reuse counts for {cell}.")
        progress_count = sum(1 for _ in (OUTPUT / "progress" / cell).glob("*/*.json"))
        require(progress_count == counts["new_cv"], f"Unexpected fit progress files for {cell}.")
        method, seed, step = CELLS[cell]
        arms[cell] = {"method": method, "training_seed": seed, "checkpoint_step": step,
                      "fast": aggregate(fast[cell].values()), "five_fold": aggregate(rows.values()),
                      "new_classification_refits": counts["new_cv"], "prior_classification_rows": counts["prior_cv"],
                      "reused_regression_rows": counts["ridgecv"], "label_level_cv_records": counts["labels"],
                      "iteration_limit_count": counts["iteration_limits"]}
        name = f"{cell}-validation-144.json"
        atomic_json(OUTPUT / name, {"identity": identity["weights"][cell], "results": list(rows.values()), **arms[cell]})
        files.append(name)
    comparisons = contrasts(arms, fast, fitted)

    def export(handle):
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    probe.write_temporary(OUTPUT / "comparisons.csv", export)
    summary = {**identity, "complete": True, "arms": arms,
               "comparisons": [row for row in comparisons if row["scope"] != "target_exploration_split"],
               "fitting_wall_seconds_this_attempt": wall_seconds, "completed_at_utc": probe.utc()}
    atomic_json(OUTPUT / "summary.json", summary)
    return {"complete": True, "new_classification_refits": 396, "reused_full_b_s0_rows": 144,
            "reused_ridgecv_rows_in_refit_cells": 36, "new_label_level_cv_records": 468,
            "total_cell_rows_per_probe": 576, "comparison_rows": len(comparisons),
            "result_sha256": {name: sha(OUTPUT / name) for name in files}}


def clean_retained_features(locked):
    pins = load_json(OUTPUT / "pin-lock.json")
    entries = list(feature_entries(locked))
    require(pins.keys() == {str(path.relative_to(OUTPUT)) for path, _ in entries}, "Unexpected feature pin coverage.")
    retained = [path for path, _ in entries if os.path.lexists(path)]
    for path in retained:
        verify_pin(path, pins)
    for path in retained:
        path.unlink()
    root = OUTPUT / "inputs"
    if root.is_dir():
        for cell in CELLS:
            if (root / cell).is_dir():
                (root / cell).rmdir()
        root.rmdir()


def verified_completion(path):
    completion = load_json(path)
    files = completion["result_sha256"]
    require(completion["complete"] is True and {"input-lock.json", "pin-lock.json"} <= files.keys()
            and all(sha(OUTPUT / name) == digest for name, digest in files.items()), "The completed output has changed.")
    require(load_json(OUTPUT / "input-lock.json")["private_feature_pin_sha256"] == files["pin-lock.json"],
            "The retained feature manifest no longer matches the input lock.")
    return completion


def release_inputs(locked, probe, reviewed_sha256):
    completion = OUTPUT / "completion.json"
    require(completion.is_file() and sha(completion) == reviewed_sha256,
            "Input release requires the reviewed completion SHA-256.")
    verified_completion(completion)
    clean_retained_features(locked)
    status(probe, "complete", completion_sha256=reviewed_sha256, input_links_released=True)


def run(locked, probe, reviewed_sha256):
    lock = OUTPUT / "input-lock.json"
    require(lock.is_file() and sha(lock) == reviewed_sha256, "The reviewed input-lock SHA-256 is required.")
    expected = load_json(lock)
    require(expected["sensitivity_source_sha256"] == sha(SOURCE), "The reviewed wrapper source changed.")
    completion_path = OUTPUT / "completion.json"
    if completion_path.is_file():
        verified_completion(completion_path)
    else:
        input_data = evidence(locked, retained=True)
        require(input_data[0] == expected, "The prepared input identity has changed.")
        status(probe, "fitting", reviewed_input_lock_sha256=reviewed_sha256)
        started = monotonic()
        fitted = fit_new_cells(probe, *input_data)
        status(probe, "verifying")
        atomic_json(completion_path, export_results(probe, input_data, fitted, monotonic() - started))
    status(probe, "complete", completion_sha256=sha(completion_path), input_links_released=not (OUTPUT / "inputs").exists())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--release-inputs", action="store_true")
    mode.add_argument("--native-audit", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--reviewed-sha256")
    args = parser.parse_args()
    os.environ.update(ENVIRONMENT)
    priority = os.nice(0)
    if priority < 10:
        os.nice(10 - priority)
    locked = locked_inputs()
    if args.native_audit:
        native_audit(locked)
        return
    require(Path(os.path.abspath(sys.executable)) == CV_PYTHON, f"Use the locked CV environment: {CV_PYTHON}.")
    if args.preflight:
        print(json.dumps(evidence(locked)[0], indent=2), flush=True)
        return
    require(not (args.run or args.release_inputs) or args.reviewed_sha256,
            "The reviewed input-lock or completion SHA-256 is required.")

    import probe_sensitivity as probe

    require(not OUTPUT.is_symlink(), "Unexpected diagnostic output directory symlink.")
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "diagnostic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            if args.prepare:
                require(not (OUTPUT / "completion.json").is_file(), "The diagnostic already completed.")
                pin_features(locked)
                identity = evidence(locked, retained=True)[0]
                path = OUTPUT / "input-lock.json"
                if path.is_file():
                    require(load_json(path) == identity, "The prior prepared input identity changed.")
                else:
                    atomic_json(path, identity)
                status(probe, "prepared", retained_feature_matrices=40, input_lock_sha256=sha(path))
                print(json.dumps({"input_lock": str(path), "sha256": sha(path), "new_fits_started": 0}), flush=True)
            elif args.run:
                run(locked, probe, args.reviewed_sha256)
            else:
                release_inputs(locked, probe, args.reviewed_sha256)
        except Exception as error:
            status(probe, "failed", error=str(error))
            raise


if __name__ == "__main__":
    main()
