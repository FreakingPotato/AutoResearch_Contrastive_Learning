"""Fixed four-cell CPU validation diagnostic for E3600 and B02700."""

import argparse
from collections import Counter
import csv
import fcntl
from importlib.util import module_from_spec, spec_from_file_location
import json
from math import fsum, isclose
import os
from pathlib import Path
import sys
from time import monotonic


SOURCE = Path(__file__).resolve()
PRIVATE = SOURCE.parent
PRETRAINING = Path("work/autoresearch/pretraining").resolve()
EVALUATION = PRETRAINING / "evaluation"
OUTPUT = PRIVATE / "results"
PROTOCOL_SHA = "3a0731ab77c704cc8dc58e4ec597bb760becbea4485af0770c7cb945ea4fb460"
EVIDENCE_SHA = "7db6cd293ee8d3d05451c810f212e35cac7fbacc31db5564fdddb5f54d33736e"
DRIVER = "evaluation/probe_sensitivity_time_to_performance.py"
CONTRAST_DRIVER = "evaluation/probe_sensitivity_2700.py"
CELLS = {"B0-s0": ("B0", 0, 2700), "B0-s1": ("B0", 1, 2700),
         "E-s0": ("E", 0, 3600), "E-s1": ("E", 1, 3600)}
REUSED = ("B0-s0", "B0-s1")
NEW = ("E-s0", "E-s1")
SEEDS = [2541, 2547, 413]
ENVIRONMENT = {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
               "MKL_NUM_THREADS": "1", "BLIS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1"}
os.environ.update(ENVIRONMENT)
sys.path[:0] = [str(EVALUATION), str(PRETRAINING)]

from panel_common import PANEL_SHA256, atomic_json, load_json, load_panel, sha


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_file(entry):
    path = PRETRAINING / entry["file"]
    require(sha(path) == entry["sha256"], f"Locked input changed: {entry['file']}.")
    return path


def locked_inputs():
    require(sha(PRIVATE / "protocol.md") == PROTOCOL_SHA and sha(PRIVATE / "evidence.json") == EVIDENCE_SHA,
            "The private diagnostic protocol or evidence changed.")
    evidence = load_json(PRIVATE / "evidence.json")
    reuse = evidence["reuse"]
    require(evidence["cells"] == {cell: list(value) for cell, value in CELLS.items()}
            and evidence["training_seeds"] == [0, 1] and evidence["split_seeds"] == SEEDS
            and evidence["cut"] == "validation" and evidence["new_refit_arms"] == list(NEW)
            and set(evidence["arms"]) == set(evidence["lineage"]) == set(CELLS)
            and set(reuse["validation"]) == set(REUSED)
            and tuple(reuse[key] for key in ("fit_completion_records", "fully_reused_rows",
                                            "reused_E_regression_rows", "new_classification_units",
                                            "new_label_selection_records")) == (404, 288, 24, 264, 312),
            "The fixed four-cell design changed.")
    for name, digest in evidence["source_sha256"].items():
        verified_file({"file": name, "sha256": digest})
    return evidence


def native_audit(locked):
    from adaptive_evidence import audit_stage, stage_id
    import e_walltime

    frozen = locked["frozen_fast_snapshot"]
    plan_file = PRIVATE / "screening-plan.json"
    fast_file = PRIVATE / "fast-time-snapshot.json"
    require(sha(plan_file) == frozen["plan_sha256"] and sha(fast_file) == frozen["time_to_performance_sha256"],
            "The fixed fast-probe snapshot changed.")
    old_plan, fast = map(load_json, (plan_file, fast_file))
    audit = load_json(verified_file(frozen["independent_audit"]))
    require(audit["status"] == "verified"
            and audit["snapshot_sha256"]["evaluation/report/public-time-to-performance.json"] == sha(fast_file)
            and fast["plan_sha256"] == frozen["plan_sha256"], "The fixed fast-probe snapshot lacks independent verification.")
    plan = load_json(PRETRAINING / "trials.json")
    require(plan["jobs"][:len(old_plan["jobs"])] == old_plan["jobs"]
            and plan["adaptive_admissions"][:len(old_plan["adaptive_admissions"])] == old_plan["adaptive_admissions"]
            and plan["adaptive_ranking"] == old_plan["adaptive_ranking"], "The original jobs or ranking changed.")
    e_walltime.protocol_pin(PRETRAINING)
    booking = e_walltime.history(old_plan)[0]
    jobs = {job["id"]: job for job in old_plan["jobs"]}
    panel = load_panel()
    state = load_json(PRETRAINING / "trials.state.json")["jobs"]
    checked, weights, elapsed = {}, {}, {}
    for cell, (method, seed, target) in CELLS.items():
        chain = [*locked["lineage"][cell], locked["arms"][cell]]
        require(len(chain) == target // 900, f"Unexpected ancestry length for {cell}.")
        receipts = []
        for step, node in zip(range(900, target + 1, 900), chain, strict=True):
            run = stage_id(method, seed, step)
            require(node["run"] == run and node["step"] == step, f"Unexpected checkpoint selection for {cell}.")
            for key in ("checkpoint", "manifest", "panel_input", "scores"):
                verified_file(node[key])
            stage = audit_stage(PRETRAINING, plan, panel, jobs[run], state[run], checked)
            require(stage.matched and stage.actual_step == step
                    and stage.checkpoint == (PRETRAINING / node["checkpoint"]["file"]).resolve()
                    and (stage.checkpoint_sha, stage.encoder_sha, stage.score_sha) == (
                        node["checkpoint"]["sha256"], node["encoder_sha256"], node["scores"]["sha256"]),
                    f"The audited checkpoint or validation differs for {run}.")
            checked[run] = stage
            receipts.append({**stage.receipt(), "checkpoint": node["checkpoint"]["file"]})
        final = receipts[-1]
        require(method == "B0" or (final["job"] in booking["jobs"] and e_walltime.is_diagnostic(jobs[final["job"]])),
                f"The E endpoint lacks its registered wall-time admission: {cell}.")
        weights[cell] = {**final, "parent": receipts[-2], "lineage": receipts[:-1]}
        elapsed[cell] = fsum(row["step_wall_seconds"] for row in receipts)
    scope = fast["e_walltime_diagnostic"]
    comparison = scope["comparisons"]
    for seed in (0, 1):
        e = next(row for row in comparison["observed_series"][str(seed)] if row["step"] == 3600)
        b0 = fast["thresholds"]["b0_2700_by_training_seed"][str(seed)]
        for cell, row in ((f"E-s{seed}", e), (f"B0-s{seed}", b0)):
            require((row["step"], row["score_sha256"], row["checkpoint_sha256"], row["validation_z"]) ==
                    tuple(weights[cell][key] for key in ("step", "score_sha256", "checkpoint_sha256", "validation_z"))
                    and isclose(row["cumulative_training_wall_seconds"], elapsed[cell], abs_tol=1e-9),
                    f"The fast-probe time gate differs from native evidence for {cell}.")
    e_cells = [f"E-s{seed}" for seed in (0, 1)]
    e_mean = fsum(weights[cell]["validation_z"] for cell in e_cells) / 2
    b0_mean = fsum(weights[cell]["validation_z"] for cell in REUSED) / 2
    e_seconds = fsum(elapsed[cell] for cell in e_cells) / 2
    b0_seconds = fsum(elapsed[cell] for cell in REUSED) / 2
    hit = comparison["paired_mean"]["b0_2700"]
    require(scope["protocol_sha256"] == e_walltime.PROTOCOL_SHA
            and scope["maximum_extension_wall_seconds"] == e_walltime.LIMIT == 5400
            and all(elapsed[cell] <= 5400 for cell in e_cells)
            and e_mean >= b0_mean and e_seconds < b0_seconds
            and hit["status"] == "observed" and hit["hit"]["step"] == 3600
            and hit["hit"]["validation_z"] == e_mean and fast["thresholds"]["b0_2700_paired_mean"] == b0_mean,
            "The registered fast-probe diagnostic entrance conditions differ.")
    print(json.dumps(weights), flush=True)


def b0_reuse(base, locked, first_weight, labels, environment):
    spec = locked["reuse"]
    root = verified_file(spec["completion"]).parent
    completion = load_json(root / "completion.json")
    input_lock = load_json(verified_file(spec["input_lock"]))
    audit = load_json(verified_file(spec["audit"]))
    prior = load_json(verified_file(spec["evidence"]))
    hashes = completion["result_sha256"]
    require(completion["complete"] is True and len(hashes) == 404 and audit["status"] == "verified"
            and audit["files_sha256"][spec["completion"]["file"]] == spec["completion"]["sha256"]
            and hashes["input-lock.json"] == spec["input_lock"]["sha256"]
            and input_lock["evidence_manifest_sha256"] == spec["evidence"]["sha256"]
            and input_lock["sensitivity_source_sha256"] == locked["source_sha256"][DRIVER]
            and input_lock["scientific_source_sha256"] == locked["source_sha256"]["evaluation/probe_sensitivity.py"]
            and input_lock["official_probe_sha256"] == locked["source_sha256"]["evaluation/official_test.py"]
            and input_lock["fast_probe_sha256"] == locked["source_sha256"]["evaluation/validation_probe.py"]
            and input_lock["environment"] == environment and input_lock["split_seeds"] == SEEDS
            and input_lock["panel_sha256"] == PANEL_SHA256 and input_lock["cut"] == "validation",
            "The prior B0 validation run, independent audit or environment changed.")
    for name, digest in hashes.items():
        base.verified_file({"sha256": digest}, root / name)
    require(first_weight == input_lock["weights"][REUSED[0]], "The first B0 reference no longer matches the old lock.")
    controls = {}
    for cell in REUSED:
        node = locked["arms"][cell]
        previous = prior["arms"][cell]
        weight = input_lock["weights"][cell]
        entry = spec["validation"][cell]
        path = verified_file(entry)
        stored = load_json(path)
        require(stored["identity"] == weight and hashes[path.name] == entry["sha256"] ==
                audit["arm_receipts_sha256"][cell]["cv_score"]
                and weight["checkpoint_sha256"] == node["checkpoint"]["sha256"]
                and weight["encoder_sha256"] == node["encoder_sha256"]
                and weight["score_sha256"] == node["scores"]["sha256"]
                and node["scores"] == previous["scores"] and node["run"] == previous["run"] == weight["job"]
                and tuple(CELLS[cell][1:]) == (weight["seed"], weight["step"])
                and all({k: value for k, value in feature.items() if k != "bytes"} == previous["features"][name]
                        for name, feature in node["features"].items()), f"The reused B0 weight or validation provenance differs: {cell}.")
        fast = base.units(load_json(verified_file(node["scores"]))["results"])
        rows = base.units(stored["results"])
        require(fast.keys() == rows.keys(), f"Incomplete B0 validation reuse: {cell}.")
        counts = Counter()
        for key, row in fast.items():
            record = rows[key]
            if row["task"] == "regression":
                require(record == row, f"The reused B0 RidgeCV record differs: {cell}/{key}.")
                counts["ridge"] += 1
            else:
                dataset, target, seed = key
                progress = f"progress/{cell}/{dataset}/{target}--{seed}.json"
                path = base.verified_file({"sha256": hashes[progress]}, root / progress)
                require(load_json(path) == record, f"The reused B0 classification record differs: {cell}/{key}.")
                base.verify_fit(record, base.fit_identity(row, cell, weight, input_lock), labels[key])
                counts.update(cv=1, labels=len(record["labels"]))
        require(counts == {"ridge": 12, "cv": 132, "labels": 156}, f"Unexpected B0 record count: {cell}.")
        controls[cell] = rows
    return controls


def isolated_driver(locked, relative, module_name):
    path = verified_file({"file": relative, "sha256": locked["source_sha256"][relative]})
    spec = spec_from_file_location(module_name, path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def configure(locked):
    base = isolated_driver(locked, DRIVER, "_e3600_fit_driver")
    base.OUTPUT, base.SOURCE = OUTPUT, SOURCE
    base.PROTOCOL_SHA256, base.EVIDENCE_SHA256 = PROTOCOL_SHA, EVIDENCE_SHA
    base.CELLS, base.NEW_CELLS, base.REUSE_CELL = CELLS, NEW, REUSED[0]
    base.reused_rows = lambda inputs, weight, fast, labels, env: b0_reuse(base, inputs, weight, labels, env)
    require(base.WORKERS == 16 and base.ENVIRONMENT == ENVIRONMENT, "The reviewed CPU resource envelope changed.")
    return base


def evidence(base, locked, retained):
    # The reviewed driver audits the matrices, split identities and all four raw fast-probe cells.
    inputs = {**locked, "fast_time_audit": locked["frozen_fast_snapshot"]["independent_audit"]}
    identity, fast, features, splits, labels, controls = base.evidence(inputs, retained=retained)
    identity["analysis"] = "post_hoc_fixed_E3600_B02700_validation_probe_sensitivity"
    identity["prior_b0_2700_reuse"] = identity.pop("prior_b_s0_reuse")
    identity["frozen_fast_snapshot"] = locked["frozen_fast_snapshot"]
    require(set(controls) == set(REUSED) and len(features) == 40,
            "The independent input audit does not cover all four cells.")
    return identity, fast, features, splits, labels, controls


def export_results(base, probe, locked, inputs, fitted, seconds):
    from validation_probe import aggregate

    identity, fast, _, _, labels, controls = inputs
    arms = {}
    files = ["input-lock.json", "pin-lock.json", "comparisons.csv", "summary.json"]
    for cell, (method, seed, step) in CELLS.items():
        rows = fitted[cell]
        require(len(rows) == 144 and rows.keys() == fast[cell].keys(), f"Incomplete validation for {cell}.")
        if cell in REUSED:
            require(rows == controls[cell], f"A previously reviewed B0 row changed for {cell}.")
        counts = Counter()
        for key, row in rows.items():
            original = fast[cell][key]
            if original["task"] == "regression":
                require(row == original, f"A RidgeCV result changed for {cell}/{key}.")
                counts["ridge"] += 1
                continue
            counts.update(labels=len(row["labels"]), iteration_limits=row["iteration_limit_count"])
            if cell in NEW:
                base.verify_fit(row, base.fit_identity(original, cell, identity["weights"][cell], identity), labels[key])
                path = base.progress_path(cell, key)
                require(load_json(path) == row, f"A new E fit differs from its progress file: {cell}/{key}.")
                files.append(str(path.relative_to(OUTPUT)))
                counts["new_cv"] += 1
        expected = 132 if cell in NEW else 0
        require(counts["ridge"] == 12 and counts["labels"] == 156 and counts["new_cv"] == expected
                and sum(1 for _ in (OUTPUT / "progress" / cell).glob("*/*.json")) == expected,
                f"Unexpected fit or reuse count for {cell}.")
        arms[cell] = {"method": method, "training_seed": seed, "checkpoint_step": step,
                      "fast": aggregate(fast[cell].values()), "five_fold": aggregate(rows.values()),
                      "prior_validation_rows": 144 if cell in REUSED else 0,
                      "new_classification_units": expected, "ridgecv_rows": counts["ridge"],
                      "label_level_cv_records": counts["labels"], "iteration_limit_count": counts["iteration_limits"]}
        name = f"{cell}-validation-144.json"
        atomic_json(OUTPUT / name, {"identity": identity["weights"][cell], "results": list(rows.values()), **arms[cell]})
        files.append(name)
    comparator = isolated_driver(locked, CONTRAST_DRIVER, "_e3600_fixed_contrasts")
    comparator.CONTRASTS = (("E3600-B02700", "E", "B0", 2700),)
    comparisons = comparator.contrast_rows(arms, fast, fitted, base.METRICS)
    require(len(comparisons) == 531, "The complete fixed contrast requires 531 rows.")

    def write_comparisons(handle):
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    probe.write_temporary(OUTPUT / "comparisons.csv", write_comparisons)
    atomic_json(OUTPUT / "summary.json", {**identity, "complete": True, "arms": arms,
                "comparisons": [row for row in comparisons if row["scope"] != "target_exploration_split"],
                "fitting_wall_seconds_this_attempt": seconds, "completed_at_utc": probe.utc()})
    return {"complete": True, "new_classification_refits": 264, "new_label_level_cv_records": 312,
            "reused_full_b0_2700_rows": 288, "reused_ridgecv_rows_in_E_cells": 24, "rows_per_probe": 576,
            "comparison_rows": len(comparisons), "result_sha256": {name: sha(OUTPUT / name) for name in files}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    for mode in ("preflight", "prepare", "run", "release-inputs", "native-audit"):
        modes.add_argument(f"--{mode}", action="store_true")
    parser.add_argument("--reviewed-sha256")
    args = parser.parse_args()
    nice = os.nice(0)
    if nice < 10:
        os.nice(10 - nice)
    locked = locked_inputs()
    if args.native_audit:
        native_audit(locked)
        return
    base = configure(locked)
    require(Path(os.path.abspath(sys.executable)) == base.CV_PYTHON, "Use the locked CPU CV environment.")
    if args.preflight:
        print(json.dumps(evidence(base, locked, retained=False)[0], indent=2))
        return
    if args.run or args.release_inputs:
        require(args.reviewed_sha256, "This mode requires the independently reviewed SHA-256.")

    import probe_sensitivity as probe

    require(not OUTPUT.is_symlink(), "Unexpected symlink for the private output directory.")
    OUTPUT.mkdir(mode=0o700, exist_ok=True)
    require(OUTPUT.stat().st_dev == PRETRAINING.stat().st_dev, "Private inputs require the same filesystem.")
    with (OUTPUT / "diagnostic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        input_lock, completion = (OUTPUT / name for name in ("input-lock.json", "completion.json"))
        if args.prepare:
            require(not completion.exists(), "The diagnostic already completed.")
            base.pin_features(locked)
            identity = evidence(base, locked, retained=True)[0]
            if input_lock.exists():
                require(load_json(input_lock) == identity, "The prepared input lock changed.")
            else:
                atomic_json(input_lock, identity)
            base.status(probe, "prepared", input_lock_sha256=sha(input_lock), retained_feature_matrices=40)
            print(json.dumps({"input_lock_sha256": sha(input_lock), "new_fits_started": 0}))
        elif args.release_inputs:
            base.release_inputs(locked, probe, args.reviewed_sha256)
        else:
            require(input_lock.is_file() and sha(input_lock) == args.reviewed_sha256, "The reviewed input lock differs.")
            if completion.exists():
                base.verified_completion(completion)
                return
            inputs = evidence(base, locked, retained=True)
            require(inputs[0] == load_json(input_lock), "The reviewed input identity changed.")
            identity, fast, features, splits, labels, controls = inputs
            base.status(probe, "fitting", reviewed_input_lock_sha256=args.reviewed_sha256)
            started = monotonic()
            fitted = base.fit_new_cells(probe, identity, fast, features, splits, labels, controls[REUSED[0]])
            fitted[REUSED[1]] = controls[REUSED[1]]
            atomic_json(completion, export_results(base, probe, locked, inputs, fitted, monotonic() - started))
            base.status(probe, "complete", completion_sha256=sha(completion), input_links_released=False)


if __name__ == "__main__":
    main()
