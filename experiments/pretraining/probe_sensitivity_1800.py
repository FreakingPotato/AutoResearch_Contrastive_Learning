"""Audit and run the post-hoc, CPU-only matched 1800-step validation diagnostic."""

import argparse
from collections import Counter
import csv
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import subprocess
import sys

from panel_common import HERE, PANEL_SHA256, WIDTH, WORK, atomic_json, load_json, load_panel, sha


PRETRAINING = HERE.parent
SOURCE = Path(__file__).resolve()
OUTPUT = HERE / "probe-sensitivity-1800"
PROTOCOL = HERE / "probe-sensitivity-1800.md"
PROTOCOL_SHA256 = "3d56baef960be5b2e0fcc2897bcadfce008066010bf6e25d48a801953a615016"
EVIDENCE = HERE / "probe-sensitivity-1800-evidence.json"
EVIDENCE_SHA256 = "b09442b3e4c6c337b5d975df6a4b36f2c8a1f930a2310232e768197396816908"
TRAIN_PYTHON = WORK / "venv/bin/python"
CV_PYTHON = WORK / "mrnabench-eval/cv-env/bin/python"
RUNS = {
    "B0": "baseline-scratch-s0-v1-to-1800",
    "A": "gather-scratch-s0-v1-to-1800",
    "B": "joint-lse-scratch-s0-v1-to-1800",
}
SEEDS = [2541, 2547, 413]
WORKERS = 8
ENVIRONMENT = {
    "CUDA_VISIBLE_DEVICES": "",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_file(entry, path=None):
    if path is None:
        path = PRETRAINING / entry["file"]
    require(sha(path) == entry["sha256"], f"Locked file changed: {path}")
    return path


def locked_inputs():
    require(sha(PROTOCOL) == PROTOCOL_SHA256, "The 1800-step protocol hash differs.")
    require(sha(EVIDENCE) == EVIDENCE_SHA256, "The 1800-step evidence manifest hash differs.")
    locked = load_json(EVIDENCE)
    require(locked["training_seed"] == 0 and locked["checkpoint_step"] == 1800
            and locked["split_seeds"] == SEEDS and locked["cut"] == "validation"
            and {arm: entry["run"] for arm, entry in locked["arms"].items()} == RUNS,
            "The input manifest describes a different design.")
    for source, digest in locked["source_sha256"].items():
        verified_file({"file": source, "sha256": digest})
    return locked


def native_audit(locked):
    sys.path.insert(0, str(PRETRAINING))
    from adaptive_evidence import audit_stage, paired_difference

    panel = load_panel()
    plan = load_json(PRETRAINING / "trials.json")
    jobs = {job["id"]: job for job in plan["jobs"]}
    states = load_json(PRETRAINING / "trials.state.json")["jobs"]
    previous = {}
    for arm in RUNS:
        records = locked["arms"][arm]
        parent = records["parent"]
        require(parent["step"] == 900 and jobs[records["run"]]["parent"] == parent["run"],
                f"Wrong parent for {arm}.")
        for entry, step in ((parent, 900), (records, 1800)):
            for key in ("checkpoint", "manifest", "panel_input", "scores"):
                verified_file(entry[key])
            run = entry["run"]
            stage = audit_stage(PRETRAINING, plan, panel, jobs[run], states[run], previous)
            receipt = stage.receipt()
            require(receipt["seed"] == 0 and receipt["step"] == step
                    and stage.checkpoint == (PRETRAINING / entry["checkpoint"]["file"]).resolve()
                    and stage.checkpoint_sha == entry["checkpoint"]["sha256"]
                    and stage.encoder_sha == entry["encoder_sha256"]
                    and stage.score_sha == entry["scores"]["sha256"], f"Native stage differs for {run}.")
            previous[run] = stage
        verified_file(records["independent_audit"])

    result = {}
    for arm, run in RUNS.items():
        stage = previous[run]
        parent = previous[stage.job["parent"]]
        if arm != "B0":
            baseline = previous[RUNS["B0"]]
            paired_difference(baseline, stage)
            paired_difference(previous[baseline.job["parent"]], parent)
        records = locked["arms"][arm]
        parent_receipt = {**parent.receipt(), "checkpoint": records["parent"]["checkpoint"]["file"]}
        result[arm] = {**stage.receipt(), "checkpoint": records["checkpoint"]["file"], "parent": parent_receipt}
    print(json.dumps(result), flush=True)


def feature_entries(locked):
    for arm in RUNS:
        for name, feature in locked["arms"][arm]["features"].items():
            for suffix, entry in ((".npy", feature), (".json", feature["metadata"])):
                original = PRETRAINING / entry["file"]
                require(original == PRETRAINING / "runs" / RUNS[arm] / "panel/features" / (name + suffix),
                        f"Wrong feature path for {arm}/{name}.")
                yield OUTPUT / "inputs" / arm / original.name, original


def inode(path):
    info = path.stat()
    return [info.st_dev, info.st_ino]


def check_pin(path, pins):
    require(not path.is_symlink() and not path.parent.is_symlink() and not path.parent.parent.is_symlink()
            and path.is_file() and inode(path) == pins[str(path.relative_to(OUTPUT))],
            f"Path is not a retained input hard link: {path}.")


def pin_features(locked):
    entries = list(feature_entries(locked))
    manifest = OUTPUT / "pin-lock.json"
    if not manifest.exists():
        require(not os.path.lexists(OUTPUT / "inputs"), "The private input directory already exists.")
        atomic_json(manifest, {str(path.relative_to(OUTPUT)): inode(original) for path, original in entries})
    pins = load_json(manifest)
    for path, original in entries:
        require(not path.parent.is_symlink() and not path.parent.parent.is_symlink(),
                f"Unexpected input directory symlink: {path.parent}.")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not os.path.lexists(path):
            require(inode(original) == pins[str(path.relative_to(OUTPUT))], f"Original inode changed: {original}.")
            os.link(original, path)
        check_pin(path, pins)


def evidence(inputs=None):
    import numpy as np
    import sklearn
    from validation_probe import label_rows, published_validation, split_for, split_rows

    locked = locked_inputs()
    panel = load_panel()
    require(panel["exploration_seeds"] == SEEDS and len(panel["datasets"]) == 10,
            "The panel differs from the frozen exploration design.")
    for arm in RUNS:
        require(locked["arms"][arm]["features"].keys() == panel["datasets"].keys(),
                f"The feature manifest has wrong dataset coverage for {arm}.")
    for _ in feature_entries(locked):
        pass
    if inputs is not None:
        pins = load_json(OUTPUT / "pin-lock.json")
        for path, _ in feature_entries(locked):
            check_pin(path, pins)
    raw = subprocess.check_output(
        [str(TRAIN_PYTHON), "-B", str(SOURCE), "--native-audit"], text=True, timeout=120,
    )
    weights = json.loads(raw)
    identity = {
        "analysis": "post_hoc_validation_only",
        "protocol_sha256": PROTOCOL_SHA256,
        "evidence_manifest_sha256": EVIDENCE_SHA256,
        "panel_sha256": PANEL_SHA256,
        "fast_probe_sha256": locked["source_sha256"]["evaluation/validation_probe.py"],
        "official_probe_sha256": locked["source_sha256"]["evaluation/official_test.py"],
        "sensitivity_source_sha256": sha(SOURCE),
        "reused_900_source_sha256": locked["source_sha256"]["evaluation/probe_sensitivity.py"],
        "sklearn": sklearn.__version__,
        "environment": {"python": sys.version, **{name: version(name) for name in (
            "numpy", "scipy", "pandas", "pyarrow", "scikit-learn", "threadpoolctl",
        )}},
        "training_seed": 0,
        "checkpoint_step": 1800,
        "split_seeds": SEEDS,
        "weights": weights,
        "cut": "validation",
    }
    scores, features, splits = {}, {}, {}
    standards = published_validation(panel)
    for arm in RUNS:
        results = load_json(verified_file(locked["arms"][arm]["scores"]))["results"]
        scores[arm] = {(row["dataset"], row["target"], row["seed"]): row for row in results}
        require(len(scores[arm]) == len(results) == 144, f"Incomplete validation score receipt for {arm}.")

    matrix_bytes = 0
    labels_per_arm = 0
    for name, spec in panel["datasets"].items():
        frame, row_count = label_rows(name, spec)
        splitter = split_for(spec, panel)
        for arm, weight in weights.items():
            frozen = locked["arms"][arm]["features"][name]
            staged = inputs / arm / f"{name}.npy" if inputs is not None else None
            path = verified_file(frozen, staged)
            metadata = verified_file(frozen["metadata"], staged.with_suffix(".json") if staged else None)
            record = load_json(metadata)
            track = record["identity"]
            require(track["checkpoint_sha256"] == weight["checkpoint_sha256"]
                    and track["encoder_sha256"] == weight["encoder_sha256"] and track["step"] == 1800
                    and track["dataset"] == name and track["data_sha256"] == spec["data_sha256"]
                    and track["embedding_width"] == WIDTH and track["precision"] == "float32"
                    and record["feature_sha256"] == frozen["sha256"], f"Feature provenance differs for {arm}/{name}.")
            values = np.load(path, mmap_mode="r", allow_pickle=False)
            require(values.shape == (row_count, WIDTH) and frozen["rows"] == row_count
                    and values.dtype == np.float32, f"Feature shape or dtype differs for {arm}/{name}.")
            features[arm, name] = values, frozen["sha256"]
            matrix_bytes += path.stat().st_size
        for target in spec["targets"]:
            for seed in SEEDS:
                key = name, target, seed
                split = split_rows(frame, splitter, target, seed, spec.get("variant_delta", False))
                reference = standards.loc[key]
                require(float(reference["scale"]) > 0, f"Invalid validation normalization for {key}.")
                tasks = set()
                for arm, weight in weights.items():
                    row = scores[arm][key]
                    require(row["phase"] == "exploration" and row["cut"] == "validation"
                            and row["data_sha256"] == spec["data_sha256"] and row["split_sha256"] == split[-1]
                            and row["feature_sha256"] == features[arm, name][1]
                            and row["checkpoint_sha256"] == weight["checkpoint_sha256"]
                            and row["panel_sha256"] == PANEL_SHA256
                            and row["probe_source_sha256"] == identity["fast_probe_sha256"]
                            and row["n_train"] == len(split[2]) and row["n_validation"] == len(split[3])
                            and abs(row["reference_validation_mean"] - float(reference["average"])) <= 1e-12
                            and abs(row["reference_validation_std"] - float(reference["scale"])) <= 1e-12
                            and row["reference_validation_models"] == int(reference["count"]),
                            f"The validation split or receipt differs for {arm}/{key}.")
                    tasks.add(row["task"])
                require(tasks <= {"classification", "multilabel", "regression"} and len(tasks) == 1,
                        f"Task type differs for {key}.")
                if tasks == {"classification"}:
                    labels_per_arm += 1
                if tasks == {"multilabel"}:
                    labels_per_arm += np.stack(split[2]).shape[1]
                splits[key] = split
    require(len(splits) == 144 and len(features) == 30 and matrix_bytes == locked["feature_matrix_bytes"],
            "The audited split or feature count differs.")
    for arm in RUNS:
        counts = Counter(row["task"] == "regression" for row in scores[arm].values())
        require(counts == {False: 132, True: 12}, f"Refit or reuse count differs for {arm}.")
    require(labels_per_arm == 156, "Expected 156 label-level fits per arm.")
    return identity, scores, features, splits


def prepare(locked):
    pin_features(locked)
    identity = evidence(OUTPUT / "inputs")[0]
    path = OUTPUT / "input-lock.json"
    if path.exists():
        require(load_json(path) == identity, "The staged 1800-step input identity has changed.")
    else:
        atomic_json(path, identity)
    return identity


def result_hashes():
    summary = load_json(OUTPUT / "summary.json")
    identity = load_json(OUTPUT / "input-lock.json")
    require(summary["complete"] is True and all(summary[key] == value for key, value in identity.items()),
            "Completed fit summary has different input evidence.")
    files = ["summary.json", "input-lock.json", "pin-lock.json", "comparisons.csv", "utr5-contribution.json"]
    for arm in RUNS:
        arm_file = f"{arm}-validation-144.json"
        files.append(arm_file)
        record = load_json(OUTPUT / arm_file)
        results = record["results"]
        refitted = [row for row in results if row["task"] != "regression"]
        regression = [row for row in results if row["task"] == "regression"]
        require(len({(row["dataset"], row["target"], row["seed"]) for row in results}) == 144
                and len(refitted) == 132 and len(regression) == 12
                and sum(len(row["labels"]) for row in refitted) == 156
                and all(row["seed"] in SEEDS and row["cut"] == "validation" for row in results),
                f"Unexpected result coverage for {arm}.")
        regression_source = load_json((PRETRAINING / identity["weights"][arm]["checkpoint"]).parent /
                                      "panel/scores-exploration.json")["results"]
        original_rows = {(row["dataset"], row["target"], row["seed"]): row for row in regression_source}
        require(all(row == original_rows[row["dataset"], row["target"], row["seed"]] for row in regression),
                f"Regression rows were altered for {arm}.")
        progress_files = []
        for row in refitted:
            path = f'progress/{arm}/{row["dataset"]}/{row["target"]}--{row["seed"]}.json'
            require(load_json(OUTPUT / path) == row, f"Progress record differs: {path}.")
            progress_files.append(path)
        require(len(list((OUTPUT / "progress" / arm).glob("*/*.json"))) == 132,
                f"Unexpected progress record coverage for {arm}.")
        files.extend(progress_files)
    with (OUTPUT / "comparisons.csv").open(newline="") as stream:
        comparisons = Counter((row["pair"], row["scope"] == "target_seed") for row in csv.DictReader(stream))
    require(comparisons == {(pair, target): 144 if target else 33
                            for pair in ("B-B0", "A-B0", "B-A") for target in (True, False)},
            "The comparison export does not contain all 531 rows.")
    return {filename: sha(OUTPUT / filename) for filename in files}


def finish(locked, probe):
    receipt = OUTPUT / "completion.json"
    if not receipt.exists():
        summary = load_json(OUTPUT / "summary.json")
        source_rows = [row for row in summary["comparisons"]
                       if row["pair"] == "B-B0" and row["scope"] == "source"]
        require(len(source_rows) == 9, "Expected nine equally weighted source groups.")
        utr5_source, = (row for row in source_rows if row["unit"] == "utr-vep")
        overall, = (row for row in summary["comparisons"]
                    if row["pair"] == "B-B0" and row["scope"] == "overall")
        contribution = {"pair": "B-B0", "source": "utr-vep", "source_count": len(source_rows)}
        for method, field in (("fast", "fast_delta"), ("five_fold", "five_fold_delta")):
            delta = utr5_source[field] / len(source_rows)
            contribution[method] = {"source_delta_z": utr5_source[field], "contribution_z": delta,
                                    "overall_delta_z": overall[field],
                                    "share_of_overall_delta": delta / overall[field] if overall[field] else None}
        atomic_json(OUTPUT / "utr5-contribution.json", contribution)
    verified = {"complete": True, "result_sha256": result_hashes(), "refitted_units": 396,
                "reused_regression_units": 36, "label_level_cv_fits": 468}
    if receipt.exists():
        require(load_json(receipt) == verified, "The completed 1800-step output has changed.")
    else:
        atomic_json(receipt, verified)

    # Only remove the hard links made in this diagnostic's private inputs directory.
    pins = load_json(OUTPUT / "pin-lock.json")
    for path, _ in feature_entries(locked):
        if os.path.lexists(path):
            check_pin(path, pins)
            path.unlink()
    inputs = OUTPUT / "inputs"
    if inputs.is_dir():
        for arm in RUNS:
            if (inputs / arm).is_dir():
                (inputs / arm).rmdir()
        inputs.rmdir()
    probe.write_status(OUTPUT, "complete", input_links_released=True, completion_sha256=sha(receipt))


def run(locked, probe):
    receipt = OUTPUT / "completion.json"
    if not receipt.exists():
        require((OUTPUT / "input-lock.json").is_file(), "Prepare and verify the pinned inputs before launching.")
        original_evidence, original_status = probe.evidence, probe.write_status
        try:
            probe.evidence = evidence
            # The reused worker finishes its own outputs before this wrapper verifies and hashes them.
            def fit_status(output, status, **details):
                original_status(output, "verifying" if status == "complete" else status, **details)

            probe.write_status = fit_status
            probe.run_fits(OUTPUT, WORKERS)
        finally:
            probe.evidence, probe.write_status = original_evidence, original_status
    finish(locked, probe)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--prepare", action="store_true")
    mode.add_argument("--run", action="store_true")
    mode.add_argument("--native-audit", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    os.environ.update(ENVIRONMENT)
    priority = os.nice(0)
    if priority < 10:
        os.nice(10 - priority)
    locked = locked_inputs()
    if args.native_audit:
        native_audit(locked)
        return
    require(Path(os.path.abspath(sys.executable)) == CV_PYTHON, f"Run with the locked CV environment: {CV_PYTHON}")
    if args.preflight:
        print(json.dumps(evidence()[0], indent=2), flush=True)
        return

    import probe_sensitivity as probe

    require(not OUTPUT.is_symlink(), f"Unexpected output directory symlink: {OUTPUT}.")
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "diagnostic.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.prepare:
            require(not (OUTPUT / "completion.json").exists(), "The diagnostic already completed.")
            identity = prepare(locked)
            probe.write_status(OUTPUT, "prepared", retained_feature_matrices=30, worker_count=WORKERS)
            print(json.dumps(identity, indent=2), flush=True)
        else:
            try:
                run(locked, probe)
            except Exception as error:
                probe.write_status(OUTPUT, "failed", error=str(error))
                raise


if __name__ == "__main__":
    main()
