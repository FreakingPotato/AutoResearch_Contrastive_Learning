"""Summarize measured training and complete validation panels for publication."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
from statistics import fmean
import subprocess
from tempfile import NamedTemporaryFile

from panel_common import HERE, MODELS, PANEL_SHA256, atomic_json, load_json, load_panel, sha


FIELDS = (
    "experiment", "stage", "entry", "variant", "objective", "training_seed", "initialization", "post_lock_replication",
    "status", "trained_steps", "main_loop_elapsed_seconds", "supervisor_observed_training_job_seconds",
    "train_seconds", "checkpoint_step", "checkpoint_main_loop_elapsed_seconds", "checkpoint_train_seconds",
    "checkpoint_segment_train_seconds", "segment_train_seconds", "matching_step_available", "validation_z",
    "validation_units", "expected_validation_units",
    "historical_optimizer_steps", "effective_optimizer_steps", "checkpoint_effective_optimizer_steps",
    "historical_wall_to_checkpoint_seconds", "checkpoint_additional_wall_seconds",
    "checkpoint_wall_with_history_seconds", "e_walltime_protocol_sha256",
)

TIMING_BASIS = {
    "main_loop_elapsed_seconds": "Training main entry to the recorded summary or heartbeat, within this stage.",
    "supervisor_observed_training_job_seconds": (
        "Observed launcher lifetime summed over training attempts that have exited. "
        "Includes launcher startup, process teardown, and exit observation on the normal 10-second polling cadence."
    ),
    "train_seconds": "Wall time summed over timed training iterations, including data waits and optimization.",
    "checkpoint_main_loop_elapsed_seconds": "The training main clock recorded at the scored step in this stage.",
    "checkpoint_train_seconds": "From-scratch training-stage time accumulated through the scored checkpoint and its ancestors.",
    "checkpoint_additional_wall_seconds": "The main clock at the scored step after the historical 20k checkpoint.",
    "checkpoint_wall_with_history_seconds": "Recorded historical wall time to 20k plus the scored step's later main clock.",
}

ENTRY_VARIANTS = {
    "train.py": "baseline",
    "differentiable_gather.py": "differentiable_gather",
    "single_logsumexp.py": "single_logsumexp",
    "sync_projector_bn.py": "sync_projector_bn",
    "padding_rebatch.py": "padding_rebatch",
    "joint_lse_stop.py": "joint_lse_stop",
    "momentum_queue_g.py": "momentum_queue",
    "joint_encoder.py": "joint_encoder",
    "further_train.py": "baseline",
    "further_train_a.py": "differentiable_gather",
    "further_train_b.py": "single_logsumexp",
}
FURTHER_ENTRIES = {"further_train.py", "further_train_a.py", "further_train_b.py"}
OBJECTIVE_ENTRIES = {
    "upstream_dcl": ("train.py", "further_train.py"),
    "dcl_differentiable_gather": ("differentiable_gather.py", "further_train_a.py"),
    "dcl_differentiable_gather_single_logsumexp": ("single_logsumexp.py", "further_train_b.py"),
    "dcl_stop_key_single_logsumexp": ("joint_lse_stop.py", None),
    "momentum_queue_dcl": ("momentum_queue_g.py", None),
}


def optional_json(path):
    return load_json(path) if path.is_file() else {}


def time_at_checkpoint(run, summary, step, field="train_seconds"):
    if step == summary.get("step"):
        return summary.get(field)
    path = run / "metrics.jsonl"
    if not path.is_file():
        return None
    seconds = None
    for line in path.read_text().splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if record.get("status") == "training" and record.get("step") == step:
            seconds = record.get(field)
    return seconds


def parent_train_seconds(run):
    elapsed = 0.0
    visited = {run.resolve()}
    continuation = optional_json(run / "run.json").get("continuation")
    while continuation:
        parent = Path(continuation["parent_checkpoint"]).parent.resolve()
        if parent in visited:
            raise ValueError(f"Continuation chain has a cycle at {run.name}.")
        visited.add(parent)
        elapsed += continuation["parent_progress"]["train_seconds"]
        continuation = load_json(parent / "run.json").get("continuation")
    return elapsed


def panel_result(run, expected, panel):
    path = run / "panel/scores-exploration.json"
    if not path.is_file():
        return None
    score = load_json(path)
    rows = score.get("results", [])
    keys = {(row["dataset"], row["target"], row["seed"]) for row in rows}
    units = {(name, target, seed) for name, spec in panel["datasets"].items()
             for target in spec["targets"] for seed in panel["exploration_seeds"]}
    if (score.get("panel_sha256") != PANEL_SHA256 or score.get("phase") != "exploration"
            or score.get("cut") != "validation" or not score.get("complete")
            or score.get("successful_jobs") != expected or len(rows) != expected or keys != units
            or not math.isfinite(score["validation_z"])):
        raise ValueError(f"Invalid completed validation result in {run.name}.")
    smoke = optional_json(run / "panel/smoke/smoke.json")
    if smoke.get("checkpoint_sha256") != score["checkpoint_sha256"] or not smoke.get("complete"):
        raise ValueError(f"Validation checkpoint differs from the extraction receipt in {run.name}.")
    step = smoke["step"]
    pairs = (run / "final.ckpt", run / f"step-{step:05d}.ckpt")
    if not any(path.is_file() and sha(path) == score["checkpoint_sha256"] for path in pairs):
        raise ValueError(f"Validation checkpoint is missing or has changed in {run.name}.")
    return score, step


def public_metrics(score):
    fields = ("dataset", "group", "task", "target", "seed", "split", "score", "z")
    return [{key: row[key] for key in fields} for row in score["results"]]


def mature_control(name, directory, queue):
    checkpoint_sha = MODELS[name][1]
    complete = optional_json(directory / "scores-exploration.json")
    partial = optional_json(directory / "partial-exploration.json")
    score = complete or partial
    result = {"model": name, "status": queue.get("status", "pending"),
              "complete": False, "validation_z": None,
              "validation_units": score.get("successful_jobs"),
              "expected_validation_units": score.get("expected_jobs")}
    if not score:
        return result
    if (score.get("phase") != "exploration" or score.get("cut") != "validation"
            or score.get("panel_sha256") != PANEL_SHA256 or score.get("checkpoint_sha256") != checkpoint_sha):
        raise ValueError(f"Mature control result does not match {name} and the panel.")
    result["units"] = public_metrics(score)
    if complete:
        smoke = load_json(directory / "smoke/smoke.json")
        if (not score["complete"] or score["successful_jobs"] != score["expected_jobs"]
                or smoke["checkpoint_sha256"] != checkpoint_sha or not smoke["complete"]):
            raise ValueError(f"Incomplete mature control score for {name}.")
        result.update(status="validated", complete=True, validation_z=score["validation_z"],
                      validation_by_dataset=score["raw_metric_by_dataset"],
                      validation_z_by_source=score["validation_z_by_source"])
    elif result["status"] == "pending":
        result["status"] = "awaiting_features"
    return result


def training_entry(manifest, definition):
    entry = definition.get("entry") or manifest.get("entry")
    if entry:
        return Path(entry).name
    loss = manifest.get("loss", {})
    scratch, further = OBJECTIVE_ENTRIES.get(loss.get("type"), (None, None))
    if manifest.get("phase") == "matched_further_training":
        return further
    if manifest.get("phase") == "scratch_padding_rebatch":
        return "padding_rebatch.py"
    if (manifest.get("phase") == "scratch_sync_projector_bn"
            or manifest.get("projection_normalization", {}).get("type") == "SyncBatchNorm"):
        return "sync_projector_bn.py"
    if loss.get("encoder_calls_per_batch") == 1:
        return "joint_encoder.py"
    return scratch


def experiment(run, queue, panel):
    expected = sum(len(spec["targets"]) for spec in panel["datasets"].values()) * len(panel["exploration_seeds"])
    summary = optional_json(run / "summary.json")
    heartbeat = optional_json(run / "heartbeat.json")
    evaluation_input = optional_json(run / "panel-input.json")
    manifest = optional_json(run / "run.json")
    definition = queue.get("definition", {})
    initialization = manifest.get("initialization", {})
    entry = training_entry(manifest, definition)
    variant = definition.get("variant") or manifest.get("variant")
    if not variant and entry:
        variant = ENTRY_VARIANTS.get(entry, Path(entry).stem)
    further = manifest.get("phase") == "matched_further_training" or entry in FURTHER_ENTRIES
    historical = summary.get("historical_cost", manifest.get("historical_cost", {})) if further else {}
    historical_steps = historical.get("optimizer_steps", initialization.get("parent_optimizer_step")) if further else None
    historical_seconds = historical.get("wall_to_checkpoint_seconds")
    training_record = summary or heartbeat
    result = {"experiment": run.name, "status": "pending", "trained_steps": None,
              "stage": "further_from_20k" if further else "from_scratch", "entry": entry, "variant": variant,
              "objective": manifest.get("loss", {}).get("type"),
              "training_seed": initialization.get("seed", definition.get("seed")),
              "initialization": initialization.get("type"),
              "post_lock_replication": definition.get("post_lock_replication") is True,
              "main_loop_elapsed_seconds": training_record.get("elapsed_seconds"),
              "batch_reordering": manifest.get("batch_reordering"),
              "padded_nt": training_record.get("padded_nt"),
              "effective_nt": training_record.get("nt"),
              "supervisor_observed_training_job_seconds": queue.get("training_elapsed_seconds") or None,
              "train_seconds": training_record.get("train_seconds"),
              "checkpoint_step": None, "checkpoint_train_seconds": None,
              "checkpoint_main_loop_elapsed_seconds": None,
              "checkpoint_segment_train_seconds": None, "segment_train_seconds": None,
              "matching_step_available": evaluation_input.get("match_step_available"),
              "validation_z": None, "validation_units": None, "expected_validation_units": expected,
              "historical_optimizer_steps": historical_steps, "effective_optimizer_steps": None,
              "checkpoint_effective_optimizer_steps": None,
              "historical_wall_to_checkpoint_seconds": historical_seconds,
              "checkpoint_additional_wall_seconds": None, "checkpoint_wall_with_history_seconds": None}
    if "e_walltime_protocol_sha256" in definition:
        result["e_walltime_protocol_sha256"] = definition["e_walltime_protocol_sha256"]
    if heartbeat.get("step") is not None:
        result["trained_steps"] = heartbeat["step"]
        result["status"] = "training"
    if summary:
        result["trained_steps"] = summary.get("step")
        result["segment_train_seconds"] = summary.get("train_seconds")
        result["status"] = "awaiting_validation" if summary["status"] == "finished" else summary["status"]
    if further:
        effective_steps = summary.get("effective_optimizer_steps")
        if effective_steps is None and historical_steps is not None and result["trained_steps"] is not None:
            effective_steps = historical_steps + result["trained_steps"]
        result["effective_optimizer_steps"] = effective_steps
    if queue.get("status") in {"failed", "blocked"}:
        result["status"] = queue["status"]
    scored = panel_result(run, expected, panel)
    if scored is None:
        return result
    score, step = scored
    segment = time_at_checkpoint(run, summary, step)
    elapsed = time_at_checkpoint(run, summary, step, "elapsed_seconds")
    if further:
        result.update(checkpoint_additional_wall_seconds=elapsed,
                      checkpoint_wall_with_history_seconds=(historical_seconds + elapsed
                                                            if historical_seconds is not None and elapsed is not None else None),
                      checkpoint_effective_optimizer_steps=(historical_steps + step if historical_steps is not None else None))
    result.update(status="validated", checkpoint_step=step, validation_z=score["validation_z"],
                  checkpoint_main_loop_elapsed_seconds=elapsed,
                  checkpoint_train_seconds=(segment + parent_train_seconds(run)
                                            if segment is not None and not further else None),
                  checkpoint_segment_train_seconds=segment,
                  validation_units=expected, validation_by_dataset=score["raw_metric_by_dataset"],
                  validation_z_by_source=score["validation_z_by_source"],
                  validation_z_by_seed=score["validation_z_by_seed"],
                  encoder_sha256=load_json(run / "panel/smoke/smoke.json")["encoder_sha256"])
    result["units"] = public_metrics(score)
    return result


def write_temporary(destination, write):
    with NamedTemporaryFile(mode="w", encoding="utf-8", newline="", dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            write(handle)
            handle.flush()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def write_controls(output, baseline, mature, directory):
    """Export compact paired validation metrics without duplicating probe receipts."""
    if baseline is None or not all(entry["complete"] for entry in mature):
        return
    base, step = baseline
    identifiers = ("dataset", "group", "task", "target", "seed", "split_sha256", "data_sha256")
    shared = ("panel_sha256", "probe_source_sha256", "seeds", "successful_jobs")
    models = []
    csv_rows = []
    for archive in mature:
        name = archive["model"]
        score = load_json(directory / name / "scores-exploration.json")
        if any(base[key] != score[key] for key in shared):
            raise ValueError(f"The mature control does not share the B0 panel protocol: {name}.")
        paired = {}
        for candidate, reference in zip(score["results"], base["results"], strict=True):
            if any(candidate[key] != reference[key] for key in identifiers):
                raise ValueError(f"The mature control does not share the B0 splits: {name}.")
            paired.setdefault(candidate["dataset"], []).append((candidate, reference))
        fields = {"model": name, **{key: score[key] for key in shared},
                  "checkpoint_sha256": score["checkpoint_sha256"],
                  "validation_z": score["validation_z"],
                  "delta_validation_z_vs_b0": score["validation_z"] - base["validation_z"],
                  "iteration_limit_count": sum(row["iteration_limit_count"] for row in score["results"])}
        datasets = []
        metrics = {"classification": "auprc", "multilabel": "micro_auprc", "regression": "pearson_r"}
        for dataset, rows in sorted(paired.items()):
            first = rows[0][0]
            item = {"dataset": dataset, "source": first["group"], "task": first["task"],
                    "metric": metrics[first["task"]], "units": len(rows),
                    "mean_raw": fmean(a["score"] for a, _ in rows),
                    "b0_mean_raw": fmean(b["score"] for _, b in rows),
                    "paired_delta_raw_vs_b0": fmean(a["score"] - b["score"] for a, b in rows),
                    "paired_delta_z_vs_b0": fmean(a["z"] - b["z"] for a, b in rows),
                    "dataset_iteration_limit_count": sum(a["iteration_limit_count"] for a, _ in rows)}
            datasets.append(item)
            csv_rows.append({**fields, "seeds": " ".join(map(str, fields["seeds"])), **item,
                             "b0_checkpoint_sha256": base["checkpoint_sha256"],
                             "b0_checkpoint_step": step, "b0_validation_z": base["validation_z"]})
        models.append({**fields, "validation_z_by_seed": score["validation_z_by_seed"], "datasets": datasets})

    def export_csv(handle):
        writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)

    write_temporary(output / "mature-controls.csv", export_csv)
    atomic_json(output / "mature-controls.json", {
        "cut": "validation", "complete": True,
        "baseline": {"model": "baseline-scratch-s0-v1", "checkpoint_step": step,
                     **{key: base[key] for key in (*shared, "checkpoint_sha256", "validation_z")},
                     "iteration_limit_count": sum(row["iteration_limit_count"] for row in base["results"])},
        "controls": models,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs")
    parser.add_argument("--queue", type=Path, default=HERE.parent / "trials.state.json")
    parser.add_argument("--output", type=Path, default=HERE / "report")
    parser.add_argument("--controls", type=Path, default=HERE / "controls")
    args = parser.parse_args()
    queue = optional_json(args.queue).get("jobs", {})
    ordinary = {name for name, state in queue.items() if not state.get("definition", {}).get("archive")}
    names = ordinary | {path.parent.name for path in args.runs.glob("*/run.json")}
    archived = {state["definition"]["archive"]: state for state in queue.values()
                if state.get("definition", {}).get("archive")}
    panel = load_panel()
    rows = [experiment(args.runs / name, queue.get(name, {}), panel) for name in sorted(names)]
    args.output.mkdir(parents=True, exist_ok=True)

    def write_csv(handle):
        writer = csv.DictWriter(handle, fieldnames=FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    write_temporary(args.output / "experiments.csv", write_csv)
    measured = any(r["status"] == "validated" for r in rows)
    status = args.output / "status.json"
    mature = [mature_control(name, args.controls / name, archived.get(name, {})) for name in MODELS]
    atomic_json(status, {
        "status": "measured" if measured else "pending",
        "panel": panel["name"], "panel_sha256": PANEL_SHA256, "experiments": rows,
        "mature_controls": mature, "timing_basis": TIMING_BASIS,
    })
    if all(entry["complete"] for entry in mature):
        baseline = panel_result(args.runs / "baseline-scratch-s0-v1", mature[0]["expected_validation_units"], panel)
        write_controls(args.output, baseline, mature, args.controls)
    if measured:
        subprocess.run(
            [str(HERE / ".plot-env/bin/python"), "-B", str(HERE / "plot_performance.py"), str(status)],
            env={**os.environ, "MPLCONFIGDIR": str(HERE / ".plot-cache")}, check=True,
        )


if __name__ == "__main__":
    main()
