"""Render completed two-seed exploration validation pairs from audited checkpoint reports."""

import argparse
from collections import defaultdict
import csv
from functools import cache
from hashlib import sha1, sha256
import json
from math import atanh, isclose, isfinite
from pathlib import Path
import re
from statistics import fmean

from panel_common import HERE, PANEL_SHA256, atomic_json, load_panel, sha
from plot_performance import plt
from plot_training_diagnostics import save_figure
from report import write_temporary


PRETRAINING = HERE.parent
REPORT = HERE / "report"
NAME = "paired-training-performance"
SOURCE = Path(__file__).resolve()
TRAIN_SEEDS = ("0", "1")
SPLIT_SEEDS = [2541, 2547, 413]
PAIR_FIELDS = (
    "task", "group", "split", "data_sha256", "split_sha256", "n_train", "n_validation",
    "reference_validation_mean", "reference_validation_std", "reference_validation_models",
)
HASH = re.compile(r"[0-9a-f]{64}")
SCRATCH = re.compile(r"(?P<stem>[a-z][a-z0-9-]*)-scratch-s(?P<seed>[01])-v1(?:-to-(?P<step>[0-9]+))?")
COLORS = ("#334155", "#0e766e", "#a74127", "#5f529a", "#956513", "#2b6094", "#815874")
MARKERS = ("o", "s", "D", "^", "v", "P", "X")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(x, y):
    return isclose(x, y, abs_tol=1e-11, rel_tol=0)


def json_receipt(path):
    data = path.read_bytes()
    return json.loads(data), sha256(data).hexdigest()


def artifact(data):
    header = f"blob {len(data)}\0".encode("ascii")
    return {"sha256": sha256(data).hexdigest(), "git_blob_sha1": sha1(header + data).hexdigest(),
            "bytes": len(data)}


def local_path(path):
    path = Path(path)
    if path.is_absolute():
        path = path.relative_to(PRETRAINING)
    require(path.parts and path.parts[0] == "runs" and ".." not in path.parts,
            f"Checkpoint path lies outside the audited runs tree: {path}")
    return path.as_posix()


def on_grid(step):
    return type(step) is int and (step == 20_000 or 900 <= step <= 19_800 and step % 900 == 0)


def matched_series(observed, seed):
    data = {}
    for point in observed.get(seed, []):
        step = point["step"]
        if point["on_preregistered_grid"] is not True or not on_grid(step):
            continue
        job = SCRATCH.fullmatch(point["job"])
        if not job:
            continue
        require(job["seed"] == seed and point["seed"] == int(seed)
                and int(job["step"] or "900") == step and step not in data,
                f"Wrong or duplicate scratch run for seed {seed}, step {step}.")
        data[step] = point
    return data


def public_point(native):
    return {
        **native,
        "checkpoint": local_path(native["checkpoint"]),
        "ancestry": [{**source, "checkpoint": local_path(source["checkpoint"])}
                     for source in native["ancestry"]],
    }


def aggregate(rows):
    by_dataset = defaultdict(list)
    for (dataset, _, seed), row in rows.items():
        by_dataset[seed, row["group"], dataset].append(row["z"])
    by_source = defaultdict(list)
    for (seed, source, _), values in by_dataset.items():
        by_source[seed, source].append(fmean(values))
    by_seed = defaultdict(list)
    for (seed, _), values in by_source.items():
        by_seed[seed].append(fmean(values))
    return fmean(fmean(values) for values in by_seed.values())


def matched_rows(left, right):
    return all(all(row[field] == right[key][field] for field in PAIR_FIELDS) for key, row in left.items())


def audit_score(point, score, panel, expected, probe_sha):
    require(
        score["complete"] is True and score["cut"] == "validation" and score["phase"] == "exploration"
        and score["probe"] == "fast_fixed_c_ridgecv" and score["seeds"] == SPLIT_SEEDS
        and score["checkpoint_sha256"] == point["checkpoint_sha256"]
        and score["panel_sha256"] == PANEL_SHA256 and score["probe_source_sha256"] == probe_sha
        and score["expected_jobs"] == score["successful_jobs"] == len(score["results"]) == 144
        and not score["datasets_without_features"],
        f"Incomplete or changed exploration receipt for {point['job']}.",
    )
    rows = {(row["dataset"], row["target"], row["seed"]): row for row in score["results"]}
    require(rows.keys() == expected, f"Validation key coverage differs for {point['job']}.")
    for key, row in rows.items():
        spec = panel["datasets"][key[0]]
        require(all(row[field] == spec[field] for field in ("task", "group", "split", "data_sha256"))
                and all(row[field] == score[field] for field in
                        ("cut", "phase", "probe", "panel_sha256", "probe_source_sha256", "checkpoint_sha256"))
                and all(HASH.fullmatch(row[field]) for field in ("feature_sha256", "split_sha256"))
                and row["n_train"] > 0 and row["n_validation"] > 0 and row["unevaluable"] is None,
                f"Row identity differs for {point['job']}/{key}.")
        value, mean, std, z = (row[field] for field in
                               ("score", "reference_validation_mean", "reference_validation_std", "z"))
        require(all(map(isfinite, (value, mean, std, z))) and std > 0,
                f"Nonfinite score for {point['job']}/{key}.")
        value = atanh(value) if row["task"] == "regression" else value
        require(near(z, (value - mean) / std), f"Validation z differs for {point['job']}/{key}.")
    require(near(aggregate(rows), score["validation_z"]) and near(score["validation_z"], point["validation_z"]),
            f"Validation mean differs for {point['job']}.")
    return rows


def audit_stage(point, seed, stem, previous, panel, expected, probe_sha):
    job = SCRATCH.fullmatch(point["job"])
    step = point["step"]
    checkpoint = local_path(point["checkpoint"])
    directory = Path("runs") / point["job"]
    require(job and job["seed"] == seed and job["stem"] == stem and int(job["step"] or "900") == step
            and point["seed"] == int(seed) and on_grid(step)
            and Path(checkpoint) in (directory / "final.ckpt", directory / f"step-{step:05d}.ckpt")
            and HASH.fullmatch(point["encoder_sha256"]) and HASH.fullmatch(point["checkpoint_sha256"])
            and isfinite(point["step_wall_seconds"]) and point["step_wall_seconds"] > 0,
            f"Invalid scratch lineage stage for {point['job']}.")

    input_path = directory / "panel-input.json"
    native, input_sha = json_receipt(PRETRAINING / input_path)
    require(native["match_step_available"] is True and native["step"] == step and native["archive"] is None
            and native["panel_sha256"] == PANEL_SHA256 and native["probe_source_sha256"] == probe_sha
            and native["checkpoint_sha256"] == point["checkpoint_sha256"]
            and local_path(native["checkpoint"]) == checkpoint, f"Unmatched panel input for {point['job']}.")

    run_path = directory / "run.json"
    run, run_sha = json_receipt(PRETRAINING / run_path)
    require(run["initialization"] == {"type": "from_scratch", "seed": int(seed)},
            f"Non-scratch initialization for {point['job']}.")
    continuation = run.get("continuation")
    if previous is None:
        require(step == 900 and continuation is None, f"Invalid scratch root for {point['job']}.")
    else:
        require(continuation and continuation["start_step"] == previous["step"]
                and continuation["parent_progress"]["step"] == previous["step"]
                and near(continuation["parent_progress"]["elapsed_seconds"], previous["stage_clock_seconds"])
                and continuation["parent_checkpoint_sha256"] == previous["checkpoint_sha256"]
                and continuation["parent_encoder_sha256"] == previous["encoder_sha256"]
                and local_path(continuation["parent_checkpoint"]) == previous["checkpoint"],
                f"Actual parent chain differs for {point['job']}.")

    score_path = directory / "panel/scores-exploration.json"
    score, score_sha = json_receipt(PRETRAINING / score_path)
    require(score_sha == point["score_sha256"], f"Evaluation receipt changed for {point['job']}.")
    rows = audit_score(point, score, panel, expected, probe_sha)
    provenance = {
        "job": point["job"], "step": step, "stage_clock_seconds": point["step_wall_seconds"],
        "checkpoint": checkpoint, "checkpoint_sha256": point["checkpoint_sha256"],
        "encoder_sha256": point["encoder_sha256"], "score": score_path.as_posix(), "score_sha256": score_sha,
        "panel_input": input_path.as_posix(), "panel_input_sha256": input_sha,
        "run_manifest": run_path.as_posix(), "run_manifest_sha256": run_sha,
    }
    return provenance, rows


def build(public_path, native_path):
    public, public_sha = json_receipt(public_path)
    native, native_sha = json_receipt(native_path)
    require(public["status"] == native["status"] == "measured"
            and public["panel_sha256"] == native["panel_sha256"] == PANEL_SHA256
            and all(public[key] == native[key] and HASH.fullmatch(public[key])
                    for key in ("plan_sha256", "state_sha256"))
            and public["methods"].keys() == native["methods"].keys() and "B0" in public["methods"],
            "Public and native time-to-performance snapshots differ.")
    panel = load_panel()
    require(panel["exploration_seeds"] == SPLIT_SEEDS, "Unexpected exploration split seeds.")
    panel_lock, panel_lock_sha = json_receipt(HERE / "panel-lock.json")
    probe_sha = panel_lock["probe_sha256"]
    require(sha(HERE / "validation_probe.py") == probe_sha, "The fixed validation probe source changed.")
    expected = {(dataset, target, seed) for dataset, spec in panel["datasets"].items()
                for target in spec["targets"] for seed in SPLIT_SEEDS}
    require(len(expected) == 144, "Unexpected panel size.")

    @cache
    def validated(method, seed, step):
        point = by_method[method][seed][step]
        original = by_native[method][seed][step]
        require(point == public_point(original), f"Public checkpoint evidence differs for {point['job']}.")
        stem = SCRATCH.fullmatch(point["job"])["stem"]
        chain, rows = [], {}
        for source in point["ancestry"]:
            require((not chain or chain[-1]["step"] < source["step"]) and source["step"] <= step,
                    f"Unordered checkpoint chain for {point['job']}.")
            identity, rows = audit_stage(source, seed, stem, chain[-1] if chain else None, panel, expected, probe_sha)
            chain.append(identity)
        require(chain and all(point[key] == point["ancestry"][-1][key] for key in point["ancestry"][-1])
                and near(sum(stage["stage_clock_seconds"] for stage in chain),
                         point["cumulative_training_wall_seconds"]),
                f"Checkpoint clock differs from the sum of observed stage clocks for {point['job']}.")
        return {
            "score": point["validation_z"],
            "cumulative_training_wall_seconds": point["cumulative_training_wall_seconds"],
            "ancestry": chain,
        }, rows, stem

    by_method = {method: {seed: matched_series(result["observed_series"], seed) for seed in TRAIN_SEEDS}
                 for method, result in public["methods"].items()}
    by_native = {method: {seed: matched_series(result["observed_series"], seed) for seed in TRAIN_SEEDS}
                 for method, result in native["methods"].items()}
    require(all(by_method[method][seed].keys() == by_native[method][seed].keys()
                for method in by_method for seed in TRAIN_SEEDS), "Native and public matched step coverage differs.")
    baseline_steps = by_method["B0"]["0"].keys() & by_method["B0"]["1"].keys()
    points = []
    for method, by_seed in by_method.items():
        for step in sorted(by_seed["0"].keys() & by_seed["1"].keys() & baseline_steps):
            replicas = {}
            stems = set()
            _, first_seed_rows, _ = validated(method, "0", step)
            for seed in TRAIN_SEEDS:
                current, rows, stem = validated(method, seed, step)
                baseline, baseline_rows, _ = validated("B0", seed, step)
                stems.add(stem)
                require(matched_rows(rows, baseline_rows),
                        f"{method} versus B0 has unmatched validation input at step {step}, seed {seed}.")
                require(matched_rows(rows, first_seed_rows),
                        f"{method} has unmatched validation input between training seeds at step {step}.")
                replicas[seed] = {
                    **current, "validation_z_delta_vs_b0": current["score"] - baseline["score"],
                    "matched_b0": baseline,
                }
            require(len(stems) == 1, f"Method {method} differs between training seeds at {step}.")
            scores = [replicas[seed]["score"] for seed in TRAIN_SEEDS]
            deltas = [replicas[seed]["validation_z_delta_vs_b0"] for seed in TRAIN_SEEDS]
            times = [replicas[seed]["cumulative_training_wall_seconds"] for seed in TRAIN_SEEDS]
            points.append({
                "method": method, "step": step, "replicas": replicas,
                "validation_z_mean": fmean(scores), "validation_z_range": [min(scores), max(scores)],
                "validation_z_delta_vs_b0_mean": fmean(deltas), "validation_z_delta_vs_b0_range": [min(deltas), max(deltas)],
                "cumulative_training_wall_seconds_mean": fmean(times),
                "cumulative_training_wall_seconds_range": [min(times), max(times)],
                "cumulative_training_wall_seconds_total": sum(times),
            })
    require(points, "No complete paired checkpoints are present in the time-to-performance snapshots.")
    return {
        "status": "measured", "cut": "validation", "phase": "exploration", "probe": "fast_fixed_c_ridgecv",
        "training_seeds": [int(seed) for seed in TRAIN_SEEDS], "split_seeds": SPLIT_SEEDS, "score_rows_per_replica": 144,
        "point_rule": "Observed scratch grid checkpoints with two complete training seeds and two step- and seed-matched B0 receipts.",
        "range_rule": "Minimum and maximum of the two training seeds, or of their matched deltas. No confidence intervals.",
        "wall_rule": "Sum checkpoint-progress elapsed_seconds along the observed parent chain. The chart uses the per-replica mean of these cumulative main-training clocks.",
        "panel_sha256": PANEL_SHA256, "panel_lock_sha256": panel_lock_sha, "probe_source_sha256": probe_sha,
        "plan_sha256": public["plan_sha256"], "state_sha256": public["state_sha256"],
        "report_source_sha256": sha(SOURCE),
        "inputs": {"public_time_to_performance_sha256": public_sha, "native_time_to_performance_sha256": native_sha},
        "points": points,
    }


def csv_rows(record):
    for point in record["points"]:
        row = {field: value for field, value in point.items() if field != "replicas" and not field.endswith("_range")}
        for field, value in point.items():
            if field.endswith("_range"):
                row.update({field[:-6] + "_min": value[0], field[:-6] + "_max": value[1]})
        for seed, replica in point["replicas"].items():
            for role, item in (("method", replica), ("b0", replica["matched_b0"])):
                current = item["ancestry"][-1]
                for key in ("job", "score_sha256", "checkpoint_sha256", "encoder_sha256", "panel_input_sha256"):
                    row[f"{role}_s{seed}_{key}"] = current[key]
                row[f"{role}_s{seed}_validation_z"] = item["score"]
                row[f"{role}_s{seed}_cumulative_training_wall_seconds"] = item["cumulative_training_wall_seconds"]
            row[f"s{seed}_validation_z_delta_vs_b0"] = replica["validation_z_delta_vs_b0"]
        row.update(record["inputs"])
        row["report_source_sha256"] = record["report_source_sha256"]
        yield row


def write_csv(path, record):
    rows = list(csv_rows(record))

    def export(handle):
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    write_temporary(path, export)


def figure(record, output):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.7))
    fig.suptitle("Orthrus paired training performance", x=.08, y=.955, ha="left", fontsize=17, weight="bold")
    fig.text(.08, .875, "Fast probe (fixed classification C = 1)  ·  exploration validation  ·  "
             "2 training seeds × 3 splits", color="#475569", fontsize=10)
    points = record["points"]
    methods = list(dict.fromkeys(p["method"] for p in points))
    for index, method in enumerate(methods):
        style = {
            "color": COLORS[index % len(COLORS)], "fmt": MARKERS[index % len(MARKERS)],
            "linestyle": "none", "markersize": 6.5, "capsize": 3.8, "elinewidth": 1.4,
            "markeredgecolor": "#ffffff", "markeredgewidth": .55,
        }
        estimates = [point for point in points if point["method"] == method]
        for axis, x, mean_field, range_field in (
            (axes[0], [p["cumulative_training_wall_seconds_mean"] / 60 for p in estimates],
             "validation_z_mean", "validation_z_range"),
            (axes[1], [p["step"] for p in estimates], "validation_z_delta_vs_b0_mean",
             "validation_z_delta_vs_b0_range"),
        ):
            means = [p[mean_field] for p in estimates]
            lower = [m - p[range_field][0] for m, p in zip(means, estimates, strict=True)]
            upper = [p[range_field][1] - m for m, p in zip(means, estimates, strict=True)]
            axis.errorbar(x, means, yerr=[lower, upper], label=method, **style)

    axes[0].set_title("Validation score by training time", loc="left", fontsize=11, weight="bold")
    axes[0].set_xlabel("Mean cumulative training time per replica (min)")
    axes[0].set_ylabel("Mean validation z")
    axes[1].set_title("Matched difference versus B0", loc="left", fontsize=11, weight="bold")
    axes[1].set_xlabel("Optimizer step")
    axes[1].set_ylabel("Mean paired validation z difference")
    steps = sorted({p["step"] for p in points})
    stride = max(1, (len(steps) + 6) // 7)
    ticks = steps[::stride]
    if ticks[-1] != steps[-1]:
        if len(ticks) > 1 and steps[-1] - ticks[-1] < ticks[-1] - ticks[-2]:
            ticks.pop()
        ticks.append(steps[-1])
    axes[1].set_xticks(ticks, [f"{step:,}" for step in ticks])
    axes[1].axhline(0, color="#64748b", ls="--", linewidth=1, zorder=1)
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(color="#e2e8f0", linewidth=.8)
        axis.spines[["right", "top"]].set_visible(False)
        axis.spines[["left", "bottom"]].set_color("#94a3b8")
        axis.margins(x=.13, y=.18)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .085),
               ncol=min(len(methods), 7), frameon=False)
    fig.text(.5, .055, "Bars span the two seed values (min–max). Only observed matched checkpoints are shown.",
             ha="center", fontsize=9.4, color="#475569")
    fig.subplots_adjust(left=.085, right=.96, top=.775, bottom=.245, wspace=.30)
    with plt.rc_context({"svg.hashsalt": NAME}):
        save_figure(fig, output, NAME)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", type=Path, default=REPORT / "public-time-to-performance.json")
    parser.add_argument("--native", type=Path, default=REPORT / "time-to-performance.json")
    parser.add_argument("--output", type=Path, default=REPORT)
    args = parser.parse_args()
    record = build(args.public, args.native)
    args.output.mkdir(parents=True, exist_ok=True)
    out_json = args.output / f"{NAME}.json"
    out_csv = args.output / f"{NAME}.csv"
    atomic_json(out_json, record)
    write_csv(out_csv, record)
    figure(record, args.output)
    artifacts = [out_json, out_csv, args.output / f"{NAME}.svg", args.output / f"{NAME}.png"]
    manifest = {
        "files": {path.name: artifact(path.read_bytes()) for path in artifacts},
        "source": {"file": SOURCE.relative_to(PRETRAINING).as_posix(), **artifact(SOURCE.read_bytes())},
        "input_sha256": record["inputs"],
        "completed_points": len(record["points"]),
    }
    atomic_json(args.output / f"{NAME}-manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
