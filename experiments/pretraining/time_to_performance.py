"""Report checkpoint-observed time to fixed Orthrus validation thresholds."""

import argparse
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import fmean
import sys
from tempfile import NamedTemporaryFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from adaptive_evidence import METHOD_ENTRY, audit_stage, audited_score, factorial_differences, file_sha, json_receipt, paired_difference, require, stage_id
from export_public_status import encoded
import e_walltime

ARCHIVE_SCORE_SHA = "b2a701f91d7e6ad787f0b4b71eda048a4b2ea9be498a37ef07c860347e2b94c2"
SEEDS = (0, 1)
FIXED_SECONDS = (1800, 3600, 5400)


def stages_in(directory, plan, panel, state):
    matched, off_grid, rejected = {}, {}, {}
    for job in plan["jobs"]:
        name = job["id"]
        job_state = state["jobs"].get(name, {})
        if job.get("entry") not in METHOD_ENTRY.values() or job.get("seed") not in SEEDS or job_state.get("status") != "complete":
            continue
        try:
            item = audit_stage(directory, plan, panel, job, job_state, matched, allow_nonmatching=True)
            (matched if item.matched else off_grid)[name] = item
        except (OSError, ValueError, KeyError, RuntimeError, TypeError, EOFError) as exc:
            rejected[name] = str(exc)
    return matched, off_grid, rejected


def supervision_seconds(directory):
    log = directory / "supervisor.log"
    if not log.is_file():
        return {}
    started = {}
    first_train = {}
    by_job = defaultdict(lambda: defaultdict(list))
    for line in log.read_text().splitlines():
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            continue
        if item.get("event") not in ("process_started", "training_adopted", "process_exited"):
            continue
        job = item["job"]
        phase = item.get("stage", "training")
        clock = datetime.fromisoformat(item["time_utc"]).timestamp()
        key = job, phase, item["pid"]
        if item["event"] == "process_exited":
            if key in started:
                by_job[job][phase].append((max(0, clock - started.pop(key)), item.get("exit_code")))
        else:
            started[key] = clock
            if phase == "training":
                first_train.setdefault(job, clock)
    admission = directory / "adaptive-decisions.jsonl"
    waits = {}
    if admission.is_file():
        for line in admission.read_text().splitlines():
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if item.get("status") != "committed":
                continue
            clock = datetime.fromisoformat(item["time_utc"]).timestamp()
            for job in item.get("jobs", []):
                name = job["id"]
                if name in first_train and first_train[name] >= clock:
                    waits[name] = first_train[name] - clock
    return {job: {**phases, "queue_wait_seconds": waits.get(job)} for job, phases in by_job.items()}


def timeline(directory, stage, matched, wall):
    chain = [stage]
    while chain[-1].job.get("parent"):
        chain.append(matched[chain[-1].job["parent"]])
    chain.reverse()
    receipts = [item.receipt() for item in chain]
    main_times = [item.stage_seconds for item in chain]
    train_times = [item.train_seconds for item in chain]
    job = stage.job["id"]
    evaluation = directory / "runs" / job / "panel"
    score, score_hash = json_receipt(evaluation / "scores-exploration.json")
    require(score_hash == stage.score_sha, "Validation result changed after the timing audit.")
    probes = list((evaluation / "features").glob("*.json"))
    smoke = evaluation / "smoke" / "smoke.json"
    extraction = (max(p.stat().st_mtime for p in probes) - smoke.stat().st_mtime) if probes and smoke.is_file() else None
    observed = wall.get(job, {})
    retries = sum(duration for phase in ("training", "evaluation") for duration, code in observed.get(phase, [])
                  if code not in (0, None))
    return {
        **stage.receipt(), "on_preregistered_grid": stage.matched,
        "cumulative_training_wall_seconds": sum(main_times) if None not in main_times else None,
        "cumulative_training_loop_seconds": sum(train_times) if None not in train_times else None,
        "gate_eval_job_wall_seconds": sum(value[0] for value in observed["evaluation"]) if "evaluation" in observed else None,
        "feature_extraction_wall_after_smoke_seconds": extraction if extraction is not None and extraction >= 0 else None,
        "cpu_validation_probe_seconds": score.get("seconds"),
        "recorded_queue_wait_seconds": observed.get("queue_wait_seconds"),
        "recorded_failed_attempt_wall_seconds": retries if observed else None,
        "stage_elapsed_seconds": stage.stage_seconds, "ancestry": receipts,
        **({"e_walltime_diagnostic": True} if e_walltime.is_diagnostic(stage.job) else {}),
    }


def eligible_points(points):
    return [point for point in points if not point.get("e_walltime_diagnostic")
            or e_walltime.admissible_extra_point(point)]


def reach(points, threshold):
    if threshold is None:
        return {"status": "threshold_unavailable"}
    observed = sorted(eligible_points(points), key=lambda point: point["step"])
    first = next((point for point in observed if point["validation_z"] >= threshold), None)
    if first is None:
        return {"status": "not_observed", "last": observed[-1] if observed else None}
    previous = [point["step"] for point in observed if point["step"] <= first["step"]]
    expected = [step for step in range(900, min(19_800, first["step"]) + 1, 900)]
    if first["step"] == 20_000:
        expected.append(20_000)
    return {"status": "observed", "hit": first, "missing_earlier_checkpoint_steps": sorted(set(expected) - set(previous)),
            "later_observed_below": any(row["step"] > first["step"] and row["validation_z"] < threshold for row in observed)}


def comparable_difference(candidate, baseline):
    x = candidate.get("hit", {}).get("cumulative_training_wall_seconds")
    y = baseline.get("hit", {}).get("cumulative_training_wall_seconds")
    return {"b0_minus_method_seconds": y - x, "method_over_b0_time_ratio": x / y} if x is not None and y else None


def within(points, seconds):
    if seconds is None:
        return None
    allowed = [point for point in eligible_points(points) if point["cumulative_training_wall_seconds"] is not None
               and point["cumulative_training_wall_seconds"] <= seconds]
    if not allowed:
        return None
    latest = max(allowed, key=lambda point: (point["step"], point["on_preregistered_grid"]))
    return {**latest, "unused_training_wall_seconds": seconds - latest["cumulative_training_wall_seconds"]}


def paired_mean(points):
    by_seed = {seed: {row["step"]: row for row in eligible_points(points[seed]) if row["on_preregistered_grid"]}
               for seed in SEEDS}
    together = []
    for step in sorted(by_seed[0].keys() & by_seed[1].keys()):
        both = [by_seed[seed][step] for seed in SEEDS]
        score = [point["validation_z"] for point in both]
        times = [point["cumulative_training_wall_seconds"] for point in both]
        together.append({
            "step": step, "validation_z": fmean(score), "validation_seed_range": [min(score), max(score)],
            "cumulative_training_wall_seconds": fmean(times) if None not in times else None,
            "training_seed_seconds_range": [min(times), max(times)] if None not in times else None,
            "seed_score_sha256": {str(seed): point["score_sha256"] for seed, point in zip(SEEDS, both, strict=True)},
        })
    return together


def summarize_curves(curves, b0, reference_mean, fixed):
    results = {}
    hits = {}
    means = {}
    budgets = {}
    for method, by_seed in curves.items():
        hits[method] = {}
        budgets[method] = {}
        for seed, series in by_seed.items():
            series.sort(key=lambda point: point["step"])
            prespecified = [point for point in series if point["on_preregistered_grid"]]
            score = b0[seed]["validation_z"] if b0[seed] else None
            hits[method][seed] = {"local_20k": reach(prespecified, fixed), "b0_2700": reach(prespecified, score)}
            limits = {str(n): n for n in FIXED_SECONDS}
            limits["b0_2700_actual"] = b0[seed]["cumulative_training_wall_seconds"] if b0[seed] else None
            budgets[method][seed] = {key: {"budget_seconds": value, "point": within(series, value)}
                                     for key, value in limits.items()}
        curve = paired_mean(by_seed)
        means[method] = {"curve": curve, "local_20k": reach(curve, fixed), "b0_2700": reach(curve, reference_mean)}

    for method in curves:
        for seed in SEEDS:
            for threshold, result in hits[method][seed].items():
                result["time_comparison"] = comparable_difference(result, hits["B0"][seed][threshold])
            for key, result in budgets[method][seed].items():
                control = budgets["B0"][seed][key]["point"]
                point = result["point"]
                result["validation_z_delta_vs_b0"] = point["validation_z"] - control["validation_z"] if point and control else None
        for threshold in ("local_20k", "b0_2700"):
            means[method][threshold]["time_comparison"] = comparable_difference(means[method][threshold], means["B0"][threshold])
            means[method][threshold]["both_seeds_observed"] = all(
                hits[method][seed][threshold]["status"] == "observed" for seed in SEEDS)
        budget_differences = {}
        for key in budgets[method][0]:
            values = [budgets[method][seed][key]["validation_z_delta_vs_b0"] for seed in SEEDS]
            budget_differences[key] = fmean(values) if None not in values else None
        results[method] = {
            "observed_series": curves[method], "thresholds_by_training_seed": hits[method], "paired_mean": means[method],
            "same_time_budgets_by_training_seed": budgets[method],
            "same_time_paired_mean_delta_vs_b0": budget_differences,
        }
    return results


def e_supplement(extras, curves, b0, reference_mean, fixed):
    if not any(extras.values()):
        return None
    points = {}
    excluded = {}
    for seed in SEEDS:
        anchors = [point for point in curves["E"][seed] if point["step"] <= 2700]
        points[seed] = anchors + eligible_points(extras[seed])
        excluded[seed] = [
            {**point, "exclusion_reason": "missing_clock" if point["cumulative_training_wall_seconds"] is None
             else "over_5400_seconds"}
            for point in extras[seed] if not e_walltime.admissible_extra_point(point)
        ]
    comparisons = summarize_curves({"B0": curves["B0"], "E": points}, b0, reference_mean, fixed)["E"]
    timing = comparisons["thresholds_by_training_seed"]
    return {"protocol_sha256": e_walltime.PROTOCOL_SHA, "maximum_extension_wall_seconds": e_walltime.LIMIT,
            "excluded_diagnostic_points": excluded, "comparisons": comparisons,
            "earlier_observed_than_b0_by_training_seed": {
                seed: value["b0_2700"]["time_comparison"]["b0_minus_method_seconds"] > 0
                if value["b0_2700"]["time_comparison"] is not None else None for seed, value in timing.items()
            }}


def analyze(directory, plan_path):
    plan = json_receipt(plan_path)
    state = json_receipt(plan_path.with_suffix(".state.json"))
    panel_path = directory / "evaluation" / "panel.json"
    panel, panel_hash = json_receipt(panel_path)
    require(panel_hash == plan[0]["panel_sha256"]
            and file_sha(directory / "evaluation/validation_probe.py") == plan[0]["probe_source_sha256"],
            "A time-to-performance curve requires the locked exploration protocol.")
    archive_path = directory / "evaluation" / "controls" / "local-20000" / "scores-exploration.json"
    archive, archive_hash = json_receipt(archive_path)
    require(archive_hash == ARCHIVE_SCORE_SHA, "The fixed archive validation target changed.")
    fixed, _ = audited_score(plan[0], panel, archive, archive["checkpoint_sha256"])
    require(abs(fixed - 1.1647386409321967) <= 1e-10, "Archive validation target differs from its pre-registration.")
    matched, off_grid, rejected = stages_in(directory, plan[0], panel, state[0])
    wall = supervision_seconds(directory)
    curves = {method: {seed: [] for seed in SEEDS} for method in METHOD_ENTRY}
    extras = {seed: [] for seed in SEEDS}
    regular_e = any(row["kind"] == "paired_curve" and row["method"] == "E" for row in plan[0].get("adaptive_admissions", []))
    for stage in (*matched.values(), *off_grid.values()):
        method = next(name for name, entry in METHOD_ENTRY.items() if entry == stage.job["entry"])
        seed = stage.job["seed"]
        point = timeline(directory, stage, matched, wall)
        if e_walltime.is_diagnostic(stage.job):
            extras[seed].append(point)
            control = matched.get(stage_id("B0", seed, point["step"]))
            if not regular_e or not stage.matched or control is None:
                continue
            try:
                paired_difference(control, stage)
            except ValueError:
                continue
            point = {key: value for key, value in point.items() if key != "e_walltime_diagnostic"}
            point["regular_paired_reuse"] = True
        curves[method][seed].append(point)
    b0 = {seed: next((point for point in curves["B0"][seed] if point["step"] == 2700
                     and point["on_preregistered_grid"]), None) for seed in SEEDS}
    thresholds = {
        "local_20k": {"validation_z": fixed, "score_sha256": archive_hash, "checkpoint_sha256": archive["checkpoint_sha256"]},
        "b0_2700_by_training_seed": b0,
    }
    reference_mean = fmean(point["validation_z"] for point in b0.values()) if all(b0.values()) else None
    thresholds["b0_2700_paired_mean"] = reference_mean
    results = summarize_curves(curves, b0, reference_mean, fixed)
    supplement = e_supplement(extras, curves, b0, reference_mean, fixed)
    return {
        "status": "measured" if matched else "waiting_for_validated_checkpoints",
        "plan_sha256": plan[1], "state_sha256": state[1], "panel_sha256": panel_hash,
        "methodology": "First observed qualifying checkpoint, without interpolation. Use checkpoint progress clocks along the actual parent chain.",
        "thresholds": thresholds, "methods": results, "rejected_results": rejected,
        **({"e_walltime_diagnostic": supplement} if supplement else {}),
        "dcl_factorial": factorial_differences(matched),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=HERE.parent)
    parser.add_argument("--out", type=Path, default=HERE / "report" / "time-to-performance.json")
    parser.add_argument("--public-out", type=Path, help="Also export the report with workspace-relative checkpoint paths.")
    args = parser.parse_args()
    if args.public_out and args.public_out.resolve() == args.out.resolve():
        parser.error("Use different paths for the native and public reports.")
    directory = args.directory.resolve()
    result = analyze(directory, directory / "trials.json")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as draft:
        temporary = Path(draft.name)
        try:
            json.dump(result, draft, indent=2, allow_nan=False)
            draft.write("\n")
            draft.flush()
            temporary.replace(args.out)
        finally:
            temporary.unlink(missing_ok=True)
    print(json.dumps({"status": result["status"], "methods": list(result["methods"]),
                      "rejected": len(result["rejected_results"]), "path": str(args.out)}))
    if args.public_out:
        from panel_common import atomic_json

        exported = public_report(result, directory)
        encoded(exported)
        atomic_json(args.public_out, exported)


def public_report(report, directory):
    runs = (directory / "runs").resolve()

    def relative(value):
        if isinstance(value, dict):
            result = {}
            for key, item in value.items():
                if key == "checkpoint":
                    path = Path(item)
                    require(path.is_absolute() and path.is_relative_to(runs),
                            "A public checkpoint must belong to the pretraining workspace.")
                    result[key] = (Path("runs") / path.relative_to(runs)).as_posix()
                else:
                    result[key] = relative(item)
            return result
        if isinstance(value, list):
            return [relative(item) for item in value]
        return value

    return {**relative(report), "paths_relative_to": "Pretraining workspace root (containing trials.json and runs/)."}


if __name__ == "__main__":
    main()
