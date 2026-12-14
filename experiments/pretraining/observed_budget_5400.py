"""Audit the highest actually scored checkpoint per training seed within 5,400 seconds."""

import argparse
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import fmean
import sys


ROOT = Path("work/autoresearch/pretraining").resolve()
BUDGET_SECONDS = 5400
METHODS = ("B0", "A", "B", "D", "E", "F", "G")
SEEDS = (0, 1)
CONTRASTS = ("B0", "A")
TTP = "evaluation/report/public-time-to-performance.json"
PROBE = "fast_fixed_c_ridgecv"
sys.path.insert(0, str(ROOT))

from adaptive_evidence import (  # noqa: E402
    METHOD_ENTRY, PAIRING_FIELDS, aggregate, audited_score, checkpoint_receipt,
    file_sha, require, stage_id,
)


def read(path):
    return json.loads(path.read_bytes())


def grouped_scores(rows):
    strata = ("seed", "group")
    groups = {
        field: {str(label): aggregate({key: row for key, row in rows.items() if row[field] == label})
                for label in sorted({row[field] for row in rows.values()})}
        for field in strata
    }
    require(len(groups["seed"]) == 3 and len(groups["group"]) == 9,
            "Expected three exploration splits and nine score sources.")
    return {"validation_z": aggregate(rows), "by_exploration_split_z": groups["seed"],
            "by_source_z": groups["group"]}


def mean_scores(scores):
    return {
        "validation_z": fmean(item["validation_z"] for item in scores),
        **{field: {key: fmean(item[field][key] for item in scores) for key in scores[0][field]}
           for field in ("by_exploration_split_z", "by_source_z")},
    }


def require_near(actual, expected, label):
    require(isclose(actual, expected, rel_tol=0.0, abs_tol=1e-9), f"{label} differs.")


def read_observation(method, seed, point, jobs, plan, panel):
    job = jobs[point["job"]]
    require(job["entry"] == METHOD_ENTRY[method] and job["seed"] == seed == point["seed"],
            f"Unexpected training identity for {point['job']}.")
    run = ROOT / "runs" / point["job"]
    checkpoint_path = ROOT / point["checkpoint"]
    scored_step = point["step"]
    require(checkpoint_path.parent == run
            and checkpoint_path.name in {f"step-{scored_step:05d}.ckpt", "final.ckpt"},
            f"Unexpected scored checkpoint path for {point['job']}.")
    require(file_sha(checkpoint_path) == point["checkpoint_sha256"],
            f"Checkpoint digest differs for {point['job']}.")
    checkpoint = checkpoint_receipt(checkpoint_path)
    require(checkpoint["step"] == checkpoint["progress_step"] == checkpoint["scheduler_step"] == scored_step
            and checkpoint["encoder_sha256"] == point["encoder_sha256"],
            f"Checkpoint step or online encoder differs for {point['job']}.")
    require_near(checkpoint["progress"]["elapsed_seconds"], point["step_wall_seconds"],
                 "Checkpoint main clock")
    ancestry = point["ancestry"]
    require(bool(ancestry) and all(ancestry[-1][key] == point[key] for key in (
        "job", "step", "checkpoint_sha256", "score_sha256", "encoder_sha256", "step_wall_seconds",
    )), f"Timing ancestry does not end at {point['job']}.")
    order = [link["step"] for link in ancestry]
    require(order == sorted(set(order)) and all(
        isfinite(link["step_wall_seconds"]) and link["step_wall_seconds"] > 0 for link in ancestry
    ), f"Invalid ancestry clocks for {point['job']}.")
    require_near(sum(link["step_wall_seconds"] for link in ancestry),
                 point["cumulative_training_wall_seconds"], "Cumulative scored main clock")
    score_path = run / "panel/scores-exploration.json"
    require(file_sha(score_path) == point["score_sha256"], f"Native score digest differs for {point['job']}.")
    score = read(score_path)
    require(score["probe"] == PROBE, f"Expected the frozen C=1 probe for {point['job']}.")
    value, rows = audited_score(plan, panel, score, point["checkpoint_sha256"])
    require_near(value, point["validation_z"], "Checkpoint validation aggregate")
    summaries = grouped_scores(rows)
    for name, field in (("by_exploration_split_z", "validation_z_by_seed"), ("by_source_z", "validation_z_by_source")):
        require(summaries[name].keys() == score[field].keys(), f"Missing native {field} scores for {point['job']}.")
        for label, observed in summaries[name].items():
            require_near(observed, score[field][label], f"{point['job']}/{label}")
    return {
        "training_seed": seed, "job": point["job"], "step": scored_step,
        "training_main_seconds": point["cumulative_training_wall_seconds"],
        "unused_training_main_seconds": BUDGET_SECONDS - point["cumulative_training_wall_seconds"],
        "score_rows": len(rows), "score_receipt": score_path.relative_to(ROOT).as_posix(),
        "checkpoint": checkpoint_path.relative_to(ROOT).as_posix(),
        **{key: point[key] for key in ("checkpoint_sha256", "score_sha256", "encoder_sha256", "ancestry")},
        **summaries,
    }, rows


def highest_step_within_budget(points):
    eligible = [point for point in points
                if point["cumulative_training_wall_seconds"] is not None
                and 0 < point["cumulative_training_wall_seconds"] <= BUDGET_SECONDS]
    require(bool(eligible) and len({point["step"] for point in eligible}) == len(eligible),
            "Expected distinct eligible observed steps for each method and seed.")
    return max(eligible, key=lambda point: point["step"])


def compare(candidate, control):
    require(candidate.keys() == control.keys(), "Validation units differ in the observed-budget comparison.")
    differences = {}
    for key, row in candidate.items():
        baseline = control[key]
        require(all(row[field] == baseline[field] for field in PAIRING_FIELDS),
                f"Validation inputs differ for {key}.")
        differences[key] = {**row, "z": row["z"] - baseline["z"]}
    return grouped_scores(differences)


def format_markdown(report):
    lines = [
        "# Observed exploration validation within 5,400 seconds",
        "",
        "Each training seed contributes its highest actually scored step within the cumulative checkpoint main-clock budget.",
        "The 5,400-second comparison, including A as a reference, is post hoc. It uses the existing C=1 validation probe.",
        "",
        "| Method | Seed 0 steps | Seed 1 steps | Seed 0 used / unused, s | Seed 1 used / unused, s | Seed 0 z | Seed 1 z | Mean z | Δ vs B0 | Δ vs A |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method in report["methods"]:
        a, b = method["observations"]
        contrasts = method["comparisons"]
        lines.append(
            f"| {method['method']} | {a['step']:,} | {b['step']:,} "
            f"| {a['training_main_seconds']:.1f} / {a['unused_training_main_seconds']:.1f} "
            f"| {b['training_main_seconds']:.1f} / {b['unused_training_main_seconds']:.1f} "
            f"| {a['validation_z']:.6f} | {b['validation_z']:.6f} | {method['mean']['validation_z']:.6f} "
            f"| {contrasts['B0']['mean']['validation_z']:+.6f} | {contrasts['A']['mean']['validation_z']:+.6f} |"
        )
    lines.extend(("", "Each mean uses two training seeds. The [score and checkpoint audit](observed-budget-5400.json) "
                   "contains split, source and per-seed contrasts.", ""))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected-ttp-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    ttp_path, plan_path, panel_path = ROOT / TTP, ROOT / "trials.json", ROOT / "evaluation/panel.json"
    ttp_sha, plan_sha, panel_sha = map(file_sha, (ttp_path, plan_path, panel_path))
    require(ttp_sha == args.expected_ttp_sha256, "Use the reviewed coherent timing snapshot.")
    timing, plan, panel = map(read, (ttp_path, plan_path, panel_path))
    require(timing["plan_sha256"] == plan_sha and timing["panel_sha256"] == plan["panel_sha256"] == panel_sha
            and timing["status"] == "measured" and timing["rejected_results"] == {}
            and panel["probe"]["classification_C"] == 1.0
            and file_sha(ROOT / "evaluation/validation_probe.py") == plan["probe_source_sha256"],
            "Timing, plan and frozen C=1 panel must agree.")
    scope = timing["e_walltime_diagnostic"]
    require(scope["maximum_extension_wall_seconds"] == BUDGET_SECONDS, "Unexpected registered auxiliary wall limit.")
    e_series = scope["comparisons"]["observed_series"]
    e1_latest = [point for point in (*e_series["1"], *scope["excluded_diagnostic_points"]["1"])
                 if point["step"] == 4500 and point["job"] == stage_id("E", 1, 4500)]
    require(len(e1_latest) == 1, "Wait for the actual E seed 1 auxiliary 4,500-step score in the timing report.")
    e1_score = ROOT / "runs" / e1_latest[0]["job"] / "panel/scores-exploration.json"
    require(file_sha(e1_score) == e1_latest[0]["score_sha256"], "E seed 1 completion receipt differs.")
    e1_receipt = read(e1_score)
    require(e1_receipt["probe"] == PROBE, "E seed 1 must use the frozen C=1 probe.")
    audited_score(plan, panel, e1_receipt, e1_latest[0]["checkpoint_sha256"])
    jobs = {job["id"]: job for job in plan["jobs"]}
    scored, detailed = {}, {}
    for method in METHODS:
        series = e_series if method == "E" else timing["methods"][method]["observed_series"]
        scored[method], detailed[method] = [], []
        for seed in SEEDS:
            point = highest_step_within_budget(series[str(seed)])
            observation, rows = read_observation(method, seed, point, jobs, plan, panel)
            scored[method].append(observation)
            detailed[method].append(rows)
    require(len({row["checkpoint_sha256"] for series in scored.values() for row in series}) == 14,
            "Expected 14 distinct selected checkpoints.")
    report = {
        "scope": "Fixed-budget post hoc exploration validation comparison, using the frozen C=1 probe.",
        "probe": PROBE,
        "training_main_wall_budget_seconds": BUDGET_SECONDS,
        "selection": "Highest actual scored step per method and training seed under the same budget. E uses the registered auxiliary series.",
        "clock": "Sum of actual checkpoint main clocks along the scored parent chain.",
        "weights": "Each mean uses two equally weighted training seeds. Delta summaries pair corresponding seeds and validation units.",
        "training_seeds": list(SEEDS), "n_training_seeds": len(SEEDS),
        "exploration_split_seeds": panel["exploration_seeds"],
        "verified_selected_checkpoints": 14, "verified_scored_units": 14 * plan["evaluation_jobs"],
        "inputs": {
            "time_to_performance": TTP, "time_to_performance_sha256": ttp_sha,
            "plan_sha256": plan_sha, "panel_sha256": panel_sha, "probe_source_sha256": plan["probe_source_sha256"],
            "comparison_source_sha256": file_sha(Path(__file__)),
            "e1_4500_score_sha256": e1_latest[0]["score_sha256"],
        },
        "methods": [],
    }
    for method in METHODS:
        contrasts = {}
        for reference in CONTRASTS:
            paired = [compare(detailed[method][seed], detailed[reference][seed]) for seed in SEEDS]
            contrasts[reference] = {"by_seed": dict(zip(SEEDS, paired, strict=True)), "mean": mean_scores(paired)}
        report["methods"].append({"method": method, "n_training_seeds": len(SEEDS), "observations": scored[method],
                                  "mean": mean_scores(scored[method]), "comparisons": contrasts})
    require(file_sha(ttp_path) == ttp_sha and file_sha(plan_path) == plan_sha,
            "The source timing snapshot changed during this audit.")
    for name, content in (
        ("observed-budget-5400.json", json.dumps(report, indent=2, allow_nan=False) + "\n"),
        ("observed-budget-5400.md", format_markdown(report)),
    ):
        path = args.output_dir / name
        with path.open("x", encoding="utf-8") as handle:
            handle.write(content)
        print(f"{file_sha(path)}  {path}")


if __name__ == "__main__":
    main()
