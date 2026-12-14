"""Audit frozen score receipts and render the observed main-clock / fast-panel series."""

import argparse
from collections import defaultdict
from functools import cache
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import fmean
import sys


STEM = "fast-panel-vs-actual-main-training-clock"
PUBLIC = "public-time-to-performance.json"
PAIRED = "paired-training-performance.json"
PINS = {
    PUBLIC: "bb3f341a31ec2f71afe731ae1b336cc6b50b68ef7b1cd048c01c8eb20f6bbe1a",
    PAIRED: "1bbfce609ce35228279986b2165d552a2aef7c69c35a003323027acf8e86783b",
    "panel.json": "1b1a088cde76e08dec27f5b7d0dc72043c53926adfce166a9c5bed22c0296152",
    "panel-lock.json": "e65e9d17ffe3f7de7306b0629b6f97366faffb99c0d847b028159e86d1ba3f5d",
    "E-time-extension-protocol.md": "0e91f64a3009ea4067bb88a05cef2026f188b3be5a1163b5177a275ce7374caf",
}
RELEASE_COMMIT = "64674f98bb240afa92a1338d94526ae9e95dd8dc"
SPLIT_SEEDS = [2541, 2547, 413]
SEEDS = (0, 1)
PROBE = "fast_fixed_c_ridgecv"
BUDGET_SECONDS = 5400
ROW_COUNT = 144
AUX_STEPS = (3600, 4500)
REGULAR_STEPS = {
    "B0": (900, 1800, 2700, 3600),
    "A": (900, 1800, 2700, 3600),
    "B": (900, 1800, 2700),
    "D": (900,),
    "E": (900, 1800, 2700),
    "F": (900, 1800, 2700),
    "G": (900, 1800, 2700),
}
COLORS = {
    "B0": "#4b5563", "A": "#2464a0", "B": "#7156a0", "D": "#a8365c",
    "E": "#ad4f12", "F": "#136e62", "G": "#76631c",
}
MARKERS = {"B0": "o", "A": "s", "B": "^", "D": "+", "E": "D", "F": "P", "G": "v"}
PNG_DPI = 200
SVG_SALT = "orthus-fast-panel-actual-main-clock-bb3f341a"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def near(left, right):
    return math.isclose(left, right, rel_tol=0, abs_tol=1e-11)


def artifact(data):
    return {"sha256": sha256(data).hexdigest(), "bytes": len(data)}


def checkpoint_path(value):
    """Match public relative and original absolute paths inside the recorded runs tree."""
    parts = Path(value).parts
    relative = parts[parts.index("runs"):]
    require(len(relative) == 3 and ".." not in relative, f"Unexpected checkpoint path {value}")
    return Path(*relative).as_posix()


def series_by_seed(series):
    require(set(series) == {str(seed) for seed in SEEDS}, "Wrong training-seed coverage")
    by_seed = {}
    for seed in SEEDS:
        points = series[str(seed)]
        by_seed[seed] = {point["step"]: point for point in points}
        require(len(by_seed[seed]) == len(points), f"Duplicate checkpoint for training seed {seed}")
    return by_seed


def balanced_z(rows):
    by_dataset = defaultdict(list)
    for row in rows:
        by_dataset[row["seed"], row["group"], row["dataset"]].append(row["z"])
    by_group = defaultdict(list)
    for (split, group, _dataset), values in by_dataset.items():
        by_group[split, group].append(fmean(values))
    by_split = defaultdict(list)
    for (split, _group), values in by_group.items():
        by_split[split].append(fmean(values))
    return fmean(fmean(values) for values in by_split.values())


def check_score(score, observed, panel, panel_sha, probe_sha, expected_rows):
    job = observed["job"]
    require(
        score["complete"] is True and not score["datasets_without_features"]
        and score["expected_jobs"] == score["successful_jobs"] == len(score["results"]) == ROW_COUNT
        and score["seeds"] == SPLIT_SEEDS
        and (score["phase"], score["cut"], score["probe"]) == ("exploration", "validation", PROBE)
        and score["panel_sha256"] == panel_sha and score["probe_source_sha256"] == probe_sha
        and score["checkpoint_sha256"] == observed["checkpoint_sha256"],
        f"Unexpected fast validation score receipt for {job}",
    )
    rows = score["results"]
    require({(row["dataset"], row["target"], row["seed"]) for row in rows} == expected_rows,
            f"Missing, duplicate or replaced validation rows for {job}")
    for row in rows:
        spec = panel["datasets"][row["dataset"]]
        require(
            all(row[field] == spec[field] for field in ("task", "group", "split", "data_sha256"))
            and all(row[field] == score[field] for field in (
                "phase", "cut", "probe", "panel_sha256", "probe_source_sha256", "checkpoint_sha256",
            ))
            and row["unevaluable"] is None and row["n_train"] > 0 and row["n_validation"] > 0,
            f"Row identity differs for {job}/{row['dataset']}/{row['seed']}",
        )
        value, center, spread, z = (row[key] for key in (
            "score", "reference_validation_mean", "reference_validation_std", "z",
        ))
        require(all(math.isfinite(item) for item in (value, center, spread, z)) and spread > 0,
                f"Invalid fast validation score row for {job}")
        if row["task"] == "regression":
            value = math.atanh(value)
        require(near((value - center) / spread, z), f"Per-row validation z differs for {job}")
    require(near(balanced_z(rows), score["validation_z"])
            and near(score["validation_z"], observed["validation_z"]),
            f"Reconstructed public validation z differs for {job}")


def audited_points(source):
    files = {}

    @cache
    def read(name, expected_sha=None):
        data = (source / name).read_bytes()
        files[name] = artifact(data)
        if expected_sha is not None:
            require(files[name]["sha256"] == expected_sha, f"Input hash differs for {name}")
        return json.loads(data) if name.endswith(".json") else None

    public = read(PUBLIC, PINS[PUBLIC])
    paired = read(PAIRED, PINS[PAIRED])
    panel = read("panel.json", PINS["panel.json"])
    panel_lock = read("panel-lock.json", PINS["panel-lock.json"])
    read("E-time-extension-protocol.md", PINS["E-time-extension-protocol.md"])
    panel_sha = public["panel_sha256"]
    probe_sha = panel_lock["probe_sha256"]
    require(public["status"] == paired["status"] == "measured"
            and paired["panel_lock_sha256"] == PINS["panel-lock.json"]
            and panel_sha == paired["panel_sha256"] == PINS["panel.json"]
            and probe_sha == paired["probe_source_sha256"]
            and all(public[field] == paired[field] for field in ("plan_sha256", "state_sha256"))
            and paired["inputs"]["public_time_to_performance_sha256"] == PINS[PUBLIC]
            and (paired["phase"], paired["cut"], paired["probe"]) == ("exploration", "validation", PROBE)
            and paired["training_seeds"] == list(SEEDS)
            and panel["exploration_seeds"] == paired["split_seeds"] == SPLIT_SEEDS
            and paired["score_rows_per_replica"] == ROW_COUNT and len(panel["datasets"]) == 10,
            "Reports and fast panel locks do not match")
    expected_rows = {(dataset, target, split_seed)
                     for dataset, spec in panel["datasets"].items()
                     for target in spec["targets"] for split_seed in SPLIT_SEEDS}
    require(len(expected_rows) == ROW_COUNT, "Wrong fast panel validation size")

    require(set(public["methods"]) == set(REGULAR_STEPS), "Unexpected public method coverage")
    regular = {method: series_by_seed(data["observed_series"])
               for method, data in public["methods"].items()}
    diagnostic = public["e_walltime_diagnostic"]
    auxiliary = series_by_seed(diagnostic["comparisons"]["observed_series"])
    require(diagnostic["protocol_sha256"] == PINS["E-time-extension-protocol.md"]
            and diagnostic["maximum_extension_wall_seconds"] == BUDGET_SECONDS,
            "Unexpected E auxiliary timing protocol")
    for seed in SEEDS:
        for method, steps in REGULAR_STEPS.items():
            require(set(regular[method][seed]) == set(steps),
                    f"Wrong observed regular step coverage for {method}, training seed {seed}")
        require(set(auxiliary[seed]) == set(REGULAR_STEPS["E"] + AUX_STEPS)
                and all(auxiliary[seed][step] == regular["E"][seed][step] for step in REGULAR_STEPS["E"]),
                f"E auxiliary trace does not share the existing regular checkpoints for seed {seed}")

    def replica(observed, method, step, seed, paired_run):
        chain = observed["ancestry"]
        clock = observed["cumulative_training_wall_seconds"]
        job = observed["job"]
        require(observed["seed"] == seed and observed["step"] == step and observed["on_preregistered_grid"] is True
                and observed.get("e_walltime_diagnostic", False) == (paired_run is None)
                and [stage["step"] for stage in chain] == list(range(900, step + 1, 900))
                and all(observed[key] == value for key, value in chain[-1].items())
                and observed["stage_elapsed_seconds"] == chain[-1]["step_wall_seconds"]
                and all(math.isfinite(stage["step_wall_seconds"]) and stage["step_wall_seconds"] > 0
                        for stage in chain)
                and near(sum(stage["step_wall_seconds"] for stage in chain), clock),
                f"Wrong scored checkpoint or cumulative ancestry main clock for {job}")
        if paired_run is not None:
            require(near(paired_run["cumulative_training_wall_seconds"], clock)
                    and near(paired_run["score"], observed["validation_z"])
                    and len(paired_run["ancestry"]) == len(chain)
                    and all(all(left[key] == right[key] for key in (
                        "job", "step", "checkpoint", "checkpoint_sha256", "encoder_sha256", "score_sha256",
                    )) and left["stage_clock_seconds"] == right["step_wall_seconds"]
                            for left, right in zip(paired_run["ancestry"], chain, strict=True)),
                    f"Paired and time-to-performance receipts differ for {job}")
        checkpoints = regular[method][seed] if paired_run is not None else auxiliary[seed]
        previous = None
        for stage in chain:
            stage_step = stage["step"]
            anchor = checkpoints[stage_step]
            require(stage["seed"] == seed and all(anchor[key] == value for key, value in stage.items()),
                    f"Lineage stage differs from scored anchor for {job} at {stage_step}")
            stage_dir = f"runs/{stage['job']}"
            run_path, panel_path = f"{stage_dir}/run.json", f"{stage_dir}/panel-input.json"
            run = read(run_path)
            panel_input = read(panel_path)
            require(run["initialization"] == {"type": "from_scratch", "seed": seed}
                    and panel_input["step"] == stage_step and panel_input["match_step_available"] is True
                    and panel_input["archive"] is None and panel_input["panel_sha256"] == panel_sha
                    and panel_input["probe_source_sha256"] == probe_sha
                    and panel_input["checkpoint_sha256"] == stage["checkpoint_sha256"]
                    and checkpoint_path(panel_input["checkpoint"]) == stage["checkpoint"],
                    f"Original run and panel input do not identify the scored checkpoint for {stage['job']}")
            parent = run.get("continuation")
            if previous is None:
                require(parent is None, f"Unexpected parent for {stage['job']}")
            else:
                require(parent["start_step"] == parent["parent_progress"]["step"] == previous["step"]
                        and near(parent["parent_progress"]["elapsed_seconds"], previous["step_wall_seconds"])
                        and parent["parent_checkpoint_sha256"] == previous["checkpoint_sha256"]
                        and parent["parent_encoder_sha256"] == previous["encoder_sha256"]
                        and checkpoint_path(parent["parent_checkpoint"]) == previous["checkpoint"],
                        f"Recorded parent checkpoint or elapsed_seconds differs for {stage['job']}")
            if paired_run is not None:
                paired_stage = paired_run["ancestry"][stage_step // 900 - 1]
                require(files[run_path]["sha256"] == paired_stage["run_manifest_sha256"]
                        and files[panel_path]["sha256"] == paired_stage["panel_input_sha256"],
                        f"Paired run metadata has changed for {stage['job']}")
            previous = stage
        score_path = f"runs/{job}/panel/scores-exploration.json"
        score = read(score_path, observed["score_sha256"])
        check_score(score, observed, panel, panel_sha, probe_sha, expected_rows)
        return {
            "training_seed": seed,
            "step": step,
            "job": job,
            "checkpoint": observed["checkpoint"],
            "checkpoint_sha256": observed["checkpoint_sha256"],
            "encoder_sha256": observed["encoder_sha256"],
            "cumulative_main_training_seconds": clock,
            "fast_validation_z": observed["validation_z"],
            "raw_score_receipt": score_path,
            "raw_144_row_receipt_sha256": files[score_path]["sha256"],
            "raw_score_rows": len(score["results"]),
            "ancestry": [{
                "job": stage["job"],
                "step": stage["step"],
                "checkpoint_sha256": stage["checkpoint_sha256"],
                "stage_checkpoint_elapsed_seconds": stage["step_wall_seconds"],
            } for stage in chain],
        }

    def paired_point(method, step, regular_point=None):
        is_auxiliary = regular_point is None
        series = auxiliary if is_auxiliary else regular[method]
        source_pair = diagnostic["comparisons"] if is_auxiliary else public["methods"][method]
        two = [replica(series[seed][step], method, step, seed,
                       None if is_auxiliary else regular_point["replicas"][str(seed)]) for seed in SEEDS]
        wall = fmean(item["cumulative_main_training_seconds"] for item in two)
        z = fmean(item["fast_validation_z"] for item in two)
        public_pair, = [point for point in source_pair["paired_mean"]["curve"] if point["step"] == step]
        require(near(wall, public_pair["cumulative_training_wall_seconds"])
                and near(z, public_pair["validation_z"])
                and public_pair["seed_score_sha256"] == {
                    str(item["training_seed"]): item["raw_144_row_receipt_sha256"] for item in two
                }, f"Public and reconstructed means differ for {method} at step {step}")
        if is_auxiliary:
            require(all(item["cumulative_main_training_seconds"] <= BUDGET_SECONDS for item in two),
                    f"E auxiliary checkpoint exceeds the per-seed cap at {step}")
        else:
            require(near(wall, regular_point["cumulative_training_wall_seconds_mean"])
                    and near(z, regular_point["validation_z_mean"]),
                    f"Paired and reconstructed means differ for {method} at step {step}")
        return {
            "method": method, "step": step, "auxiliary": is_auxiliary,
            "mean_main_training_seconds": wall, "x_minutes": wall / 60, "y_fast_validation_z": z,
            "svg_point_id": f"point-{method}-{step}",
            "replicas": two,
        }

    keys = [(point["method"], point["step"]) for point in paired["points"]]
    require(keys == [(method, step) for method, steps in REGULAR_STEPS.items() for step in steps],
            "Wrong complete regular point coverage in paired report")
    points = [paired_point(point["method"], point["step"], point) for point in paired["points"]]
    points.extend(paired_point("E", step) for step in AUX_STEPS)
    receipts = {item["raw_144_row_receipt_sha256"] for point in points for item in point["replicas"]}
    require(len(points) == 23 and len(receipts) == 46, "Wrong rendered point or raw receipt count")
    require({(point["method"], point["step"]) for point in points if point["x_minutes"] > 90}
            == {("A", 3600), ("B0", 3600)}, "Unexpected observed pairs beyond 90 minutes")
    return {
        "source_repository": "FreakingPotato/AutoResearch_Contrastive_Learning",
        "source_release_commit": RELEASE_COMMIT,
        "inputs": files,
        "plan_sha256": public["plan_sha256"],
        "state_sha256": public["state_sha256"],
        "panel_sha256": panel_sha,
        "probe_source_sha256": probe_sha,
        "probe": PROBE,
        "exploration_datasets": len(panel["datasets"]),
        "split_seeds": SPLIT_SEEDS,
        "training_seeds": list(SEEDS),
        "validation_units_per_replica": ROW_COUNT,
        "regular_points": len(paired["points"]),
        "auxiliary_points": len(AUX_STEPS),
        "distinct_raw_score_receipts": len(receipts),
        "validation_units_verified": len(receipts) * ROW_COUNT,
        "budget_reference_seconds": BUDGET_SECONDS,
        "clock": ("Observed scored checkpoint progress elapsed_seconds, summed along actual ancestors. "
                  "Each x is the mean over two training seeds, divided by 60. Panel extraction, probe "
                  "fitting, and queue time are excluded."),
        "quality": "Mean exploratory fast validation z over the same two training seeds.",
        "scope": ("Exploratory validation only. Official 19-dataset, 10-split benchmark and leaderboard "
                  "are outside scope. The combined display is post hoc. E 3600 and 4500 are registered auxiliary "
                  "checks. The frozen 2700-step selection remains A. Lines join observed checkpoints "
                  "without interpolation for the budget."),
        "points": points,
    }


def figure(points, output):
    import matplotlib as mpl

    mpl.use("Agg")
    from matplotlib import ft2font, pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MultipleLocator

    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "svg.hashsalt": SVG_SALT,
        "svg.fonttype": "none",
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.labelcolor": "#26354a",
        "xtick.color": "#48566a",
        "ytick.color": "#48566a",
    })
    fig = plt.figure(figsize=(11.3, 6.4), facecolor="white")
    ax = fig.add_axes((.11, .245, .85, .535))
    fig.text(.11, .93, "Fast panel quality on the actual training clock",
             color="#152438", fontsize=22, fontweight="bold")
    fig.text(.11, .878, "Exploratory validation  ·  10 datasets × 3 split seeds  ·  n = 2 training seeds per point",
             color="#48566a", fontsize=10.5)
    fig.text(.11, .108, "Mean at observed checkpoints. Main clock sums scored checkpoint and parent elapsed seconds.",
             color="#48566a", fontsize=9.1)
    fig.text(.11, .077, "Clock excludes panel extraction, probe fitting and queues. Official 19 × 10 benchmark and leaderboard are outside scope.",
             color="#48566a", fontsize=9.1)
    fig.text(.11, .046, "Post hoc display. E’s 3,600- and 4,500-step points are registered auxiliary checks. "
             "A remains the frozen 2,700-step selection.",
             color="#48566a", fontsize=9.1)
    ax.set_xlabel("Mean cumulative training time (min)", fontsize=10.8, labelpad=10)
    ax.set_ylabel("Mean fast validation z", fontsize=10.8, labelpad=12)
    ax.set_xlim(10, 115)
    low = min(point["y_fast_validation_z"] for point in points)
    high = max(point["y_fast_validation_z"] for point in points)
    ax.set_ylim(low - .045, high + .060)
    ax.xaxis.set_major_locator(MultipleLocator(10))
    ax.yaxis.set_major_locator(MultipleLocator(.1))
    ax.tick_params(labelsize=9, length=3, pad=6)
    for spine in ax.spines.values():
        spine.set_color("#a6b2c2")
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e3e9f0", linewidth=.8)
    budget_x = BUDGET_SECONDS / 60
    ax.axvline(budget_x, color="#69798a", linewidth=1.35, linestyle=(0, (2, 3)),
               zorder=1, gid="budget-90-min")
    ax.annotate("90 min budget", (budget_x, 1), xycoords=("data", "axes fraction"),
                xytext=(6, -6), textcoords="offset points", va="top",
                color="#536377", fontsize=9)

    def xy(series):
        return [point["x_minutes"] for point in series], [point["y_fast_validation_z"] for point in series]

    legend = []
    for method in REGULAR_STEPS:
        regular = [point for point in points if point["method"] == method and not point["auxiliary"]]
        ax.plot(*xy(regular), color=COLORS[method], lw=2.0, alpha=.93, gid=f"series-{method}")
        legend.append(Line2D([], [], label=method, color=COLORS[method], marker=MARKERS[method],
                             lw=0 if method == "D" else 2, markersize=7, markeredgewidth=1.4))

    e_regular = next(point for point in points if point["method"] == "E" and point["step"] == 2700)
    e_aux = [point for point in points if point["auxiliary"]]
    auxiliary_dashes = (0, (5, 3))
    ax.plot(*xy([e_regular, *e_aux]), color=COLORS["E"], lw=2.2, linestyle=auxiliary_dashes,
            gid="series-E-auxiliary")
    legend.append(Line2D([], [], label="E auxiliary", color=COLORS["E"], marker=MARKERS["E"],
                         lw=2, markersize=7, markerfacecolor="white", markeredgewidth=1.4,
                         linestyle=auxiliary_dashes))
    fig.legend(handles=legend, loc="upper left", bbox_to_anchor=(.102, .844), ncols=8, frameon=False,
               fontsize=10, handlelength=2.05, columnspacing=1.5, labelcolor="#26354a")

    for point in points:
        method = point["method"]
        aux = point["auxiliary"]
        marker_size = 13 if method == "D" else 7 if aux else 6
        ax.plot(point["x_minutes"], point["y_fast_validation_z"], linestyle="None",
                marker=MARKERS[method], markersize=marker_size, markeredgewidth=1.55,
                markerfacecolor="white" if aux else COLORS[method], markeredgecolor=COLORS[method],
                zorder=3 if method == "D" else 4, gid=point["svg_point_id"])

    for method, step, offset, align in (
        ("A", 3600, (-5, 8), "right"),
        ("B0", 3600, (-5, -14), "right"),
        ("E", 3600, (-9, 11), "right"),
        ("E", 4500, (-8, 0), "right"),
    ):
        point = next(point for point in points if point["method"] == method and point["step"] == step)
        label = f"{method} {step:,}"
        if method == "E" and step == 4500:
            label += f" · {point['y_fast_validation_z']:.3f} z"
        ax.annotate(label, (point["x_minutes"], point["y_fast_validation_z"]),
                    xytext=offset, textcoords="offset points", ha=align, va="center",
                    fontsize=9, color=COLORS[method], zorder=5)

    svg, png = output / f"{STEM}.svg", output / f"{STEM}.png"
    fig.savefig(svg, metadata={"Date": None, "Creator": "Orthrus actual main-clock plot"})
    fig.savefig(png, dpi=PNG_DPI, metadata={"Software": "Orthrus actual main-clock plot"})
    plt.close(fig)
    return {
        "matplotlib": mpl.__version__,
        "freetype": ft2font.__freetype_version__,
        "python": sys.version.split()[0],
        "font": "DejaVu Sans",
        "svg_hashsalt": SVG_SALT,
        "png_dpi": PNG_DPI,
    }, {path.name: artifact(path.read_bytes()) for path in (svg, png)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True, help="Independent frozen input directory")
    parser.add_argument("--output", type=Path, help="Existing output directory for the plot and manifest")
    parser.add_argument("--audit-only", action="store_true", help="Verify locked inputs without importing Matplotlib")
    args = parser.parse_args()
    if not args.audit_only and (args.output is None or not args.output.is_dir()):
        parser.error("Rendering requires an existing --output directory")
    manifest = audited_points(args.inputs)
    if args.audit_only:
        print(f"Verified {len(manifest['points'])} points, {manifest['distinct_raw_score_receipts']} receipts, "
              f"{manifest['validation_units_verified']} raw validation rows.")
        return
    manifest["helper"] = {"file": Path(__file__).name, **artifact(Path(__file__).read_bytes())}
    manifest["rendering"], manifest["outputs"] = figure(manifest["points"], args.output)
    manifest_path = args.output / f"{STEM}-manifest.json"
    manifest_path.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
