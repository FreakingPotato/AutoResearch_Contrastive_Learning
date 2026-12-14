"""Render the frozen two-seed E auxiliary main-clock snapshot."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import mean
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


INPUT_SHA = "1a15068235c5fc632a58416e1afce4337e5bcceb634b5f4cf6be772f7aa6d5ca"
PUBLISHED_COMMIT = "7bd0cca55213359a525a2560ac455f07b28349bf"
PROTOCOL_SHA = "0e91f64a3009ea4067bb88a05cef2026f188b3be5a1163b5177a275ce7374caf"
PROBE_SHA = "ef2580c0cb08ee942b2f81e6e09228ccb9961afb3676f9910cde613e5a1482d8"
BASENAME = "performance-e-auxiliary-main-clock"
MAIN_CLOCK = "cumulative_training_wall_seconds"
CAP = 5400
SEEDS = (0, 1)
EXPECTED_INPUT_STEPS = {
    ("E", 0): (900, 1800, 2700, 3600),
    ("E", 1): (900, 1800, 2700, 3600),
    ("B0", 0): (900, 1800, 2700, 3600),
    ("B0", 1): (900, 1800, 2700),
}
EXPECTED_PAIRED_STEPS = {"E": (900, 1800, 2700, 3600), "B0": (900, 1800, 2700)}
COLORS = {"E": "#087f79", "B0": "#445a74"}
INK = "#17283c"
MUTED = "#4f6072"
HIT = "#ad6906"
MARKERS = {0: "o", 1: "s"}


def require(condition, explanation):
    if not condition:
        raise ValueError(explanation)


def digest(payload):
    return hashlib.sha256(payload).hexdigest()


def canonical_digest(record):
    encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return digest(encoded.encode("utf-8"))


def within_tolerance(left, right):
    return math.isclose(left, right, rel_tol=0.0, abs_tol=1e-9)


def record_point(row, method, seed, pretraining, panel_sha):
    step = row["step"]
    recipe = {"E": "padding", "B0": "baseline"}[method]
    expected_job = f"{recipe}-scratch-s{seed}-v1"
    if step > 900:
        expected_job += f"-to-{step}"
    require(row["job"] == expected_job and row["seed"] == seed, f"Unexpected stage identity for {method} {seed} {step}.")
    require(row["on_preregistered_grid"] is True, f"{expected_job} is off the scored grid.")
    require(bool(row.get("e_walltime_diagnostic")) == (method == "E" and step == 3600), f"Unexpected auxiliary flag for {expected_job}.")
    require(row["checkpoint"].startswith(f"runs/{expected_job}/"), f"{expected_job} has a mismatched checkpoint path.")
    for key in ("score_sha256", "checkpoint_sha256", "encoder_sha256"):
        require(re.fullmatch(r"[0-9a-f]{64}", row[key]) is not None, f"Malformed {key} for {expected_job}.")
    ancestry = row["ancestry"]
    require(tuple(item["step"] for item in ancestry) == tuple(range(900, step + 1, 900)), f"Unexpected ancestry at {expected_job}.")
    for key in ("job", "seed", "step", "validation_z", "score_sha256", "checkpoint_sha256", "encoder_sha256"):
        require(ancestry[-1][key] == row[key], f"Scored ancestry endpoint disagrees on {key} for {expected_job}.")
    clock = row[MAIN_CLOCK]
    require(math.isfinite(clock) and clock > 0, f"A positive cumulative main clock is required for {expected_job}.")
    require(within_tolerance(math.fsum(item["step_wall_seconds"] for item in ancestry), clock), f"Main-clock ancestry sum disagrees for {expected_job}.")
    require(math.isfinite(row["validation_z"]), f"Non-finite validation score for {expected_job}.")
    score_file = Path("runs") / expected_job / "panel" / "scores-exploration.json"
    raw_bytes = (pretraining / score_file).read_bytes()
    raw = json.loads(raw_bytes)
    require(digest(raw_bytes) == row["score_sha256"], f"Raw score digest changed for {expected_job}.")
    require(raw["complete"] and raw["expected_jobs"] == raw["successful_jobs"] == len(raw["results"]) == 144, f"Incomplete raw panel for {expected_job}.")
    require(raw["panel_sha256"] == panel_sha and raw["probe_source_sha256"] == PROBE_SHA, f"Protocol hashes disagree for {expected_job}.")
    require(raw["phase"] == "exploration" and set(raw["seeds"]) == {413, 2541, 2547}, f"Wrong evaluation phase or splits for {expected_job}.")
    require(raw["checkpoint_sha256"] == row["checkpoint_sha256"] and abs(raw["validation_z"] - row["validation_z"]) <= 1e-12, f"Raw score binding disagrees for {expected_job}.")
    return {
        "method": method, "job": expected_job, "training_seed": seed, "step": step,
        "validation_z": row["validation_z"], "raw_receipt_validation_z": raw["validation_z"], MAIN_CLOCK: clock,
        "checkpoint": row["checkpoint"], "checkpoint_sha256": row["checkpoint_sha256"],
        "encoder_sha256": row["encoder_sha256"], "score_receipt": score_file.as_posix(),
        "score_sha256": row["score_sha256"], "panel_sha256": panel_sha,
        "probe_source_sha256": PROBE_SHA, "e_auxiliary_protocol_sha256": PROTOCOL_SHA,
        "source_point_sha256_sorted_compact_json": canonical_digest(row),
        "ancestry": [{key: stage[key] for key in
                      ("job", "step", "checkpoint_sha256", "encoder_sha256", "score_sha256", "step_wall_seconds")}
                     for stage in ancestry],
    }


def load_plot_data(snapshot_path):
    payload = snapshot_path.read_bytes()
    require(digest(payload) == INPUT_SHA, "The plot requires the frozen published time-to-performance snapshot.")
    snapshot = json.loads(payload)
    auxiliary = snapshot["e_walltime_diagnostic"]
    require(auxiliary["protocol_sha256"] == PROTOCOL_SHA and auxiliary["maximum_extension_wall_seconds"] == CAP,
            "The auxiliary protocol or maximum clock changed.")
    require(not any(auxiliary["excluded_diagnostic_points"].values()), "The pinned E snapshot should contain no excluded diagnostic stages.")
    pretraining = snapshot_path.parents[2]
    require(digest((pretraining / "E-time-extension-protocol.md").read_bytes()) == PROTOCOL_SHA, "Auxiliary protocol source digest differs.")
    panel_sha = snapshot["panel_sha256"]
    require(digest((pretraining / "evaluation/panel.json").read_bytes()) == panel_sha, "Fast validation panel digest differs.")
    require(digest((pretraining / "evaluation/validation_probe.py").read_bytes()) == PROBE_SHA, "Validation probe source digest differs.")
    data = {"E": auxiliary["comparisons"], "B0": snapshot["methods"]["B0"]}
    individual = {}
    excluded = []
    first_hits = {}
    later_below = {}
    thresholds = {seed: snapshot["thresholds"]["b0_2700_by_training_seed"][str(seed)] for seed in SEEDS}

    for method, series in data.items():
        require(set(series["observed_series"]) == {"0", "1"}, f"Unexpected training seeds for {method}.")
        for seed in SEEDS:
            rows = series["observed_series"][str(seed)]
            expected = EXPECTED_INPUT_STEPS[method, seed]
            require(tuple(row["step"] for row in rows) == expected, f"Unexpected input stages for {method}, seed {seed}.")
            records = [record_point(row, method, seed, pretraining, panel_sha) for row in rows]
            eligible = [point for point in records if point[MAIN_CLOCK] <= CAP]
            expected_steps = EXPECTED_PAIRED_STEPS[method]
            require(tuple(point["step"] for point in eligible) == expected_steps, f"Unexpected cap-eligible stages for {method}, seed {seed}.")
            individual[method, seed] = eligible
            excluded.extend({**point, "reason": "cumulative training main clock exceeds 5400 seconds"}
                            for point in records if point[MAIN_CLOCK] > CAP)

            threshold = thresholds[seed]["validation_z"]
            first = next(point for point in eligible if point["validation_z"] >= threshold)
            subsequent = [point["step"] for point in eligible
                          if point["step"] > first["step"] and point["validation_z"] < threshold]
            receipt = series["thresholds_by_training_seed"][str(seed)]["b0_2700"]
            require(receipt["status"] == "observed" and receipt["hit"]["score_sha256"] == first["score_sha256"],
                    f"The first observed hit differs for {method}, seed {seed}.")
            require(receipt["later_observed_below"] == bool(subsequent), f"Later-below flag differs for {method}, seed {seed}.")
            first_hits[method, seed] = {
                "training_seed": seed, "method": method, "step": first["step"], "score_sha256": first["score_sha256"],
                MAIN_CLOCK: first[MAIN_CLOCK], "validation_z": first["validation_z"], "threshold_z": threshold,
                "threshold_b0_score_sha256": thresholds[seed]["score_sha256"], "later_observed_below_steps": subsequent,
            }
            later_below[method, seed] = set(subsequent)

    require([(point["method"], point["training_seed"], point["step"]) for point in excluded] == [("B0", 0, 3600)],
            "Only the actual over-cap B0 seed 0 stage should be excluded.")
    require(sum(map(len, individual.values())) == 14, "Expected fourteen eligible individual anchors.")
    require(later_below["E", 0] == {2700, 3600} and not later_below["E", 1], "Unexpected E later-below history.")
    require(first_hits["E", 0]["step"] == 1800 and first_hits["E", 1]["step"] == 2700, "Unexpected E first-hit steps.")

    paired = {}
    paired_hits = {}
    fixed_mean = snapshot["thresholds"]["b0_2700_paired_mean"]
    require(within_tolerance(fixed_mean, mean(thresholds[seed]["validation_z"] for seed in SEEDS)), "Fixed B0 mean threshold differs from the two B0 seed references.")
    for method in data:
        indexed = [{point["step"]: point for point in individual[method, seed]} for seed in SEEDS]
        common = tuple(sorted(indexed[0].keys() & indexed[1].keys()))
        require(common == EXPECTED_PAIRED_STEPS[method], f"Unexpected common steps for {method}.")
        published_curve = data[method]["paired_mean"]["curve"]
        require(tuple(point["step"] for point in published_curve) == common, f"Published mean curve differs for {method}.")
        pairs = []
        for step, published in zip(common, published_curve, strict=True):
            points = [by_step[step] for by_step in indexed]
            avg_clock = mean(point[MAIN_CLOCK] for point in points)
            avg_z = mean(point["validation_z"] for point in points)
            require(within_tolerance(avg_clock, published[MAIN_CLOCK]) and within_tolerance(avg_z, published["validation_z"]),
                    f"The common-step arithmetic differs for {method}, step {step}.")
            paired_scores = {str(point["training_seed"]): point["score_sha256"] for point in points}
            require(paired_scores == published["seed_score_sha256"], f"Common-step score digests differ for {method}, step {step}.")
            pairs.append({
                "method": method, "step": step, "training_seeds": list(SEEDS),
                "mean_cumulative_training_wall_seconds": avg_clock, "mean_validation_z": avg_z,
                "members": [{key: point[key] for key in ("job", "training_seed", "step", "encoder_sha256", "checkpoint_sha256",
                                                           "score_sha256", "validation_z", MAIN_CLOCK)} for point in points],
            })
        paired[method] = pairs
        hit = next(point for point in pairs if point["mean_validation_z"] >= fixed_mean)
        receipt = data[method]["paired_mean"]["b0_2700"]
        require(receipt["status"] == "observed" and receipt["hit"]["step"] == hit["step"],
                f"The first observed mean threshold hit differs for {method}.")
        require(within_tolerance(hit["mean_cumulative_training_wall_seconds"], receipt["hit"][MAIN_CLOCK]),
                f"The published first mean hit clock differs for {method}.")
        paired_hits[method] = hit
    require(sum(map(len, paired.values())) == 7 and paired_hits["E"]["step"] == 3600 and paired_hits["B0"]["step"] == 2700,
            "Unexpected paired threshold hits or plotted count.")
    return snapshot, individual, excluded, first_hits, later_below, paired, paired_hits


def axes_style(ax):
    ax.set(xlim=(0, 96), ylim=(0.36, 0.982), xticks=(0, 15, 30, 45, 60, 75, 90),
           yticks=(0.4, 0.5, 0.6, 0.7, 0.8, 0.9))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#e0e8ee", linewidth=0.85)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#aab8c5")
    ax.tick_params(labelsize=9, labelcolor=MUTED, color="#aab8c5")
    ax.axvline(CAP / 60, color="#738395", linestyle=(0, (4, 3)), linewidth=1.1, zorder=2)
    ax.text(CAP / 60 - 1.6, 0.965, "90 min cap", ha="right", color=MUTED, fontsize=8.5)
    ax.set_xlabel("Cumulative training main clock (minutes)", fontsize=9.5, color=INK, labelpad=9)


def highlight(ax, x, y, gid):
    ring = ax.scatter([x], [y], marker="o", s=188, facecolors="none", edgecolors=HIT,
                      linewidths=1.45, zorder=4)
    ring.set_gid(gid)


def render(destination, snapshot, individual, first_hits, later_below, paired, paired_hits):
    metadata = {"Title": "E auxiliary validation under a 90-minute training cap",
                "Description": "Observed exploratory validation checkpoints plotted against cumulative training main clock."}
    matplotlib.rcParams.update({
        "font.family": "DejaVu Sans", "svg.fonttype": "none", "svg.hashsalt": INPUT_SHA,
        "axes.unicode_minus": True, "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
    })
    fig, (left, right) = plt.subplots(1, 2, figsize=(13.25, 7.1), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.961, top=0.726, bottom=0.215, wspace=0.23)
    fig.text(0.08, 0.947, "E auxiliary validation under a 90-minute training cap",
             fontsize=23, fontweight="semibold", color=INK)
    fig.text(0.08, 0.895, "Exploratory fast validation  ·  10 datasets  ·  3 exploration splits  ·  fixed C=1 classification",
             fontsize=10.6, color=MUTED)
    fig.text(0.08, 0.84, "Individual training seeds", fontsize=14, fontweight="semibold", color=INK)
    fig.text(0.568, 0.84, "Two-seed means at common steps", fontsize=14, fontweight="semibold", color=INK)
    hit_handles = [
        Line2D([], [], marker="o", markersize=9, markerfacecolor="none", markeredgecolor=HIT,
               markeredgewidth=1.35, linestyle="none", label="E first sampled hit"),
        Line2D([], [], marker="o", markersize=6, markerfacecolor="white", markeredgecolor=COLORS["E"],
               markeredgewidth=1.5, linestyle="none", label="E seed 0 later below its threshold"),
    ]
    fig.legend(handles=hit_handles, loc="upper left", bbox_to_anchor=(0.073, 0.145), ncol=2, frameon=False, fontsize=9)
    for ax in (left, right):
        axes_style(ax)
    left.set_ylabel("Exploratory validation z", fontsize=9.5, color=INK, labelpad=8)

    handles = []
    for method in ("B0", "E"):
        color = COLORS[method]
        for seed in SEEDS:
            handles.append(Line2D([], [], marker=MARKERS[seed], markersize=6, markerfacecolor=color,
                                  markeredgecolor=color, linestyle="none", label=f"{method} seed {seed}"))
            for point in individual[method, seed]:
                x, y = point[MAIN_CLOCK] / 60, point["validation_z"]
                late = (method == "E" and point["step"] in later_below[method, seed])
                art = left.scatter([x], [y], marker=MARKERS[seed], s=50, facecolors="white" if late else color,
                                   edgecolors=color, linewidths=1.5 if late else 0.7, zorder=5)
                art.set_gid(f"individual-{method}-s{seed}-{point['step']}")
                if method == "E" and point["step"] == first_hits[method, seed]["step"]:
                    highlight(left, x, y, f"first-individual-{method}-s{seed}")
                    left.annotate(f"{point['step']:,} steps", (x, y), xytext=(-8, 12),
                                  textcoords="offset points", ha="right", color=COLORS["E"], fontsize=8.7)
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.074, 0.805), ncol=4, frameon=False,
               fontsize=9, handletextpad=0.15, columnspacing=0.9)
    right.plot([], [], marker="o", color=COLORS["E"], linestyle="none", label="E")
    right.plot([], [], marker="o", color=COLORS["B0"], linestyle="none", label="B0")
    right.legend(loc="upper left", bbox_to_anchor=(-0.006, 1.135), frameon=False, ncol=2, fontsize=9,
                 handletextpad=0.25, columnspacing=0.8)
    fixed_z = snapshot["thresholds"]["b0_2700_paired_mean"]
    right.axhline(fixed_z, color="#92641f", linestyle=(0, (3, 3)), linewidth=1.0, zorder=1)
    right.text(2.1, fixed_z + 0.012, f"B0@2,700 mean threshold  {fixed_z:.3f} z", color="#7a5318", fontsize=8.6)
    for method in ("B0", "E"):
        for point in paired[method]:
            x, y = point["mean_cumulative_training_wall_seconds"] / 60, point["mean_validation_z"]
            dots = right.scatter([x], [y], s=60, color=COLORS[method], zorder=5)
            dots.set_gid(f"paired-{method}-{point['step']}")
            step = point["step"]
            if step == paired_hits[method]["step"]:
                if method == "E":
                    highlight(right, x, y, "first-paired-E")
                    right.annotate(f"E · {step:,} steps\n{y:.3f} z at {x:.2f} min", (x, y),
                                   xytext=(-10, 13), textcoords="offset points", ha="right",
                                   color=COLORS[method], fontsize=9, linespacing=1.25, fontweight="semibold")
                else:
                    right.annotate(f"B0 · {step:,} steps\n{y:.3f} z at {x:.2f} min", (x, y),
                                   xytext=(-8, -27), textcoords="offset points", ha="right",
                                   color=COLORS[method], fontsize=8.7, linespacing=1.25)
            else:
                if method == "E" and step == 2700:
                    label_offset, alignment = (-8, -12), "right"
                else:
                    label_offset = (7, -12) if method == "B0" or step == 1800 else (7, 7)
                    alignment = "left"
                right.annotate(f"{step:,}", (x, y), xytext=label_offset, textcoords="offset points",
                               ha=alignment, color=COLORS[method], fontsize=8.4)
    e_clock = paired_hits["E"]["mean_cumulative_training_wall_seconds"]
    b_clock = paired_hits["B0"]["mean_cumulative_training_wall_seconds"]
    fig.text(0.565, 0.117, f"First sampled mean hit for E  ·  {(b_clock - e_clock) / 60:.2f} min less training time ({100 * (1 - e_clock / b_clock):.2f}%)",
             color=INK, fontsize=9.4, fontweight="semibold")
    fig.text(0.08, 0.065, "Markers show observed checkpoints. Each training seed must fit the cap. Feature extraction and validation are timed separately.",
             fontsize=8.6, color=MUTED)
    fig.text(0.08, 0.03, f"Auxiliary screening snapshot {INPUT_SHA[:8]}  ·  Two training seeds",
             fontsize=8.3, color=MUTED)

    svg = destination / f"{BASENAME}.svg"
    png = destination / f"{BASENAME}.png"
    fig.savefig(svg, metadata={**metadata, "Creator": "Orthrus auxiliary validation", "Date": None})
    fig.savefig(png, dpi=170, metadata=metadata)
    plt.close(fig)
    root = ET.parse(svg).getroot()
    ids = {node.get("id") for node in root.iter() if node.get("id")}
    expected_individual = {f"individual-{method}-s{seed}-{point['step']}"
                           for (method, seed), points in individual.items() for point in points}
    expected_paired = {f"paired-{method}-{point['step']}" for method, points in paired.items() for point in points}
    require({key for key in ids if key.startswith("individual-")} == expected_individual, "SVG individual anchors do not match the data.")
    require({key for key in ids if key.startswith("paired-")} == expected_paired, "SVG common-step anchors do not match the data.")
    require(png.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"), "Expected a PNG export.")
    return svg, png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    destination = args.output_dir.resolve()
    require(destination.is_dir(), "The output directory must already exist.")
    outputs = [destination / f"{BASENAME}{suffix}" for suffix in (".svg", ".png", "-manifest.json")]
    require(not any(path.exists() for path in outputs), "The plotting helper does not overwrite existing outputs.")
    snapshot, individual, excluded, first_hits, later_below, paired, paired_hits = load_plot_data(args.snapshot.resolve())
    svg, png = render(destination, snapshot, individual, first_hits, later_below, paired, paired_hits)
    e_hit, b_hit = paired_hits["E"], paired_hits["B0"]
    delta_s = b_hit["mean_cumulative_training_wall_seconds"] - e_hit["mean_cumulative_training_wall_seconds"]
    manifest = {
        "scope": "Exploratory auxiliary fast validation with a per-training-seed main-clock cap. No additional fitting or training.",
        "source_snapshot": {
            "path_relative_to_pretraining": "evaluation/report/public-time-to-performance.json",
            "sha256": INPUT_SHA, "published_commit": PUBLISHED_COMMIT,
            "plan_sha256": snapshot["plan_sha256"], "state_sha256": snapshot["state_sha256"],
            "panel_sha256": snapshot["panel_sha256"], "probe_source_sha256": PROBE_SHA,
            "E_auxiliary_protocol_sha256": PROTOCOL_SHA,
            "series_json_paths": {
                "E": "e_walltime_diagnostic.comparisons.observed_series",
                "B0": "methods.B0.observed_series",
            },
        },
        "clock": {
            "source_field": MAIN_CLOCK, "input_unit": "seconds", "axis_unit": "minutes",
            "maximum_per_training_seed_seconds": CAP,
            "mean_rule": "Arithmetic mean of two eligible training-seed checkpoints at the same step.",
            "display_rule": "Discrete observed anchors. No between-step scores or best-past-score replacement.",
        },
        "fixed_B0_2700_paired_mean_threshold_z": snapshot["thresholds"]["b0_2700_paired_mean"],
        "eligible_individual_points": [point for points in individual.values() for point in points],
        "excluded_observed_points": excluded,
        "eligible_common_step_means": [point for points in paired.values() for point in points],
        "individual_first_observed_hits": list(first_hits.values()),
        "common_step_first_observed_hits": paired_hits,
        "first_common_step_hit_time_difference": {
            "B0_minus_E_seconds": delta_s,
            "relative_reduction_vs_B0": delta_s / b_hit["mean_cumulative_training_wall_seconds"],
        },
        "checks": {
            "eligible_individual_points": 14, "eligible_common_step_means": 7, "over_cap_observations": 1,
            "raw_score_receipt_hashes_verified": 15, "raw_observations_per_score": 144,
            "ancestry_main_clock_sums_checked": 15, "raw_score_value_absolute_tolerance": 1e-12,
            "svg_marker_ids_match_inputs": True,
        },
        "rendering": {"helper_basename": Path(__file__).name, "helper_sha256": digest(Path(__file__).read_bytes()),
                      "matplotlib_version": matplotlib.__version__, "png_dpi": 170},
        "outputs": {path.name: {"bytes": path.stat().st_size, "sha256": digest(path.read_bytes())} for path in (svg, png)},
    }
    with outputs[-1].open("x", encoding="utf-8") as manifest_file:
        manifest_file.write(json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

