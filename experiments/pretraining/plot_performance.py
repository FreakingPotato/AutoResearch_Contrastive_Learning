"""Render measured local mRNABench validation curves from the public status JSON."""

from collections import defaultdict
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["svg.hashsalt"] = "orthrus-validation"
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator


VARIANTS = {
    "baseline": ("B0 Upstream DCL", "#304561"),
    "differentiable_gather": ("A Differentiable gather", "#06766e"),
    "single_logsumexp": ("B Joint log-sum-exp", "#b14721"),
    "sync_projector_bn": ("D Projection SyncBN", "#7352a4"),
    "padding_rebatch": ("E Nine-batch length grouping", "#497524"),
    "joint_lse_stop": ("F Joint logsumexp with stopped keys", "#9c507f"),
    "momentum_queue": ("G Momentum teacher and queue", "#596629"),
    "joint_encoder": ("Joint encoder", "#816323"),
}
MARKERS = ("o", "s", "D", "^", "P", "v", "X")


def curve_groups(measured):
    groups = defaultdict(list)
    for row in measured:
        variant = row["variant"] or row["experiment"]
        groups[variant, row["entry"], row["objective"], row["training_seed"], row["initialization"]].append(row)
    return groups


def panel(ax, groups, seeds, colors, field, divisor, origin):
    for (variant, _, _, seed, _), samples in groups.items():
        label = VARIANTS.get(variant, (variant.replace("_", " "), ""))[0]
        label = f"{label}, seed {seed}" if seed is not None else label
        color = colors[variant]
        marker = MARKERS[seeds.index(seed) % len(MARKERS)]
        rows = sorted((row for row in samples if row[field] is not None), key=lambda row: row[field])
        aligned = [row for row in rows if row["matching_step_available"] is not False]
        if len(aligned) > 1:
            ax.plot([row[field] / divisor for row in aligned],
                    [row["validation_z"] for row in aligned], color=color, lw=1.4, alpha=.75)
        for i, row in enumerate(rows):
            value = row["validation_z"]
            split_values = row["validation_z_by_seed"].values()
            low = max(0.0, value - min(split_values))
            high = max(0.0, max(split_values) - value)
            face = "white" if row["matching_step_available"] is False else color
            ax.errorbar(row[field] / divisor, value, yerr=[[low], [high]], color=color,
                        fmt=marker, markerfacecolor=face, markeredgewidth=1.3, ms=6.5,
                        elinewidth=1.25, capsize=3, label=label if i == 0 else None, zorder=3)
    ax.spines[["right", "top"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a3afbb")
    ax.grid(axis="y", color="#dce4ed", linewidth=.7)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=divisor == 1))
    if origin is not None:
        ax.set_xlim(left=origin)


def render_stage(measured, output, stage):
    groups = curve_groups(measured)
    seeds = sorted({r["training_seed"] for r in measured}, key=lambda seed: (seed is None, seed))
    colors = {variant: color for variant, (_, color) in VARIANTS.items()}
    fallback = plt.get_cmap("tab10").colors
    for variant, _, _, _, _ in groups:
        if variant not in colors:
            colors[variant] = fallback[len(colors) % len(fallback)]

    if stage == "further_from_20k":
        prior = [row["historical_wall_to_checkpoint_seconds"] for row in measured
                 if row["historical_wall_to_checkpoint_seconds"] is not None]
        origin = min(prior) / 60 if prior else None
        title = "Orthrus mRNABench validation after the 20k checkpoint"
        stem = "performance-further-training"
        axis_specs = (
            ("checkpoint_additional_wall_seconds", "Further-training main elapsed time (min)", 60, 0),
            ("checkpoint_wall_with_history_seconds", "20k historical wall time + further main time (min)", 60, origin),
            ("checkpoint_step", "Further optimizer steps", 1, 0),
        )
    else:
        supplemental = stage == "e_walltime_diagnostic"
        title = ("Orthrus E supplemental validation checkpoints" if supplemental
                 else "Orthrus mRNABench validation from scratch")
        stem = "performance-e-walltime" if supplemental else "performance"
        axis_specs = (
            ("checkpoint_train_seconds", "Cumulative training-stage time (min)", 60, 0),
            ("checkpoint_step", "Optimizer steps", 1, 0),
        )

    fig, axes = plt.subplots(1, len(axis_specs), figsize=(5.4 * len(axis_specs), 4.6), sharey=True)
    fig.suptitle(title, x=.09, y=.95, ha="left", fontsize=15)
    for ax, (field, label, divisor, origin) in zip(axes, axis_specs, strict=True):
        panel(ax, groups, seeds, colors, field, divisor, origin)
        if stage == "further_from_20k" and divisor == 60 and ax.has_data():
            rightmost = ax.dataLim.xmax
            visible_minutes = rightmost - ax.get_xlim()[0]
            ax.set_xlim(right=rightmost + max(1.0, 0.05 * visible_minutes))
        ax.set_xlabel(label)
    axes[0].set_ylabel("Local validation z-score")
    legend, labels = axes[-1].get_legend_handles_labels()
    columns = min(3, len(labels))
    legend_rows = (len(labels) + columns - 1) // columns
    fig.subplots_adjust(left=.09, right=.97, top=.84, bottom=.24 + .037 * (legend_rows - 1), wspace=.18)
    fig.legend(legend, labels, frameon=False, loc="lower center", ncol=columns, bbox_to_anchor=(.5, .072))
    detail = "Whiskers show the range across the three validation split seeds."
    if any(row["matching_step_available"] is False for row in measured):
        detail += " Open markers indicate checkpoints outside the shared step."
    fig.text(.09, .04, detail, fontsize=8.8, color="#465a70")
    for extension, metadata in (("svg", {"Date": None}), ("png", {"Software": "Matplotlib"})):
        target = output / f"{stem}.{extension}"
        with NamedTemporaryFile(dir=output, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                fig.savefig(handle, format=extension, dpi=160, metadata=metadata, facecolor="white")
                handle.flush()
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)
    plt.close(fig)


def main():
    status = Path(sys.argv[1])
    data = json.loads(status.read_text())
    for stage in ("from_scratch", "further_from_20k"):
        measured = [row for row in data["experiments"]
                    if row["stage"] == stage and row["validation_z"] is not None and not row.get("e_walltime_protocol_sha256")]
        if measured:
            render_stage(measured, status.parent, stage)
    supplemental = [row for row in data["experiments"]
                    if row.get("e_walltime_protocol_sha256") and row["validation_z"] is not None]
    if supplemental:
        render_stage(supplemental, status.parent, "e_walltime_diagnostic")


if __name__ == "__main__":
    main()
