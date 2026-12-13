"""Plot the measured 900-step screen diagnostics and archived loss separately."""

import argparse
import csv
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from panel_common import HERE, WORK, atomic_json, load_json, sha
from plot_performance import plt
from report import write_temporary


ARMS = {
    "B0": ("baseline-scratch-s0-v1", "#304561", "upstream_dcl"),
    "A": ("gather-scratch-s0-v1", "#06766e", "dcl_differentiable_gather"),
    "B": ("joint-lse-scratch-s0-v1", "#b14721", "dcl_differentiable_gather_single_logsumexp"),
}
ANCHOR = 900
WARMUP = 2000


def training_records(run, arm, expected_objective, seed=0):
    manifest = load_json(run / "run.json")
    summary = load_json(run / "summary.json")
    panel_input = load_json(run / "panel-input.json")
    if (manifest["initialization"]["seed"] != seed or manifest["loss"]["type"] != expected_objective
            or manifest["scheduler"]["warmup_steps"] != WARMUP or panel_input["step"] != ANCHOR
            or not panel_input["match_step_available"] or summary["status"] != "finished"):
        raise ValueError(f"Unexpected first-round diagnostic inputs for {arm}.")
    log = run / "metrics.jsonl"
    records = {}
    for line in log.read_text().splitlines():
        step = json.loads(line)
        if step["status"] != "training":
            continue
        point = {"arm": arm, "training_seed": seed, "objective": expected_objective, "step": step["step"],
                 "main_loop_elapsed_seconds": step["elapsed_seconds"], "train_seconds": step["train_seconds"],
                 "training_loss": step["loss_mean_ranks"], "encoder_gradient_l2": step["encoder_grad_l2"],
                 "full_gradient_l2": step["full_grad_l2"], "encoder_lr": step["lr"][0], "projector_lr": step["lr"][1]}
        if any(not math.isfinite(value) for value in list(point.values())[3:]):
            raise ValueError(f"Nonfinite training diagnostic for {arm} at step {point['step']}.")
        records[point["step"]] = point
    points = [records[step] for step in sorted(records)]
    if (ANCHOR not in records or not points or points[-1]["step"] != summary["step"]
            or any(a["main_loop_elapsed_seconds"] >= b["main_loop_elapsed_seconds"]
                   for a, b in zip(points, points[1:]))):
        raise ValueError(f"Incomplete or out-of-order training logs for {arm}.")
    return points, {"job": run.name, "observations": len(points), "last_logged_step": points[-1]["step"],
                    "main_loop_elapsed_seconds": summary["elapsed_seconds"], "anchor": records[ANCHOR],
                    "warmup_boundary_reached": WARMUP <= points[-1]["step"], "training_log_sha256": sha(log)}


def save_figure(fig, output, name):
    for ext, metadata in (("svg", {"Date": None}), ("png", {"Software": "Matplotlib"})):
        with NamedTemporaryFile(dir=output, delete=False) as handle:
            path = Path(handle.name)
            try:
                fig.savefig(handle, format=ext, dpi=160, metadata=metadata, facecolor="white")
                handle.flush()
                path.replace(output / f"{name}.{ext}")
            finally:
                path.unlink(missing_ok=True)
    plt.close(fig)


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#a3afbb")
    ax.grid(axis="y", color="#dce4ed", linewidth=.7)


def screen_figure(records, source, output):
    fig, axes = plt.subplots(4, 2, figsize=(11.4, 9.0), sharex="col", sharey="row")
    fig.suptitle("Orthrus training diagnostics, seed 0", x=.10, y=.968, ha="left", fontsize=16)
    axes[0, 0].set_title("By optimizer step", fontsize=11)
    axes[0, 1].set_title("By recorded main elapsed time", fontsize=11)
    all_lrs_match = all(row["encoder_lr"] == row["projector_lr"] for points in records.values() for row in points)
    for c, (field, unit) in enumerate((("step", 1), ("main_loop_elapsed_seconds", 60))):
        for ax in axes[:, c]:
            style(ax)
        for arm, points in records.items():
            color = ARMS[arm][1]
            xx = [p[field] / unit for p in points]
            loss_ax = axes[1 if arm == "B" else 0, c]
            loss_ax.plot(xx, [p["training_loss"] for p in points], color=color, lw=1.35, label=arm)
            axes[2, c].plot(xx, [p["encoder_gradient_l2"] for p in points], color=color, lw=1.25)
            axes[2, c].plot(xx, [p["full_gradient_l2"] for p in points], color=color, lw=.85, ls=":", alpha=.70)
            axes[3, c].plot(xx, [p["encoder_lr"] for p in points], color=color, lw=1.30, alpha=.85)
            if not all_lrs_match:
                axes[3, c].plot(xx, [p["projector_lr"] for p in points], color=color, lw=.85, ls=":")
            anchor = source[arm]["anchor"]
            for ax, metric in ((loss_ax, "training_loss"), (axes[2, c], "encoder_gradient_l2"), (axes[3, c], "encoder_lr")):
                ax.scatter(anchor[field] / unit, anchor[metric], s=19, color=color, zorder=4)
            if c == 1:
                for ax in (loss_ax, axes[2, c], axes[3, c]):
                    ax.axvline(anchor[field] / unit, color=color, ls="--", lw=.65, alpha=.35)
        if c == 0:
            for ax in axes[:, 0]:
                ax.axvline(ANCHOR, color="#566778", ls="--", lw=.9)
                ax.axvline(WARMUP, color="#566778", ls=":", lw=.9)
            axes[-1, 0].set_xlim(0, max(WARMUP, max(s["last_logged_step"] for s in source.values())) + 65)
            axes[-1, 0].set_xticks([0, 300, 600, ANCHOR, 1200, 1500, 1800, WARMUP])
        else:
            for ax in axes[:, 1]:
                ax.axvline(30, color="#566778", ls=":", lw=.9)
            axes[-1, 1].set_xlim(0, max(30, max(s["main_loop_elapsed_seconds"] for s in source.values()) / 60) + .4)
    for index, label in enumerate(("DCL loss · B0 / A", "Joint-partition loss · B", "Gradient L2 norm", "Learning rate")):
        axes[index, 0].set_ylabel(label)
    axes[2, 0].set_yscale("log")
    axes[3, 0].ticklabel_format(axis="y", style="sci", scilimits=(-4, -4))
    axes[-1, 0].set_xlabel("Optimizer steps")
    axes[-1, 1].set_xlabel("Main-program elapsed time (min)")
    axes[0, 0].legend(frameon=False, loc="upper right", ncol=2)
    axes[1, 0].legend(frameon=False, loc="upper right")
    fig.subplots_adjust(left=.10, right=.975, top=.92, bottom=.12, hspace=.17, wspace=.15)
    warmup = ("None of these runs reached the 2,000-step warm-up boundary." if not any(s["warmup_boundary_reached"] for s in source.values())
              else "The dotted step marker is the 2,000-step warm-up boundary.")
    fig.text(.10, .055, f"Dots mark the 900-step evaluation checkpoints. {warmup} The dotted wall-time line is the 30-min budget.",
             fontsize=9, color="#465a70")
    gradient = "Gradients are measured before clipping. Solid is encoder, dotted is full model."
    lr = "Both parameter groups have the same logged LR." if all_lrs_match else "LR lines show encoder and projector groups."
    fig.text(.10, .032, f"{gradient} {lr}", fontsize=9, color="#465a70")
    save_figure(fig, output, "training-diagnostics")


def momentum_loss(runs, output):
    curves = {}
    for seed in (0, 1):
        run = runs / f"momentum-queue-scratch-s{seed}-v1"
        if (run / "panel/scores-exploration.json").is_file():
            curves[seed], _ = training_records(run, "G", "momentum_queue_dcl", seed)
    if not curves:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.3), sharey=True)
    fig.suptitle("Orthrus momentum-teacher training loss", x=.09, ha="left", fontsize=15)
    axes[0].set_ylabel("G training loss")
    for ax, (field, divisor, label) in zip(axes, (("step", 1, "Optimizer steps"),
                                               ("main_loop_elapsed_seconds", 60, "Main-program elapsed time (min)")),
                                             strict=True):
        style(ax)
        ax.set_xlabel(label)
        for seed, rows in curves.items():
            color = ("#596629", "#806547")[seed]
            ax.plot([row[field] / divisor for row in rows], [row["training_loss"] for row in rows],
                    color=color, label=f"Training seed {seed}")
            anchor = next(row for row in rows if row["step"] == ANCHOR)
            ax.scatter(anchor[field] / divisor, anchor["training_loss"], color=color, zorder=3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save_figure(fig, output, "g-training-loss")


def historical_figure(source, output):
    with source.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    heartbeat = [row for row in rows if row["elapsed_source"] == "heartbeat"]
    budget = 1800
    budget_ref = max((row for row in heartbeat if float(row["elapsed_seconds"]) <= budget),
                     key=lambda row: float(row["elapsed_seconds"]))
    warmup = next(row for row in heartbeat if int(row["optimizer_step"]) == WARMUP)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.0), sharey=True)
    fig.suptitle("Historical Orthrus pretraining loss", x=.09, y=.96, ha="left", fontsize=15)
    for i, (ax, points) in enumerate(zip(axes, (rows, heartbeat), strict=True)):
        style(ax)
        field, divisor = ("optimizer_step", 1) if i == 0 else ("elapsed_seconds", 60)
        xx = [float(row[field]) / divisor for row in points]
        ax.plot(xx, [float(row["training_loss"]) for row in points], color="#304561", alpha=.55, lw=.8,
                label="Training loss")
        validation = [row for row in points if row["validation_loss"]]
        ax.scatter([float(row[field]) / divisor for row in validation],
                   [float(row["validation_loss"]) for row in validation], color="#b14721", s=18, label="Internal validation loss")
        ax.axvline(float(warmup[field]) / divisor, ls="--", color="#06766e", linewidth=.9)
        if i == 1:
            ax.axvline(budget / divisor, ls=":", color="#566778", linewidth=.95)
        ax.set_xlabel("Optimizer steps" if i == 0 else "Recorded heartbeat elapsed time (min)")
    axes[0].set_ylabel("Loss")
    axes[0].legend(frameon=False, loc="upper right")
    fig.subplots_adjust(left=.09, right=.97, bottom=.22, top=.86, wspace=.13)
    label = f'At 30 min the last logged heartbeat was step {int(budget_ref["optimizer_step"]):,} at {float(budget_ref["elapsed_seconds"]) / 60:.2f} min.'
    fig.text(.09, .075, f'{label} Warm-up ended at step 2,000 ({float(warmup["elapsed_seconds"]) / 60:.2f} min).', fontsize=9, color="#465a70")
    fig.text(.09, .040, "The time panel uses recorded heartbeats only.", fontsize=9, color="#465a70")
    save_figure(fig, output, "historical-training-loss")
    return {"training_loss_observations": len(rows), "wall_heartbeat_observations": len(heartbeat),
            "budget_seconds": budget, "last_heartbeat_at_budget_step": int(budget_ref["optimizer_step"]),
            "last_heartbeat_at_budget_seconds": float(budget_ref["elapsed_seconds"]), "warmup_step": WARMUP,
            "warmup_end_heartbeat_seconds": float(warmup["elapsed_seconds"]), "source_sha256": sha(source)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE.parent / "runs")
    parser.add_argument("--output", type=Path, default=HERE / "report")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    records, summary = {}, {}
    for arm, (job, _, objective) in ARMS.items():
        records[arm], summary[arm] = training_records(args.runs / job, arm, objective)
    screen_figure(records, summary, args.output)
    momentum_loss(args.runs, args.output)
    historical = historical_figure(WORK / "autoresearch/history/orthrus-training-history.csv", args.output)
    rows = [record for points in records.values() for record in points]

    def export(handle):
        table = csv.DictWriter(handle, fieldnames=list(rows[0]))
        table.writeheader()
        table.writerows(rows)

    write_temporary(args.output / "training-diagnostics.csv", export)
    atomic_json(args.output / "training-diagnostics.json", {"training_seed": 0, "evaluation_anchor_step": ANCHOR,
                "warmup_end_step": WARMUP, "runs": summary, "historical_training_loss": historical})


if __name__ == "__main__":
    main()
