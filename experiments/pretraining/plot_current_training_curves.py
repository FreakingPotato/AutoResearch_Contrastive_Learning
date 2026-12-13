"""Render raw training points from complete, validated checkpoint lineages."""

import argparse
import csv
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from panel_common import HERE, atomic_json, load_json
from report import write_temporary


ROOT = HERE.parent
STEM = "current-training-curves"
WARMUP = 2000
METHOD_GROUPS = {"B0": "dual", "A": "dual", "D": "dual", "E": "dual", "B": "joint", "F": "joint", "G": "queue"}
COLORS = {"B0": "#304561", "A": "#06766e", "B": "#b14721", "D": "#7352a4",
          "E": "#497524", "F": "#9c507f", "G": "#097bb1"}
FIELDS = (
    "chain", "method", "training_seed", "loss_family", "objective", "run", "step",
    "segment_main_elapsed_seconds", "segment_training_loop_seconds",
    "cumulative_checkpoint_main_elapsed_seconds", "cumulative_training_loop_seconds",
    "training_loss", "preclip_full_gradient_l2", "encoder_gradient_l2", "encoder_lr", "projector_lr",
    "pairs", "effective_positions", "ortholog_pairs", "scored_checkpoint",
)


def evidence(root):
    sys.path.insert(0, str(root))
    from adaptive_evidence import METHOD_ENTRY, audit_stage, checkpoint_receipt, file_sha, json_receipt, require

    plan_path, state_path = root / "trials.json", root / "trials.state.json"
    panel_path = root / "evaluation/panel.json"
    plan, plan_hash = json_receipt(plan_path)
    state, state_hash = json_receipt(state_path)
    panel, panel_hash = json_receipt(panel_path)
    require(panel_hash == plan["panel_sha256"]
            and file_sha(root / "evaluation/validation_probe.py") == plan["probe_source_sha256"],
            "The validation-panel sources differ from the live plan.")
    entries = {entry: method for method, entry in METHOD_ENTRY.items() if method in METHOD_GROUPS}
    jobs = {job["id"]: job for job in plan["jobs"]
            if job.get("entry") in entries and job.get("seed") in (0, 1)}
    stages, visiting, stage_rows, segment_sources = {}, set(), {}, {}

    def file_ref(path):
        return {"file": path.relative_to(root).as_posix(), "sha256": file_sha(path)}

    def inspect(name):
        if name in stages:
            return stages[name]
        require(name not in visiting, f"Parent cycle at {name}.")
        visiting.add(name)
        job = jobs[name]
        status = state.get("jobs", {}).get(name, {})
        require(status.get("status") == "complete", f"Required scored predecessor is incomplete: {name}.")
        parent_name = job.get("parent")
        parent = inspect(parent_name) if parent_name else None
        item = audit_stage(root, plan, panel, job, status, stages)
        run = root / "runs" / name
        summary_path, manifest_path, log_path = (run / filename for filename in ("summary.json", "run.json", "metrics.jsonl"))
        summary, manifest = load_json(summary_path), item.manifest
        end = item.actual_step
        start = parent.actual_step if parent else 0
        score_progress = checkpoint_receipt(item.checkpoint)["progress"]
        final_path = run / "final.ckpt"
        final = checkpoint_receipt(final_path)
        final_progress = final["progress"]
        require(summary["status"] == "finished" and summary["checkpoint"] == "final.ckpt"
                and end <= final["step"] == final["progress_step"] == final["scheduler_step"] == summary["step"]
                and final["encoder_sha256"] == summary["encoder"]["sha256"]
                and final_progress["train_seconds"] == summary["train_seconds"],
                f"Incomplete or mismatched terminal summary at {name}.")
        require(manifest["scheduler"]["warmup_steps"] == WARMUP
                and item.stage_seconds == score_progress["elapsed_seconds"]
                and item.train_seconds == score_progress["train_seconds"],
                f"Scored checkpoint clocks or warmup differ at {name}.")
        if parent:
            parent_progress = checkpoint_receipt(parent.checkpoint)["progress"]
            lineage = manifest["continuation"]
            require(job["parent_step"] == start and lineage["parent_progress"] == parent_progress
                    and Path(lineage["parent_checkpoint"]).resolve() == parent.checkpoint,
                    f"Saved parent clock, cursor or source differs at {name}.")
            require(parent.job["entry"] == job["entry"] and parent.job["seed"] == job["seed"],
                    f"Parent method or seed differs at {name}.")

        records = [json.loads(line) for line in log_path.read_text().splitlines()]
        starts = [row for row in records if row["status"] == "starting"]
        expected_encoder = parent.encoder_sha if parent else manifest["initial_encoder_sha256"]
        require(starts and starts[0]["step"] == start and starts[0]["loaded_encoder_sha256"] == expected_encoder
                and starts[-1]["step"] == summary["attempt_start_step"]
                and all(start <= row["step"] <= final["step"] for row in starts),
                f"No recorded load of the expected encoder at {name}.")
        rows = {}
        for row in records:
            if row["status"] == "starting":
                rows = {step: point for step, point in rows.items() if step <= row["step"]}
                continue
            if row["status"] != "training" or not start < row["step"] <= end:
                continue
            step = row["step"]
            require(step not in rows, f"Duplicate training point at {name}:{step}.")
            loss, grad, encoder_grad = (row[key] for key in ("loss_mean_ranks", "full_grad_l2", "encoder_grad_l2"))
            elapsed, trained = row["elapsed_seconds"], row["train_seconds"]
            lr = row["lr"]
            require(len(lr) == 2 and all(math.isfinite(value) for value in (loss, grad, elapsed, trained, *lr))
                    and grad > 0 and (encoder_grad is None or math.isfinite(encoder_grad) and encoder_grad > 0)
                    and all(value >= 0 for value in lr),
                    f"Invalid logged loss, gradient, or clock at {name}:{step}.")
            if step == end:
                require(trained == item.train_seconds and all(row[key] == score_progress[key]
                        for key in ("pairs", "nt", "ortho")), f"Checkpoint and final recorded point differ at {name}.")
                elapsed = item.stage_seconds
            rows[step] = {
                "run": name, "step": step, "segment_main_elapsed_seconds": elapsed,
                "segment_training_loop_seconds": trained, "training_loss": loss,
                "preclip_full_gradient_l2": grad, "encoder_gradient_l2": encoder_grad,
                "encoder_lr": lr[0], "projector_lr": lr[1], "pairs": row["pairs"],
                "effective_positions": row["nt"], "ortholog_pairs": row["ortho"], "scored_checkpoint": step == end,
            }
        require(end in rows, f"Missing real training metrics at the scored endpoint of {name}.")
        ordered = [rows[step] for step in sorted(rows)]
        for key in ("segment_main_elapsed_seconds", "segment_training_loop_seconds"):
            values = [row[key] for row in ordered]
            require(values[0] > 0 and all(a < b for a, b in zip(values, values[1:])),
                    f"Training clocks are not monotone in {name}.")
        clocks = ("elapsed_seconds", "train_seconds")
        tail = {key: final_progress[key] - score_progress[key] for key in (*clocks, "pairs", "nt", "ortho")}
        require(all(value >= 0 for value in tail.values()), f"Discarded tail counters decrease at {name}.")
        stage_rows[name] = ordered
        segment_sources[name] = {
            "run": name, "parent_run": parent_name, "start_step": start, "scored_step": end,
            "scored_checkpoint": file_ref(item.checkpoint), "final_checkpoint": file_ref(final_path),
            "validation_receipt": file_ref(run / "panel/scores-exploration.json"),
            "run_manifest": file_ref(manifest_path), "training_summary": file_ref(summary_path),
            "training_metrics": file_ref(log_path), "scored_checkpoint_progress": score_progress,
            "discarded_tail": {"from_step": end, "to_step": final["step"], "optimizer_steps": final["step"] - end,
                               **tail},
        }
        stages[name] = item
        visiting.remove(name)
        return item

    for name in jobs:
        if state.get("jobs", {}).get(name, {}).get("status") == "complete":
            inspect(name)
    require(stages, "No completed validation-backed training curves.")
    ancestors = {item.job["parent"] for item in stages.values() if item.job.get("parent")}
    curves = []
    for leaf in stages.values():
        if leaf.job["id"] in ancestors:
            continue
        chain = [leaf]
        while chain[-1].job.get("parent"):
            chain.append(stages[chain[-1].job["parent"]])
        chain.reverse()
        method, seed = entries[leaf.job["entry"]], leaf.job["seed"]
        name = leaf.job["id"]
        accum_main = accum_train = 0
        points = []
        for item in chain:
            for row in stage_rows[item.job["id"]]:
                points.append({
                    "chain": name, "method": method, "training_seed": seed, "loss_family": METHOD_GROUPS[method],
                    "objective": item.manifest["loss"]["type"], **row,
                    "cumulative_checkpoint_main_elapsed_seconds": accum_main + row["segment_main_elapsed_seconds"],
                    "cumulative_training_loop_seconds": accum_train + row["segment_training_loop_seconds"],
                })
            accum_main += item.stage_seconds
            accum_train += item.train_seconds
        require(points[-1]["cumulative_checkpoint_main_elapsed_seconds"] == accum_main
                and points[-1]["cumulative_training_loop_seconds"] == accum_train,
                f"Terminal accumulated clock differs at {name}.")
        curves.append({"chain": name, "method": method, "training_seed": seed, "loss_family": METHOD_GROUPS[method],
                       "segments": [segment_sources[item.job["id"]] for item in chain], "points": points})
    return {"scope": "Training-seed 0 and 1 checkpoint lineages with complete exact-step exploration validation.",
            "clock_basis": "Accumulated only along the scored parent chain. Terminal clocks are read from the checkpoint.",
            "points_basis": "Recorded training diagnostics. No resampling or smoothing.",
            "plan_sha256": plan_hash, "queue_state_sha256": state_hash, "validation_panel_sha256": panel_hash,
            "probe_source_sha256": plan["probe_source_sha256"], "warmup_end_step": WARMUP,
            "plot_source_sha256": file_sha(Path(__file__)), "curves": curves}


def render(snapshot, out):
    from plot_performance import plt
    from matplotlib.lines import Line2D

    data = load_json(snapshot)
    curves = data["curves"]
    plt.rcParams["svg.hashsalt"] = STEM
    plt.rcParams["path.simplify"] = False
    fig = plt.figure(figsize=(13, 7.7), facecolor="white")
    grid = fig.add_gridspec(2, 6, left=.075, right=.97, top=.85, bottom=.11, hspace=.52, wspace=1.0)
    losses = {key: fig.add_subplot(grid[0, index * 2:index * 2 + 2])
              for index, key in enumerate(("dual", "joint", "queue"))}
    gradient = fig.add_subplot(grid[1, :3])
    lr = fig.add_subplot(grid[1, 3:])
    fig.suptitle("Orthrus training through validated checkpoints", x=.075, y=.971, ha="left", fontsize=18)
    max_step = max(row["points"][-1]["step"] for row in curves)
    for ax in (*losses.values(), gradient, lr):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#9aaabc")
        ax.grid(axis="y", color="#dce4ed", linewidth=.7)
        ax.axvline(WARMUP, linestyle=":", color="#697888", linewidth=1, zorder=0)
        ax.set_xlim(0, max(2100, round(max_step * 1.04)))
        ax.set_xlabel("Optimizer step")
    for key, title in (("dual", "Dual log-sum-exp"), ("joint", "Joint log-sum-exp"), ("queue", "Momentum teacher and FIFO")):
        losses[key].set_title(title, loc="left", fontsize=11)
        losses[key].set_ylabel("Training loss")
        if not any(curve["loss_family"] == key for curve in curves):
            losses[key].set_yticks([])
            losses[key].text(.5, .5, "No validated checkpoint", transform=losses[key].transAxes,
                             ha="center", va="center", color="#465a70", fontsize=9)
    gradient.set_title("Full model gradient", loc="left", fontsize=11)
    gradient.set_ylabel("L2 norm before clipping")
    gradient.set_yscale("log")
    lr.set_title("AdamW learning rate", loc="left", fontsize=11)
    lr.set_ylabel("Learning rate")
    lr.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    lr.text(WARMUP, .98, "Warmup ends", transform=lr.get_xaxis_transform(),
            rotation=90, va="top", ha="right", fontsize=8, color="#465a70")

    for curve in curves:
        color = COLORS[curve["method"]]
        seed = curve["training_seed"]
        line = "-" if seed == 0 else "--"
        x = [row["step"] for row in curve["points"]]
        for axis, field in ((losses[curve["loss_family"]], "training_loss"), (gradient, "preclip_full_gradient_l2"),
                            (lr, "encoder_lr")):
            y = [row[field] for row in curve["points"]]
            axis.plot(x, y, color=color, linestyle=line, linewidth=1.05, alpha=.83)
        if any(row["encoder_lr"] != row["projector_lr"] for row in curve["points"]):
            lr.plot(x, [row["projector_lr"] for row in curve["points"]], color=color,
                    linestyle=line, linewidth=1.05, alpha=.5)
    methods = sorted({curve["method"] for curve in curves}, key=lambda method: list(METHOD_GROUPS).index(method))
    marks = [Line2D([], [], color=COLORS[method], label=method) for method in methods]
    marks += [Line2D([], [], color="#465a70", linestyle=line, label=f"Training seed {seed}")
              for seed, line in ((0, "-"), (1, "--")) if any(c["training_seed"] == seed for c in curves)]
    fig.legend(handles=marks, loc="upper left", bbox_to_anchor=(.075, .919), ncol=len(marks),
               frameon=False, borderaxespad=0, columnspacing=1.35)
    fig.text(.075, .033, "Lines connect raw logged observations along each saved parent chain.",
             fontsize=9, color="#465a70")
    for extension, metadata in (("png", {"Software": "Matplotlib"}), ("svg", {"Date": None})):
        path = out / f"{STEM}.{extension}"
        with NamedTemporaryFile(dir=out, delete=False) as handle:
            temporary = Path(handle.name)
            try:
                fig.savefig(handle, format=extension, dpi=160, facecolor="white", metadata=metadata)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=HERE / "report")
    parser.add_argument("--render-snapshot", type=Path)
    args = parser.parse_args()
    if args.render_snapshot:
        render(args.render_snapshot, args.out)
        return
    args.out.mkdir(parents=True, exist_ok=True)
    data = evidence(ROOT)
    snapshot = args.out / f"{STEM}.json"
    atomic_json(snapshot, data)

    def csv_data(handle):
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(point for curve in data["curves"] for point in curve["points"])

    write_temporary(args.out / f"{STEM}.csv", csv_data)
    subprocess.run(
        [str(HERE / ".plot-env/bin/python"), "-B", str(Path(__file__)), "--render-snapshot", str(snapshot),
         "--out", str(args.out)],
        env={**os.environ, "MPLCONFIGDIR": str(HERE / ".plot-cache")}, check=True,
    )
    print(json.dumps({"curves": len(data["curves"]), "points": sum(len(c["points"]) for c in data["curves"]),
                      "scored_steps": {c["chain"]: c["points"][-1]["step"] for c in data["curves"]}}))


if __name__ == "__main__":
    main()
