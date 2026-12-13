"""Prepare the reviewed, budget-gated B0/G/G-resume diagnostic for two RTX 3090s."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
from time import monotonic, sleep

from adaptive_evidence import METHOD_ENTRY, restore_step, stage_id
from adaptive_planner import Schedule
from e_gpu_gate import (
    HERE, INDEX, PLAN, PYTHON, ROOT, STATE, atomic_json, check_reservation, checkpoint, cleanup_arm,
    compute_apps, descendants, is_sha, load_json, probe_window, require, same_window, selected_devices,
    sha, subreaper, utc,
)

OUT = HERE / "diagnostics/G-preflight"
CPU_RECEIPT = HERE / "diagnostics/G-cpu.json"
WORKER = HERE / "g_gpu_gate_worker.py"
CHECKER = HERE / "check_g_gpu_gate.py"
HANDOFF = HERE / "finalizer-ready.json"
POLICY_ARCHIVE = Path("diagnostics/G-gate-sources")
POLICY_FILES = ("adaptive_planner.py", "adaptive_evidence.py", "scheduler-plan.md")
DEADLINE = datetime.fromisoformat("2026-12-16T00:50:07+00:00")
EXPECTED_SOURCES = {
    "train.py": "148e7950d5518fcd78dfe4a16c04ccaab912d26266c088e6ffa9e5bae9d7fb40",
    "momentum_queue_g.py": "417b8df7caff2c3683cd29b6e4368477d354d3e143965ea15534d3f9ec3e1208",
    "check_momentum_queue_g.py": "e05b7192d45d2bbbfc864fbe528d8a52f7da82781accf2282eb38e4dfe2c5a9c",
    "G-protocol.md": "28b8e73dafc10268f3c7b1063aca2c9e200aa1255639f27440b8abf453f121cf",
    "baseline-sources.sha256": "153b2dd705a6686314e173c338238029595f285edc26bed63bac037300cd0ebb",
    "e_gpu_gate.py": "966bcb37341449b3ff26aa62d4563873035648ab4001373f784b426077b84c96",
    "adaptive_planner.py": "770d449878a68fc7669965e40e5cdc9000735ce018ef286639e3ea35001510fa",
    "adaptive_evidence.py": "ca532fcb821fd7a4d3b1d3b532457d1ab95e521d83f6885fa84ef2c439c6d5db",
    "scheduler-plan.md": "7874f6b3e24ee4cf1d2e68052edaa3fdafed52eea52cbeff220cb33cc45eb45a",
}
CPU_SHA = "5d78adeb1310cca99b8a7c7144d150a0f1192fded9c8a30b96ee68e947310923"
INDEX_SHA = "d2f91e33f84822f6a35ec2a4d4a2321d52919bb43c14f6873279a337fb8ed783"
ARM_NAMES = ("B0", "G", "resumed_G")
DEVICES, END, WARM, SAVE_STEP = 2, 84, 66, 64
ARM_SECONDS, EXIT_SECONDS, TOTAL_SECONDS = 240, 20, 825
JOB_SECONDS, FINAL_SECONDS = 2820, 21_600
MAINLINE_PER_ARM, SCREENING_G = 20, 6
GIB = 1024**3
ORDINARY_DISK, G_DISK = GIB // 2, 5 * GIB // 8
FINAL_DISK, DIAGNOSTIC_DISK = 8 * GIB, 5 * GIB // 2
CAPACITY = 4096
TIMED_LIMIT = 33.6
COMPARABLE = (
    "index", "index_manifest_sha256", "corpus_audit", "initialization", "initial_encoder_sha256",
    "model", "projector", "optimizer", "scheduler", "data", "world_size", "precision", "torch_version",
    "target_steps", "wall_seconds",
)


def live_inputs():
    for name, expected in EXPECTED_SOURCES.items():
        require(sha(HERE / name) == expected, f"Reviewed source changed: {name}")
    require(sha(CPU_RECEIPT) == CPU_SHA, "G CPU receipt SHA differs")
    cpu = load_json(CPU_RECEIPT)
    require(cpu["status"] == "passed" and len(cpu["ranks"]) == DEVICES
            and all(row["restore"]["bitwise_equal_cpu"] for row in cpu["ranks"]),
            "G CPU evidence did not pass the expected two-rank test")
    for name in ("momentum_queue_g.py", "check_momentum_queue_g.py", "G-protocol.md", "baseline-sources.sha256"):
        require(cpu["sources"][name] == EXPECTED_SOURCES[name], f"CPU provenance differs for {name}")
    require(cpu["index_manifest_sha256"] == sha(INDEX.with_suffix(".json")) == INDEX_SHA,
            "G pair-index manifest SHA differs")
    for line in (HERE / "baseline-sources.sha256").read_text().splitlines():
        expected, name = line.split()
        require(cpu["sources"].get(name) == expected == sha(ROOT / "work" / name),
                f"Frozen baseline dependency changed: {name}")
    historical_sources = {name: EXPECTED_SOURCES[name] for name in POLICY_FILES}
    manifest = POLICY_ARCHIVE / "sources.sha256"
    inventory = "".join(f"{expected}  {name}\n" for name, expected in historical_sources.items()).encode()
    require((HERE / manifest).read_bytes() == inventory, "Historical G policy manifest differs")
    for name, expected in historical_sources.items():
        require(sha(HERE / POLICY_ARCHIVE / name) == expected, f"Historical G policy archive differs: {name}")
    return {
        "sources": {**EXPECTED_SOURCES, Path(__file__).name: sha(Path(__file__)),
                    WORKER.name: sha(WORKER), CHECKER.name: sha(CHECKER)},
        "historical_policy_archive": {"manifest": manifest.as_posix(), "manifest_sha256": sha256(inventory).hexdigest(),
                                      "sources": historical_sources},
        "cpu_receipt_sha256": CPU_SHA, "index_manifest_sha256": INDEX_SHA,
        "initial_encoder_sha256": cpu["online_export"]["loader_info"]["encoder_sha256"],
    }


def budget(snapshot, free_bytes, diagnostics_used=0, gate_seconds=TOTAL_SECONDS, handoff=False):
    require(snapshot.job_budget == JOB_SECONDS and datetime.fromisoformat(snapshot.plan["deadline_utc"]) == DEADLINE,
            "Live deadline or per-job budget differs from the G protocol")
    pending = snapshot.pending
    pending_cost = sum(snapshot.pending_cost(job) for job in pending)
    remaining = (DEADLINE - snapshot.now).total_seconds() - FINAL_SECONDS - pending_cost
    uncommitted = {method: snapshot.uncommitted_screening(method) for method in ("D", "E", "F")}
    uncommitted_count = sum(map(len, uncommitted.values()))
    g_pending = sum(job.get("entry") == "momentum_queue_g.py" for job in pending)
    ordinary_pending = len(pending) - g_pending
    ordinary_slots = ordinary_pending + uncommitted_count + MAINLINE_PER_ARM
    g_slots = g_pending + MAINLINE_PER_ARM + SCREENING_G
    required_seconds = JOB_SECONDS * (uncommitted_count + 2 * MAINLINE_PER_ARM + SCREENING_G) + gate_seconds
    research_disk = FINAL_DISK + ORDINARY_DISK * ordinary_slots + G_DISK * g_slots
    diagnostic_disk = max(0, DIAGNOSTIC_DISK - diagnostics_used)
    required_bytes = research_disk + diagnostic_disk
    original_pending = [
        job["id"] for job in pending if job.get("entry") in METHOD_ENTRY.values()
        and restore_step(job, snapshot.plan) <= 2700
    ]
    broken_control = [
        name for seed in (0, 1) for step in (900, 1800, 2700)
        if (name := stage_id("B0", seed, step)) not in snapshot.jobs
        or (snapshot.done(name) and name not in snapshot.evidence)
    ]
    terminal = handoff or snapshot.plan.get("adaptive_ranking") is not None or not original_pending or bool(broken_control)
    terminal |= any(job.get("entry") == "momentum_queue_g.py" for job in snapshot.jobs.values())
    blockers = []
    if terminal:
        blockers.append("Original comparisons settled, ranking frozen, G already present, or a required B0 stage unavailable")
    if remaining < required_seconds:
        blockers.append("Insufficient conservative research time")
    if free_bytes < required_bytes or diagnostics_used > DIAGNOSTIC_DISK:
        blockers.append("Insufficient actual disk for training and diagnostics")
    return {
        "time_utc": snapshot.now.isoformat(), "plan_sha256": snapshot.plan_sha,
        "pending_jobs": [job["id"] for job in pending], "pending_cost_seconds": pending_cost,
        "original_comparison_jobs_pending": original_pending, "broken_control_stages": broken_control,
        "uncommitted_original_jobs": uncommitted, "remaining_after_reserve_and_pending_seconds": remaining,
        "required_seconds": required_seconds, "ordinary_disk_slots": ordinary_slots, "g_disk_slots": g_slots,
        "available_bytes": free_bytes, "required_bytes": required_bytes, "research_required_bytes": research_disk,
        "diagnostic_bytes_already_used": diagnostics_used, "terminal": terminal, "blockers": blockers,
    }


def allocated_bytes(directory):
    inodes, total = set(), 0
    for path in directory.rglob("*"):
        if not path.is_symlink() and path.is_file():
            info = path.stat()
            inode = info.st_dev, info.st_ino
            if inode not in inodes:
                inodes.add(inode)
                total += info.st_blocks * 512
    return total


def live_budget(out, gate_seconds=TOTAL_SECONDS):
    # Snapshot the existing read-only planner inputs. A concurrent append is retried.
    for _ in range(3):
        before = PLAN.read_bytes()
        try:
            current = Schedule(HERE, PLAN, STATE, datetime.now(timezone.utc))
        except (ValueError, KeyError):
            if PLAN.read_bytes() == before:
                raise
            continue
        if PLAN.read_bytes() == current.plan_bytes:
            used = allocated_bytes(out) if out.is_dir() else 0
            return current, budget(current, shutil.disk_usage(out.parent).free, used, gate_seconds, HANDOFF.exists())
    raise RuntimeError("The live plan changed during all budget snapshot attempts")


def command(out, arm):
    result = [
        str(PYTHON), "-B", "-m", "torch.distributed.run", "--standalone", "--nproc-per-node=2",
        str(WORKER), arm, "--index", str(INDEX), "--seed", "0", "--steps", str(END),
        "--seconds", str(ARM_SECONDS), "--out", str(out / arm),
        "--save-every", str(SAVE_STEP if arm == "B0" else END + 1),
    ]
    if arm == "G":
        result += ["--snapshot-step", "0", "--snapshot-step", str(SAVE_STEP)]
    if arm != "B0":
        result += ["--trace-inputs"]
    if arm == "resumed_G":
        result += ["--parent", str(out / "resume-parent.ckpt")]
    return result


def prepare_resume(out):
    source = out / "G" / "step-00064.ckpt"
    target = out / "resume-parent.ckpt"
    require(not target.exists(), "An independent G parent copy already exists")
    shutil.copyfile(source, target)
    digest = sha(source)
    require(not target.samefile(source) and sha(target) == digest, "G parent copy SHA differs")
    return {"path": str(target.resolve()), "source_sha256": digest, "step": SAVE_STEP}


def run_arm(out, arm, devices, total_end):
    path = out / arm
    path.mkdir()
    environment = {
        **os.environ, "CUDA_VISIBLE_DEVICES": "0,1", "PYTHONDONTWRITEBYTECODE": "1",
        "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
        "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1", "CUDA_CACHE_PATH": str(ROOT / "work/cuda-cache"),
    }
    tracked, peak_rss = {}, 0
    started = monotonic()
    soft_end = min(started + ARM_SECONDS, total_end - EXIT_SECONDS)
    record = {"command": command(out, arm), "started_at": utc()}
    require(soft_end >= started + ARM_SECONDS, f"Insufficient 240+20 second window for {arm}")
    check_reservation(devices, tracked)
    with (path / "launch.log").open("x") as log:
        launcher = subprocess.Popen(record["command"], env=environment, cwd=ROOT, stdout=log,
                                    stderr=subprocess.STDOUT, start_new_session=True)
        try:
            while launcher.poll() is None:
                remaining = soft_end - monotonic()
                require(remaining > 0, f"{arm} reached its 240 second execution cap")
                current = descendants(os.getpid())
                for pid, entry in current.items():
                    tracked.setdefault(pid, entry)
                peak_rss = max(peak_rss, sum(row["rss_bytes"] for row in current.values()))
                # E v2 may use two five-second NVML queries if a tracked rank just exited.
                if remaining > 10:
                    check_reservation(devices, tracked)
                sleep(min(0.5, max(0.0, soft_end - monotonic())))
            record["exit_code"] = launcher.returncode
            require(launcher.returncode == 0 and monotonic() <= soft_end,
                    f"{arm} did not finish under its cap. See {path / 'launch.log'}")
        finally:
            stopped = monotonic()
            try:
                cleanup_arm(launcher, tracked)
            finally:
                record.update(launcher_pid=launcher.pid, execution_seconds=stopped - started,
                              cleanup_seconds=monotonic() - stopped, finished_at=utc(),
                              peak_sampled_process_tree_rss_bytes=peak_rss,
                              processes=[{key: item[key] for key in ("pid", "identity", "pgid", "sid")}
                                         for item in tracked.values()])
                atomic_json(path / "process.json", record)
    require(record["cleanup_seconds"] <= EXIT_SECONDS, f"{arm} exceeded its process cleanup allowance")
    check_reservation(devices, tracked)
    return record


def wait_for_reservation(out, provenance, status):
    import torch

    while datetime.now(timezone.utc) < DEADLINE:
        schedule, available = live_budget(out)
        status.update(budget=available, updated_at_utc=utc())
        atomic_json(out / "receipt.json", status)
        require(not available["terminal"], available["blockers"][0] if available["blockers"] else "G window closed")
        if available["blockers"]:
            sleep(15)
            continue
        first = probe_window(schedule.state, schedule.plan)
        if first is None or compute_apps():
            sleep(2)
            continue
        current, confirmed_budget = live_budget(out)
        if confirmed_budget["blockers"]:
            sleep(2)
            continue
        confirmed = probe_window(current.state, current.plan)
        if not same_window(first, confirmed):
            sleep(2)
            continue
        require(live_inputs() == provenance, "G gate sources changed before reservation")
        devices = selected_devices()
        if compute_apps() or not same_window(confirmed, probe_window(load_json(STATE), load_json(PLAN))):
            sleep(2)
            continue
        started = monotonic()
        signal.setitimer(signal.ITIMER_REAL, TOTAL_SECONDS)
        reservation = [torch.empty(1, device=f"cuda:{index}") for index in range(DEVICES)]
        check_reservation(devices)
        current, reserved_budget = live_budget(out)
        require(not reserved_budget["blockers"], f"G budget closed during reservation: {reserved_budget['blockers']}")
        final = probe_window(current.state, current.plan)
        require(same_window(confirmed, final), "Confirmed CPU probe changed during CUDA reservation")
        status.update(budget_at_reservation=reserved_budget, window={**final, "device_uuids": sorted(devices),
                                                                     "reservation_at_utc": utc()})
        return reservation, devices, started
    raise TimeoutError("No G gate window opened before the research deadline")


def verify_arm(out, arm, provenance):
    path = out / arm
    process_result = load_json(path / "process.json")
    require(process_result["exit_code"] == 0 and process_result["execution_seconds"] <= ARM_SECONDS
            and process_result["cleanup_seconds"] <= EXIT_SECONDS
            and process_result["peak_sampled_process_tree_rss_bytes"] > 0, f"{arm} process did not pass its cap")
    manifest, summary = (load_json(path / filename) for filename in ("run.json", "summary.json"))
    start = SAVE_STEP if arm == "resumed_G" else 0
    require(summary["checkpoint"] == "final.ckpt" and summary["status"] == "finished"
            and summary["stop_reason"] == "target_steps" and summary["step"] == END
            and summary["attempt_start_step"] == start, f"{arm} did not finish its assigned interval")
    final_path = path / "final.ckpt"
    final = checkpoint(final_path)
    require(all(manifest.get(key) == value for key, value in final["metadata"].items())
            and manifest["index_manifest_sha256"] == provenance["index_manifest_sha256"]
            and manifest["initialization"] == {"type": "from_scratch", "seed": 0}
            and manifest["initial_encoder_sha256"] == provenance["initial_encoder_sha256"]
            and final["global_step"] == END, f"{arm} source or manifest provenance differs")
    if arm != "B0":
        require(manifest["method"] == "G" and all(
            manifest["sources"].get(name) == provenance["sources"][name]
            for name in ("momentum_queue_g.py", "G-protocol.md", "baseline-sources.sha256")
        ), f"{arm} did not run the reviewed G source")
    require(all(summary[key] == final["progress"][key] for key in ("pairs", "nt", "ortho", "train_seconds")),
            f"{arm} final counters differ from its checkpoint")
    encoder = summary["encoder"]
    grad = summary["last_logged_encoder_grad_l2"]
    require(final["encoder"] == encoder and is_sha(encoder["sha256"]) and encoder["changed_elements"] > 0
            and summary["per_rank_final_encoder_sha256"] == [encoder["sha256"]] * DEVICES
            and encoder["sha256"] != provenance["initial_encoder_sha256"]
            and math.isfinite(encoder["relative_delta_l2"]) and encoder["relative_delta_l2"] > 0
            and math.isfinite(grad) and grad > 0, f"{arm} lacks an online update on both ranks")
    require(len(final["optimizer"]["state"]) == 79 and all(
        state["step"].item() == END for state in final["optimizer"]["state"].values()
    ), f"{arm} optimizer did not update its expected 79 parameter tensors")
    records = [json.loads(line) for line in (path / "metrics.jsonl").read_text().splitlines()]
    starts = [row for row in records if row["status"] == "starting"]
    require(len(starts) == 1 and starts[0]["step"] == start and is_sha(starts[0]["loaded_encoder_sha256"]),
            f"{arm} startup lineage missing")
    training = {row["step"]: row for row in records if row["status"] == "training"}
    require(END in training and all(
        math.isfinite(row["loss_mean_ranks"]) and math.isfinite(row["full_grad_l2"]) and row["full_grad_l2"] > 0
        for row in training.values()
    ), f"{arm} lacks finite training metrics")
    ranks = [load_json(path / f"rank-{rank}.json") for rank in range(DEVICES)]
    expected_steps = {str(index) for index in range(start + 1, END + 1)}
    for rank, row in enumerate(ranks):
        require(row["rank"] == rank and row["first_step"] == start and row["last_step"] == END
                and set(row["steps"]) == expected_steps, f"{arm} rank {rank} missing per-step evidence")
        for peak in (row["warm_resources"], row["timed_and_exit_resources"]):
            require(peak["peak_reserved_bytes"] >= peak["peak_allocated_bytes"] > 0
                    and peak["rank_peak_rss_kib"] > 0, f"{arm} rank {rank} lacks resource measurements")
        for item in row["steps"].values():
            require(is_sha(item["batch"]["v1_data_sha256"]) and all(
                math.isfinite(item[key]) and item[key] > 0
                for key in ("data_seconds", "kernel_seconds", "matched_core_seconds", "main_loop_seconds")
            ) and item["main_loop_seconds"] >= item["matched_core_seconds"], f"{arm} malformed rank timing")
    counted = {key: sum(item["batch"][key] for row in ranks for item in row["steps"].values())
               for key in ("pairs", "nt", "ortho")}
    if start == 0:
        require(all(summary[key] == value for key, value in counted.items()), f"{arm} rank data counters differ")
    return {"manifest": manifest, "summary": summary, "final": final, "ranks": ranks,
            "training": training, "start": starts[0], "process": process_result, "rank_totals": counted,
            "final_sha256": sha(final_path)}


def state_digest(state, prefix=""):
    from g_gpu_gate_worker import g

    # Include parameter registration order used by the frozen trainer and loader.
    params = {name.removeprefix(prefix): value for name, value in state.items() if name.startswith(prefix)}
    return g.parameter_digest(params)["sha256"]


def encoder_state(payload):
    return {name.removeprefix("model."): value for name, value in payload["state_dict"].items()
            if name.startswith("model.")}


def checkpoints_equal(left, right):
    import torch

    if isinstance(left, torch.Tensor):
        return isinstance(right, torch.Tensor) and torch.equal(left, right)
    if isinstance(left, dict):
        return left.keys() == right.keys() and all(checkpoints_equal(left[key], right[key]) for key in left)
    if isinstance(left, (tuple, list)):
        return len(left) == len(right) and all(checkpoints_equal(a, b) for a, b in zip(left, right))
    return left == right


def verify_initial(out, arms, provenance):
    import torch
    from g_gpu_gate_worker import rng_digest

    paths = [out / arm / "step-00000.ckpt" for arm in ("B0", "G")]
    original, contender = (checkpoint(path) for path in paths)
    shared = set(COMPARABLE)
    require(all(original["metadata"][key] == contender["metadata"][key] for key in shared),
            "B0 and G initial data, optimizer, scheduler, precision or architecture differ")
    require(original["metadata"]["loss"]["type"] == "upstream_dcl"
            and contender["metadata"]["loss"]["type"] == "momentum_queue_dcl",
            "Unexpected preflight loss policies")
    for name, payload in zip(("B0", "G"), (original, contender)):
        require(payload["global_step"] == 0 and not payload["optimizer"]["state"]
                and len(payload["state_dict"]) == 85
                and arms[name]["start"]["loaded_encoder_sha256"] == provenance["initial_encoder_sha256"],
                f"{name} did not begin from the expected initialization and optimizer")
    require(checkpoints_equal(original["state_dict"], contender["state_dict"])
            and checkpoints_equal(contender["state_dict"], contender["teacher"]),
            "B0, G and teacher do not share all 85 initial tensors")
    require(contender["queue"]["length"] == contender["queue"]["pointer"] == contender["queue"]["total"] == 0
            and bool(torch.all(contender["queue"]["gids"] == -1))
            and not bool(contender["queue"]["keys"].any()), "G did not begin with an empty FIFO")
    require([rng_digest(state) for state in original["rng"]] == [rng_digest(state) for state in contender["rng"]],
            "B0 and G initial per-rank RNG states differ")
    return {name: sha(path) for name, path in zip(("B0", "G"), paths)}


def parameter_distance(before, after):
    import torch

    require(before.keys() == after.keys(), "Parameter names differ in the update comparison")
    sum_delta = sum_reference = max_abs = 0.0
    changed = 0
    for name, old in before.items():
        new = after[name]
        delta = new.double() - old.double()
        changed += int(torch.count_nonzero(delta))
        max_abs = max(max_abs, float(delta.abs().max()))
        sum_delta += float(delta.square().sum())
        sum_reference += float(old.double().square().sum())
    require(math.isfinite(sum_delta) and math.isfinite(sum_reference) and sum_reference > 0,
            "Nonfinite or undefined relative L2 comparison")
    return {"changed_elements": changed, "max_abs": max_abs,
            "relative_l2": math.sqrt(sum_delta / sum_reference)}


def verify_g_trace(direct, resumed, warm, parent):
    import torch
    from g_gpu_gate_worker import g, rng_digest

    rows, branch_rows = direct["ranks"], resumed["ranks"]
    parent_encoder = direct["ranks"][0]["snapshots"][str(SAVE_STEP)]["encoder_sha256"]
    require(resumed["manifest"]["parent"] == {"checkpoint": parent["path"], "sha256": parent["source_sha256"],
                                               "step": SAVE_STEP}
            and resumed["start"]["loaded_encoder_sha256"] == parent_encoder,
            "G branch did not load its independent step-64 copy")
    require(checkpoints_equal(warm["state_dict"], resumed["branch_start"]["state_dict"])
            and checkpoints_equal(warm["teacher"], resumed["branch_start"]["teacher"])
            and checkpoints_equal(warm["queue"], resumed["branch_start"]["queue"])
            and checkpoints_equal(warm["optimizer"], resumed["branch_start"]["optimizer"])
            and warm["scheduler"] == resumed["branch_start"]["scheduler"]
            and warm["data_cursor"] == resumed["branch_start"]["data_cursor"]
            == {"algorithm": "pair-stream-v1", "seed": 0, "next_step": SAVE_STEP},
            "G branch model, teacher, FIFO, optimizer, scheduler or data cursor differs from its parent")
    reference_queue = torch.full((CAPACITY,), -1, dtype=torch.int64)
    total = 0
    for step in range(1, END + 1):
        key = str(step)
        direct_step = [row["steps"][key] for row in rows]
        batches = [item["batch"] for item in direct_step]
        gids = [gid for batch in batches for gid in batch["gids"]]
        neg_groups = Counter([*reference_queue[:min(CAPACITY, total)].tolist(), *gids])
        expected = [[min(CAPACITY, total) + len(gids) - neg_groups[gid] for gid in batch["gids"]]
                    for batch in batches]
        for rank, batch in enumerate(batches):
            expected_rows = 9 if rank == 0 and step % 2 == 1 else 39
            require(len(batch["gids"]) == len(batch["types"]) == len(batch["directions"]) == expected_rows
                    and batch["pairs"] == expected_rows and all(gid >= 0 for gid in batch["gids"])
                    and all(value in (0, 1, 2) for value in batch["types"])
                    and is_sha(batch["gid_sha256"]) and is_sha(batch["direction_sha256"])
                    and batch["gid_sha256"] == g.tensor_digest(torch.tensor(batch["gids"], dtype=torch.int64))
                    and batch["direction_sha256"] == g.tensor_digest(torch.tensor(batch["directions"], dtype=torch.bool))
                    and torch.equal(torch.tensor(batch["directions"]), g.directions(0, step - 1, rank, expected_rows)),
                    f"G malformed gid or direction trace at {step}/{rank}")
        record = direct["training"][step]
        require(all(expected[rank] == rank_record["negative_counts"]
                    for rank, rank_record in enumerate(record["rank_steps"]))
                and record["shuffle_sha256"] == g.tensor_digest(g.shuffle_order(0, step - 1, len(gids))),
                f"G effective negatives or shuffle differ at step {step}")
        for offset, gid in enumerate(gids):
            reference_queue[(total + offset) % CAPACITY] = gid
        total += len(gids)
        pointer, length = total % CAPACITY, min(CAPACITY, total)
        digest = g.tensor_digest(reference_queue)
        for rank, item in enumerate(direct_step):
            fields = ("batch", "queue_length", "queue_pointer", "queue_total", "queue_physical_gid_sha256")
            require(tuple(item[field] for field in fields[1:]) == (length, pointer, total, digest),
                    f"G step {step} FIFO contents or pointers differ on rank {rank}")
            if step > SAVE_STEP:
                branch = branch_rows[rank]["steps"][key]
                require(tuple(branch[field] for field in fields) == tuple(item[field] for field in fields),
                        f"G resumed rank {rank} diverged in data, directions, or FIFO at step {step}")
        if step > SAVE_STEP:
            branch_log = resumed["training"][step]
            require(branch_log["shuffle_sha256"] == record["shuffle_sha256"]
                    and all(branch_log["rank_steps"][rank]["negative_counts"] == expected[rank]
                            for rank in range(DEVICES)), f"G resumed shuffle or negatives differ at {step}")
    for arm, warm_steps in ((direct, (1, 65, 66)), (resumed, (65, 66))):
        for row in arm["ranks"]:
            require(set(row["ema"]) == {str(step) for step in warm_steps}, "Missing live EMA evidence")
            for ema in row["ema"].values():
                require(ema["queued_preupdate_keys"] and ema["parameters"] == 79
                        and math.isfinite(ema["max_abs_error"]) and 0 < ema["max_parameter_change"],
                        "G teacher EMA or pre-update queue evidence differs")
    for rank, row in enumerate(branch_rows):
        parent_rng = rng_digest(warm["rng"][rank])
        require(row["rng_restore"] == {"expected_sha256": parent_rng, "restored_sha256": parent_rng}
                and row["snapshots"][str(SAVE_STEP)]["rng_sha256"] == parent_rng,
                f"G branch did not restore the selected rank's RNG state at {rank}")
    for arm in (direct, resumed):
        snapshot = [row["snapshots"][str(END)] for row in arm["ranks"]]
        require(all(snapshot[0][key] == snapshot[1][key] for key in (
            "encoder_sha256", "online_sha256", "teacher_sha256", "queue_sha256",
        )), "G end replica differs between ranks")
        final = arm["final"]
        require(final["data_cursor"] == {"algorithm": "pair-stream-v1", "seed": 0, "next_step": END}
                and tuple(final["queue"][key] for key in ("length", "pointer", "total")) == (4096, 1196, 5292)
                and torch.equal(final["queue"]["gids"], reference_queue)
                and torch.isfinite(final["queue"]["keys"]).all(),
                "G final checkpoint FIFO or data cursor differs")
        norms = final["queue"]["keys"].norm(dim=1)
        torch.testing.assert_close(norms, torch.ones_like(norms), atol=1e-5, rtol=1e-5)
        for model in (final["state_dict"], final["teacher"]):
            counters = [value.item() for key, value in model.items() if key.endswith("num_batches_tracked")]
            require(counters and all(value == END for value in counters), "G BN counters differ from the final step")
        require(snapshot[0]["encoder_sha256"] == arm["summary"]["encoder"]["sha256"]
                and snapshot[0]["online_sha256"] == state_digest(final["state_dict"])
                and snapshot[0]["teacher_sha256"] == state_digest(final["teacher"])
                and snapshot[0]["queue_sha256"] == g.tensor_digest(final["queue"]["keys"], final["queue"]["gids"],
                    torch.tensor([CAPACITY, 1196, 5292])), "Saved G tensors differ from live rank hashes")
    online = encoder_state(direct["final"])
    replay = encoder_state(resumed["final"])
    delta = parameter_distance(encoder_state(warm), replay)
    require(delta["changed_elements"] > 0 and delta["relative_l2"] > 0,
            "G branch did not update the online encoder after step 64")
    return {
        "parent_encoder_sha256": parent_encoder, "encoder_delta_from_parent": delta,
        "encoder_difference_from_direct": parameter_distance(online, replay),
        "teacher_difference_from_direct": parameter_distance(direct["final"]["teacher"], resumed["final"]["teacher"]),
        "queue_key_difference_from_direct": parameter_distance({"keys": direct["final"]["queue"]["keys"]},
                                                               {"keys": resumed["final"]["queue"]["keys"]}),
        "end_rank_rng_bitwise_equal_to_direct": [rng_digest(left) == rng_digest(right)
            for left, right in zip(direct["final"]["rng"], resumed["final"]["rng"])],
    }


def compare_timing(baseline, candidate):
    from statistics import mean

    for first, second in zip(baseline, candidate):
        for step in range(1, END + 1):
            left, right = (row["steps"][str(step)]["batch"] for row in (first, second))
            require(all(left[key] == right[key] for key in ("v1_data_sha256", "nt", "pairs", "ortho", "padded_nt")),
                    f"B0 and G rank {first['rank']} disagree on masks or counts at step {step}")
    steps = [str(index) for index in range(WARM + 1, END + 1)]
    counts = {key: sum(row["steps"][step]["batch"][key] for row in baseline for step in steps)
              for key in ("nt", "pairs", "ortho", "padded_nt")}
    fields = ("data_seconds", "kernel_seconds", "matched_core_seconds", "main_loop_seconds")
    report = {}
    for name, arm in (("B0", baseline), ("G", candidate)):
        per_step = {key: [max(row["steps"][step][key] for row in arm) for step in steps] for key in fields}
        result = {key: sum(values) for key, values in per_step.items()}
        independent = [max(row["steps"][step]["main_loop_seconds"] - row["steps"][step]["matched_core_seconds"]
                           for row in arm) for step in steps]
        result.update(
            slower_rank_per_step=per_step, matched_core_nt_per_second=counts["nt"] / result["matched_core_seconds"],
            main_loop_nt_per_second=counts["nt"] / result["main_loop_seconds"],
            per_step_outer_overhead_mean_seconds=mean(independent),
        )
        report[name] = result
    return {
        "timed_steps": [WARM + 1, END], "same_two_view_input_counts": counts, "G_query_count": counts["pairs"],
        "measurement_boundaries": {
            "data_seconds": "entry requests the next batch through delivery of its prefetch-worker hash",
            "kernel_seconds": "after delivery through synchronized gradient, update and count reduction",
            "matched_core_seconds": "data delivery plus compute and communication through count reduction",
            "main_loop_seconds": "data request through main-program tracing, logging and stop synchronization",
        },
        "seconds": report, "main_loop_nt_per_second_ratio": report["G"]["main_loop_nt_per_second"]
            / report["B0"]["main_loop_nt_per_second"],
        "matched_core_nt_per_second_ratio": report["G"]["matched_core_nt_per_second"]
            / report["B0"]["matched_core_nt_per_second"],
        "timed_limit_seconds": TIMED_LIMIT,
        "passes_time_limit": report["G"]["main_loop_seconds"] <= TIMED_LIMIT,
        "timed_limit_field": "main_loop_seconds",
    }


def assess(out, inputs, parent):
    arms = {name: verify_arm(out, name, inputs) for name in ARM_NAMES}
    initial = verify_initial(out, arms, inputs)
    direct, resumed = arms["G"], arms["resumed_G"]
    warm_path, parent_copy = out / "G" / "step-00064.ckpt", Path(parent["path"])
    require(not warm_path.samefile(parent_copy) and sha(warm_path) == parent["source_sha256"] == sha(parent_copy),
            "The independently copied step-64 G parent changed")
    warm = checkpoint(warm_path)
    resumed["branch_start"] = checkpoint(out / "resumed_G" / "latest.ckpt")
    require(warm["global_step"] == resumed["branch_start"]["global_step"] == SAVE_STEP,
            "G branch initial latest checkpoint is not the step-64 state")
    require(warm["metadata"] == direct["final"]["metadata"] == resumed["branch_start"]["metadata"]
            == resumed["final"]["metadata"], "G branch checkpoint metadata differs from the direct run")
    require(all(resumed["summary"][key] == warm["progress"][key] + value
                for key, value in resumed["rank_totals"].items()), "G resumed rank data counters differ")
    branch = verify_g_trace(direct, resumed, warm, parent)
    timing = compare_timing(arms["B0"]["ranks"], direct["ranks"])
    negatives = [value for row in direct["training"].values()
                 for rank_row in row["rank_steps"] for value in rank_row["negative_counts"]]
    distribution = Counter(negatives)
    return {
        "initial_checkpoint_sha256": initial, "resume": branch, "timing": timing,
        "live_ema_sample_steps": {"G": [1, 65, 66], "resumed_G": [65, 66]},
        "queue_gid_and_negative_count_check_steps": {"G": [1, END], "resumed_G": [SAVE_STEP + 1, END]},
        "effective_negative_count_histogram": dict(sorted(distribution.items())),
        "arms": {name: {
            "summary": arm["summary"], "final_checkpoint_sha256": arm["final_sha256"],
            "run_manifest_sha256": sha(out / name / "run.json"),
            "metrics_sha256": sha(out / name / "metrics.jsonl"),
            "rank_evidence_sha256": [sha(out / name / f"rank-{rank}.json") for rank in range(DEVICES)],
            "rank_warm_resources": [rank["warm_resources"] for rank in arm["ranks"]],
            "rank_timed_and_exit_resources": [rank["timed_and_exit_resources"] for rank in arm["ranks"]],
            "rank_ema": [rank["ema"] for rank in arm["ranks"]],
            "process_peak_rss_bytes": arm["process"]["peak_sampled_process_tree_rss_bytes"],
        } for name, arm in arms.items()},
    }


def handle_signal(signum, _frame):
    if signum == signal.SIGALRM:
        raise TimeoutError("The 825 second G reservation elapsed")
    raise InterruptedError(f"G gate received signal {signum}")


def run_gate(out, inputs):
    subreaper()
    status = {"status": "waiting", "started_at_utc": utc(), "pid": os.getpid(), **inputs, "processes": {}}
    receipt = out / "receipt.json"
    reservation = []
    try:
        reservation, devices, started = wait_for_reservation(out, inputs, status)
        total_end = started + TOTAL_SECONDS
        status["status"] = "running"
        atomic_json(receipt, status)
        parent = None
        for arm in ARM_NAMES:
            remaining_seconds = max(0, math.ceil(total_end - monotonic()))
            _, current = live_budget(out, gate_seconds=remaining_seconds)
            require(not current["blockers"], f"G budget closed before {arm}: {current['blockers']}")
            if arm == "resumed_G":
                parent = prepare_resume(out)
                status["parent"] = parent
            status["processes"][arm] = run_arm(out, arm, devices, total_end)
            atomic_json(receipt, status)
        require(inputs == live_inputs(), "G gate sources changed mid-run")
        status["measurements"] = assess(out, inputs, parent)
        status["allocated_diagnostic_bytes"] = allocated_bytes(out)
        require(status["allocated_diagnostic_bytes"] <= DIAGNOSTIC_DISK,
                "G diagnostics used more than the reserved 2.5 GiB")
        status["budget_after_measurement"] = live_budget(out, gate_seconds=0)[1]
        status["admission_budget_recheck_ok"] = not status["budget_after_measurement"]["blockers"]
        status["reserved_wall_seconds"] = monotonic() - started
        require(status["reserved_wall_seconds"] <= TOTAL_SECONDS, "The G gate exceeded its total window")
        require(status["measurements"]["timing"]["passes_time_limit"],
                "G exceeded the registered 33.6 second timed block limit")
        status["status"] = "passed"
    except BaseException as exc:
        status.update(status="failed", error=str(exc))
        raise
    finally:
        # The CUDA reservation is owned until this one-shot watcher process exits.
        signal.setitimer(signal.ITIMER_REAL, 0)
        status["updated_at_utc"] = utc()
        atomic_json(receipt, status)
        del reservation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--watch", action="store_true", help="Wait for a budgeted CPU probe window and run one gate")
    parser.add_argument("--reviewed-sha256", help="Reviewed SHA-256 supplied by the CPU dry run")
    args = parser.parse_args()
    out = args.out.resolve()
    require(out.parent.is_dir() and out.parent.stat().st_dev == HERE.stat().st_dev,
            "Choose a gate directory whose parent exists on the research filesystem")
    inputs = live_inputs()
    reviewed = sha256(json.dumps(inputs, sort_keys=True).encode()).hexdigest()
    schedule, available = live_budget(out)
    if not args.watch:
        print(json.dumps({"status": "dry_run", **inputs, "reviewed_sha256": reviewed,
                          "budget": available, "cpu_probe_window": probe_window(schedule.state, schedule.plan),
                          "commands": {arm: command(out, arm) for arm in ARM_NAMES}}, indent=2, allow_nan=False))
        return
    require(args.reviewed_sha256 == reviewed, "The exact reviewed G dry-run SHA-256 is required to watch")
    require(not available["terminal"], "The G eligibility window has closed")
    os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
    for sig in (signal.SIGTERM, signal.SIGINT, signal.SIGALRM):
        signal.signal(sig, handle_signal)
    out.mkdir(exist_ok=True)
    with (out / ".gate.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        require(not (out / "receipt.json").exists() and not any((out / name).exists() for name in ARM_NAMES),
                "Choose a new G gate attempt directory")
        run_gate(out, inputs)


if __name__ == "__main__":
    main()
