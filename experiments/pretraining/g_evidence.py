"""Read-only verification of G training and the separately sealed GPU gate."""

from datetime import datetime
from functools import lru_cache
from hashlib import sha256
from importlib import import_module
import json
import math
from pathlib import Path
from struct import pack

from adaptive_evidence import checkpoint_receipt, file_sha, file_token, finite, is_sha, json_receipt, require

ENTRY = "momentum_queue_g.py"
CAPACITY = 4096
WIDTH = 128
DIRECTION = b"orthrus-g-direction-v1\0"
SHUFFLE = b"orthrus-g-shuffle-v1\0"
LOSS = {"type": "momentum_queue_dcl", "temperature": 0.1, "ortho_weight": 0.8, "momentum": 0.99,
        "queue_capacity": CAPACITY, "rank_reduction": "equal_local_means"}
INDEX_SHA = "d2f91e33f84822f6a35ec2a4d4a2321d52919bb43c14f6873279a337fb8ed783"
CPU_SHA = "5d78adeb1310cca99b8a7c7144d150a0f1192fded9c8a30b96ee68e947310923"
INDEPENDENT_SHA = "215903abbf93cb3aec5cc130bd9761d94857f56705ddc6f36d2301f3c9049a88"
GATE_AUDIT_SHA = "43c08b2d3981ac9cd3142d562c62b24f2e86b2222036b4c80963f500f8f6318b"
BUNDLE_SHA = "7a1c4aa3520f71830ada72b30b4a4587564dcbfccd4b1a2c57301c6b78bf7355"
GATE_DIR = "diagnostics/G-preflight"
REVIEW_FILE = "diagnostics/G-admission-lock.json"
ADMISSION_SOURCES = ("adaptive_planner.py", "adaptive_evidence.py", "g_evidence.py", "scheduler-plan.md",
                     "evaluation/finalize_research.py")
ARCHIVE = "diagnostics/G-gate-sources"
GATE_NAMES = ("g_gpu_gate.py", "g_gpu_gate_worker.py", "check_g_gpu_gate.py")
ARMS = ("B0", "G", "resumed_G")
GIB = 1024**3
TRAINER_SHA = "417b8df7caff2c3683cd29b6e4368477d354d3e143965ea15534d3f9ec3e1208"
PROTOCOL_SHA = "28b8e73dafc10268f3c7b1063aca2c9e200aa1255639f27440b8abf453f121cf"
BASELINE_MANIFEST_SHA = "153b2dd705a6686314e173c338238029595f285edc26bed63bac037300cd0ebb"


def checkpoint_pairs(step):
    return 126 * (step // 2) + 48 * (step % 2)


def model_digest(items):
    digest = sha256()
    for name, value in items.items():
        digest.update(name.encode() + b"\0")
        digest.update(value.detach().contiguous().numpy().tobytes())
    return digest.hexdigest()


def tensor_digest(*tensors):
    digest = sha256()
    for tensor in tensors:
        value = tensor.detach().contiguous()
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def check_directions(directions, pairs, ortho):
    require(len(directions) == 3 and all(len(row) == 2 for row in directions)
            and all(type(n) is int and n >= 0 for row in directions for n in row)
            and sum(map(sum, directions)) == pairs and sum(directions[2]) == ortho,
            "G direction counters disagree with pair or ortholog counters.")


def g_checkpoint(payload, encoder_sha):
    import torch

    step, meta, progress = payload["global_step"], payload["metadata"], payload["progress"]
    require(type(step) is int and 0 <= step <= meta["target_steps"]
            and progress["step"] == payload["scheduler"]["last_epoch"] == step
            and payload["data_cursor"] == {"algorithm": "pair-stream-v1", "next_step": step,
                                           "seed": meta["initialization"]["seed"]},
            "G checkpoint step, scheduler or input cursor differs.")
    require(meta["loss"] == LOSS and meta["index_manifest_sha256"] == INDEX_SHA
            and meta["g"] == {"loss_and_queue_dtype": "float32", "direction_domain": DIRECTION.hex(),
                              "shuffle_domain": SHUFFLE.hex()},
            "G checkpoint differs from the registered objective, input or algorithm.")
    online, teacher = payload["state_dict"], payload["teacher"]
    require(list(online) == list(teacher) and len(online) == 85
            and all(value.dtype == teacher[key].dtype and value.shape == teacher[key].shape
                    and bool(torch.isfinite(value).all()) and bool(torch.isfinite(teacher[key]).all())
                    for key, value in online.items()), "G model or teacher tensors differ or are nonfinite.")
    for model in (online, teacher):
        bn = [value.item() for name, value in model.items() if name.endswith("num_batches_tracked")]
        require(bn == [step, step], "G online or teacher BatchNorm counters differ from the saved step.")
    opt, scheduler = payload["optimizer"], payload["scheduler"]
    groups = opt["param_groups"]
    parameters = [param for group in groups for param in group["params"]]
    require(len(parameters) == len(set(parameters)) == 79
            and (set(opt["state"]) == set(parameters) if step else not opt["state"])
            and all(state["step"].item() == step for state in opt["state"].values()),
            "G online AdamW parameter register or update counters differ.")
    scale = 0.1 + 0.9 * step / 2000 if step <= 2000 else (1 + math.cos(math.pi * (step - 2000) / 18000)) / 2
    lr = [group["lr"] for group in groups]
    require(len(lr) == 2 and lr == scheduler["_last_lr"]
            and all(finite(x) and math.isclose(x, 0.001 * scale, abs_tol=1e-12) for x in lr),
            "G saved learning rates differ from the registered schedule.")
    queue = payload["queue"]
    total = checkpoint_pairs(step)
    length, pointer = min(total, CAPACITY), total % CAPACITY
    gids, keys = queue["gids"], queue["keys"]
    require((queue["length"], queue["pointer"], queue["total"]) == (length, pointer, total)
            and progress["pairs"] == total
            and tuple(keys.shape) == (CAPACITY, WIDTH) and keys.dtype == torch.float32
            and tuple(gids.shape) == (CAPACITY,) and gids.dtype == torch.int64
            and bool(torch.isfinite(keys).all()) and bool((gids[:length] >= 0).all())
            and bool((gids[length:] == -1).all()) and not bool(keys[length:].any()),
            "G saved FIFO shape, values, group IDs or cursor differ.")
    require(not length or bool(torch.allclose(keys[:length].norm(dim=1), torch.ones(length), atol=1e-5, rtol=1e-5)),
            "G FIFO contains keys outside the normalized-key tolerance.")
    check_directions(progress["directions"], total, progress["ortho"])
    rng = payload["rng"]
    require(len(rng) == 2 and all(
        row.keys() == {"python", "numpy", "torch", "cuda"}
        and isinstance(row["python"], tuple) and isinstance(row["numpy"], tuple)
        and all(isinstance(row[key], torch.Tensor) and row[key].dtype == torch.uint8
                and row[key].ndim == 1 and row[key].numel() > 0 for key in ("torch", "cuda"))
        for row in rng), "G checkpoint lacks the two CPU and CUDA RNG states.")
    require(payload["encoder"] is None or payload["encoder"]["sha256"] == encoder_sha,
            "G saved online encoder digest differs.")
    return {
        "replica": {"encoder": encoder_sha, "online": model_digest(online), "teacher": model_digest(teacher),
                    "queue": tensor_digest(keys, gids, torch.tensor([length, pointer, total]))},
        "queue": [length, pointer, total], "lr": lr, "has_encoder_receipt": payload["encoder"] is not None,
    }


def cpu_evidence(directory):
    source, cpu_sha = json_receipt(directory / "diagnostics/G-cpu.json")
    independent, audit_sha = json_receipt(directory / "diagnostics/G-independent-audit.json")
    manifest = directory / "baseline-sources.sha256"
    require(cpu_sha == CPU_SHA and audit_sha == INDEPENDENT_SHA and file_sha(manifest) == BASELINE_MANIFEST_SHA
            and source["status"] == "passed" and independent["status"] == "verified_cpu_only"
            and source["index_manifest_sha256"] == INDEX_SHA
            and len(source["ranks"]) == 2 and all(row["restore"]["bitwise_equal_cpu"] for row in source["ranks"]),
            "G CPU evidence or frozen baseline manifest changed.")
    work = directory.parents[1]
    pins = {}
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        require(file_sha(work / name) == expected, f"Frozen G dependency changed: {name}")
        pins[name] = expected
    require(len(pins) == 13 and file_sha(directory / ENTRY) == TRAINER_SHA
            and file_sha(directory / "G-protocol.md") == PROTOCOL_SHA, "G baseline registry or entry changed.")
    pins.update({ENTRY: TRAINER_SHA, "G-protocol.md": PROTOCOL_SHA, "baseline-sources.sha256": BASELINE_MANIFEST_SHA})
    checker = "check_momentum_queue_g.py"
    require(source["sources"] == {**pins, checker: file_sha(directory / checker)},
            "G CPU evidence does not bind all 17 source files.")
    return source, independent, pins


@lru_cache(maxsize=256)
def direction_at(seed, step, rank, pairs):
    import torch

    bits = [bool(sha256(DIRECTION + pack("<QQQQ", seed, step - 1, rank, offset)).digest()[-1] & 1)
            for offset in range(pairs)]
    return tensor_digest(torch.tensor(bits)), sum(bits)


def audit_g_stage(directory, run, job, manifest, summary, selected, parent):
    _, independent, source_pins = cpu_evidence(directory)
    seed = job["seed"]
    published = independent["independent_architecture_check"]["seeds"].get(str(seed), {})
    require(selected["metadata"]["method"] == manifest["method"] == "G"
            and manifest["sources"] == source_pins and is_sha(manifest["initial_encoder_sha256"])
            and manifest["initial_encoder_sha256"] == published.get("B0_initial_encoder_sha256",
                                                                   manifest["initial_encoder_sha256"]),
            "G stage sources, checkpoint schema or initial encoder differ.")
    final = checkpoint_receipt(run / "final.ckpt")
    end = final["g"]
    require(final["step"] == summary["step"] and end["has_encoder_receipt"]
            and all(manifest[key] == value for key, value in final["metadata"].items())
            and all(summary[key] == final["progress"][key] for key in ("pairs", "nt", "ortho", "directions"))
            and end["queue"] == [summary[key] for key in ("queue_length", "queue_pointer", "queue_total")]
            and summary["replicas"] == [end["replica"]] * 2
            and summary["encoder"]["sha256"] == end["replica"]["encoder"] != summary["initial_encoder_sha256"]
            and finite(summary["last_logged_encoder_grad_l2"]) and summary["last_logged_encoder_grad_l2"] > 0,
            "G final checkpoint disagrees with the two-rank terminal evidence.")
    metrics_path = run / "metrics.jsonl"
    token = file_token(metrics_path)
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    start_step = job.get("parent_step", 0)
    require((parent is not None) == (start_step > 0), "G stage lacks its verified parent.")
    starts = [row for row in metrics if row["status"] == "starting" and row["step"] == start_step]
    require(starts, "G original two-rank startup receipt is unavailable.")
    for row in starts:
        ranks = row["replicas"]
        require(len(ranks) == 2 and ranks[0] == ranks[1] and ranks[0]["encoder"] == row["loaded_encoder_sha256"]
                and ranks[0].keys() == {"encoder", "online", "teacher", "queue"} and all(map(is_sha, ranks[0].values()))
                and row["initial_encoder_sha256"] == manifest["initial_encoder_sha256"],
                "G startup rank hashes do not agree.")
        if parent:
            before = checkpoint_receipt(parent.checkpoint)
            require(ranks == [before["g"]["replica"]] * 2
                    and before["progress"] == manifest["continuation"]["parent_progress"],
                    "G two-rank startup differs from the exact saved parent state.")
        else:
            import torch

            empty = tensor_digest(torch.zeros((CAPACITY, WIDTH)), torch.full((CAPACITY,), -1), torch.tensor([0, 0, 0]))
            require(ranks[0]["online"] == ranks[0]["teacher"]
                    and ranks[0]["encoder"] == manifest["initial_encoder_sha256"] and ranks[0]["queue"] == empty,
                    "G fresh start did not bind the registered encoder, teacher or empty queue.")
    rows = {row["step"]: row for row in metrics if row["status"] == "training"}
    require(set(rows) == set(range(start_step + 1, final["step"] + 1)), "G step metrics have missing updates.")
    before_directions = before["progress"]["directions"] if parent else [[0, 0] for _ in range(3)]
    for step in range(start_step + 1, final["step"] + 1):
        row = rows[step]
        check_directions(row["directions"], checkpoint_pairs(step), row["ortho"])
        reverse_count = 0
        for rank, size in enumerate((9 if step % 2 else 39, 39)):
            rank_row = row["rank_steps"][rank]
            expected, reverse = direction_at(seed, step, rank, size)
            require(rank_row["trace"]["direction_sha256"] == expected and is_sha(rank_row["trace"]["gid_sha256"])
                    and len(rank_row["negative_counts"]) == size,
                    "G training direction or group-ID trace differs.")
            reverse_count += reverse
        increments = [value - previous for group, old in zip(row["directions"], before_directions, strict=True)
                      for value, previous in zip(group, old, strict=True)]
        require(min(increments) >= 0 and sum(increments[1::2]) == reverse_count,
                "G logged direction count regressed or differs from the registered direction stream.")
        before_directions = row["directions"]
    for proof in (selected, final):
        row = rows[proof["step"]]
        require(all(row[key] == proof["progress"][key] for key in ("pairs", "nt", "ortho", "directions"))
                and row["lr"] == proof["g"]["lr"]
                and [row[key] for key in ("queue_length", "queue_pointer", "queue_total")] == proof["g"]["queue"],
                "G checkpoint step counters differ from logged training.")
    if parent:
        observed = summary["continuation"]
        require(selected["encoder_sha256"] != parent.encoder_sha
                and observed["encoder_delta_from_parent"]["sha256"] == end["replica"]["encoder"]
                and observed["encoder_delta_from_parent"]["changed_elements"] > 0
                and all(observed[name] == summary[name] - manifest["continuation"]["parent_progress"][name]
                        for name in ("pairs", "nt", "ortho")), "G supervisor continuation proof disagrees with its parent.")
    require(file_token(metrics_path) == token, "G training log changed while being audited.")


def source_bundle_sha(provenance):
    return sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()


def budget_receipt(budget, gate_seconds):
    uncommitted = budget["uncommitted_original_jobs"]
    pending = budget["pending_jobs"]
    uncommitted_ids = [name for names in uncommitted.values() for name in names]
    count = len(uncommitted_ids)
    require(uncommitted.keys() == {"D", "E", "F"}
            and len(set(pending)) == len(pending) and len(set(uncommitted_ids)) == count
            and not set(uncommitted_ids).intersection(pending), "G archived budget double-counts work.")
    ordinary = len(pending) + count + 20
    space = 8 * GIB + ordinary * (GIB // 2) + 26 * (5 * GIB // 8)
    diagnostic = 5 * GIB // 2 - budget["diagnostic_bytes_already_used"]
    required = 2820 * (count + 46) + gate_seconds
    pending_cost = budget["pending_cost_seconds"]
    left = datetime.fromisoformat("2026-12-16T00:50:07+00:00") - datetime.fromisoformat(budget["time_utc"])
    remaining = left.total_seconds() - 21600 - pending_cost
    require(budget["required_seconds"] == required and budget["research_required_bytes"] == space
            and budget["required_bytes"] == space + diagnostic and budget["ordinary_disk_slots"] == ordinary
            and budget["g_disk_slots"] == 26 and budget["remaining_after_reserve_and_pending_seconds"] == remaining
            and len(pending) * 1020 <= pending_cost <= len(pending) * 2820
            and (pending_cost - len(pending) * 1020) % 1800 == 0
            and is_sha(budget["plan_sha256"]) and budget["original_comparison_jobs_pending"]
            and set(budget["original_comparison_jobs_pending"]) <= set(pending)
            and not budget["broken_control_stages"] and not budget["blockers"] and budget["terminal"] is False
            and remaining >= required and budget["available_bytes"] >= space + diagnostic
            and 0 <= diagnostic <= 5 * GIB // 2, "G archived budget cannot cover the complete reservation.")


def measured_gate_seconds(timing):
    values = timing["seconds"]["G"]["slower_rank_per_step"]["main_loop_seconds"]
    require(len(values) == 18 and all(finite(value) and value > 0 for value in values),
            "G GPU gate lacks the complete measured block.")
    total = sum(values)
    require(total == timing["seconds"]["G"]["main_loop_seconds"] and total <= 33.6,
            "G GPU gate exceeded the 33.6 second limit.")
    return total


def gate_inputs(out):
    files = [out / "receipt.json", out / "resume-parent.ckpt"]
    for arm in ARMS:
        folder = out / arm
        files.extend(folder / name for name in ("process.json", "run.json", "summary.json", "final.ckpt",
                                               "metrics.jsonl", "rank-0.json", "rank-1.json"))
    files.extend(out / name for name in ("B0/step-00000.ckpt", "G/step-00000.ckpt", "G/step-00064.ckpt",
                                         "resumed_G/latest.ckpt"))
    require(all(path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(out) for path in files),
            "G gate raw artifact is missing or redirected.")
    return tuple((path, file_token(path)) for path in files)


@lru_cache(maxsize=2)
def replay_gpu_gate(directory, source_sha, tokens, receipt_sha):
    out = directory / GATE_DIR
    receipt, digest = json_receipt(out / "receipt.json")
    require(digest == receipt_sha, "G gate receipt changed while being audited.")
    gate = import_module("g_gpu_gate")
    source = directory / GATE_NAMES[0]
    require(Path(gate.__file__).resolve() == source.resolve() and file_sha(source) == source_sha,
            "The loaded G verifier differs from the independently pinned gate.")
    parent = receipt["parent"]
    require(parent["step"] == 64 and Path(parent["path"]).resolve() == out / "resume-parent.ckpt",
            "G gate did not bind the independent step-64 copy.")
    processes = {arm: json_receipt(out / arm / "process.json")[0] for arm in ARMS}
    require(receipt["processes"] == processes and all(type(row["exit_code"]) is int and row["exit_code"] == 0
                                                       for row in processes.values()),
            "G gate did not bind three successful raw process receipts.")
    # The sealed assessor reads the raw ranks and checkpoints without starting
    # workers or trying to rehash the currently installed policy.
    measured = gate.assess(out, receipt, parent)
    require(receipt["measurements"] == json.loads(json.dumps(measured, allow_nan=False)),
            "G gate receipt does not reproduce from raw ranks, checkpoints and logs.")
    total = measured_gate_seconds(measured["timing"])
    require(gate_inputs(out) == tokens, "G raw gate inputs changed during verification.")
    return total


def validate_g_preflight(directory, baseline):
    directory = directory.resolve()
    out = directory / GATE_DIR
    receipt, digest = json_receipt(out / "receipt.json")
    require(receipt["status"] == "passed", "G requires a passed GPU gate receipt.")
    lock, lock_sha = json_receipt(directory / REVIEW_FILE)
    require(lock.keys() == {"schema_version", "receipt_sha256", "source_bundle_sha256", "admission_sources"}
            and lock["schema_version"] == 1 and is_sha(lock["receipt_sha256"])
            and lock["source_bundle_sha256"] == BUNDLE_SHA and lock["admission_sources"].keys() == set(ADMISSION_SOURCES)
            and all(file_sha(directory / name) == lock["admission_sources"][name] for name in ADMISSION_SOURCES),
            "G requires a separate post-exit seal over the actual receipt and the reviewed input bundle.")
    cpu, _, _ = cpu_evidence(directory)
    audit, audit_sha = json_receipt(directory / "diagnostics/G-gpu-gate-independent-audit.json")
    reviewed = audit["reviewed_inputs"]
    archive = reviewed["historical_policy_archive"]
    require(audit_sha == GATE_AUDIT_SHA and source_bundle_sha(reviewed) == audit["reviewed_sha256"] == BUNDLE_SHA
            and archive["manifest"] == f"{ARCHIVE}/sources.sha256"
            and file_sha(directory / archive["manifest"]) == archive["manifest_sha256"],
            "G independent reviewed bundle or archived policy manifest changed.")
    sources = reviewed["sources"]
    for name, expected in sources.items():
        path = Path(ARCHIVE) / name if name in archive["sources"] else Path(name)
        require(file_sha(directory / path) == expected, f"G historical or current source changed: {name}")
    require(all(sources[name] == expected for name, expected in archive["sources"].items()),
            "G archived policy differs from the gate's historical source pins.")
    initial = cpu["online_export"]["loader_info"]["encoder_sha256"]
    require(out.resolve() == out and digest == lock["receipt_sha256"] and receipt["status"] == "passed"
            and all(receipt[key] == value for key, value in reviewed.items())
            and receipt["index_manifest_sha256"] == baseline.manifest["index_manifest_sha256"] == INDEX_SHA
            and receipt["initial_encoder_sha256"] == baseline.manifest["initial_encoder_sha256"] == initial
            and file_sha(Path(baseline.manifest["index"]).with_suffix(".json")) == INDEX_SHA
            and baseline.job["seed"] == 0 and type(receipt["pid"]) is int and receipt["pid"] > 0,
            "G passed gate does not bind the observed B0 source, index and initial encoder.")
    try:
        command = Path(f"/proc/{receipt['pid']}/cmdline").read_bytes().split(b"\0")
    except (FileNotFoundError, ProcessLookupError):
        command = []
    require(not any(Path(arg.decode(errors="replace")).name == GATE_NAMES[0] for arg in command),
            "G GPU gate process still holds its reservation.")
    budget_receipt(receipt["budget_at_reservation"], 825)
    require(receipt["admission_budget_recheck_ok"] is True, "G gate ended without its complete research allowance.")
    budget_receipt(receipt["budget_after_measurement"], 0)
    window = receipt["window"]
    require(len(set(window["device_uuids"])) == 2 and all(uuid.startswith("GPU-") for uuid in window["device_uuids"])
            and window["job"] in receipt["budget_at_reservation"]["pending_jobs"]
            and 0 <= window["progress"] < 108
            and window["evaluation_pid"] != window["probe_pid"] and window["evaluation_identity"] and window["probe_identity"]
            and 0 < receipt["reserved_wall_seconds"] <= 825
            and 0 < receipt["allocated_diagnostic_bytes"] <= 5 * GIB // 2,
            "G GPU gate lacks its two-device, bounded CPU probe window.")
    total = replay_gpu_gate(directory, sources[GATE_NAMES[0]], gate_inputs(out), digest)
    require(file_sha(directory / REVIEW_FILE) == lock_sha and file_sha(out / "receipt.json") == digest
            and all(file_sha(out / arm / f"rank-{rank}.json")
                    == receipt["measurements"]["arms"][arm]["rank_evidence_sha256"][rank]
                    for arm in ARMS for rank in range(2)), "G evidence changed before it was bound.")
    return {"gate_receipt_sha256": digest, "review_lock_sha256": lock_sha, "source_bundle_sha256": BUNDLE_SHA,
            "admission_sources": lock["admission_sources"],
            "cpu_receipt_sha256": CPU_SHA, "historical_sources": archive["sources"],
            "gate_sources": {name: sources[name] for name in GATE_NAMES},
            "parent_checkpoint_sha256": receipt["parent"]["source_sha256"], "parent_checkpoint_step": 64,
            "timed_steps": [67, 84], "main_loop_seconds": total,
            "initial_encoder_sha256": initial, "index_manifest_sha256": INDEX_SHA,
            "budget_at_reservation": receipt["budget_at_reservation"]}


def verify_g_admission(directory, plan, baseline):
    from adaptive_evidence import make_job
    from adaptive_planner import decision_id, g_original_prefix

    g_original_prefix(plan)
    first = [make_job("G", seed, 900) for seed in (0, 1)]
    identifiers = [job["id"] for job in first]
    groups = [row for row in plan["adaptive_admissions"] if set(row["jobs"]).intersection(identifiers)]
    require(len(groups) == 1 and groups[0]["kind"] == "append" and groups[0]["method"] == "G"
            and groups[0]["jobs"] == identifiers, "G lacks its single two-seed admission decision.")
    event = groups[0]["id"]
    matching = []
    for line in (directory / "adaptive-decisions.jsonl").read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("event_id") == event and row.get("status") in {"committed", "committed_recovered"}:
            matching.append(row)
    require(matching, "G lacks a committed or recovered admission journal record.")
    proof = validate_g_preflight(directory, baseline)
    for row in matching:
        budget = row["evidence"]["g_admission_budget"]
        require(decision_id(row) == event and row["jobs"] == first
                and row["evidence"]["g_preflight"] == proof
                and budget["G_reserved_jobs"] == [make_job("G", seed, step) for seed in (0, 1)
                                                   for step in (900, 1800, 2700)]
                and budget["primary_seed0_reserved_jobs"] == 40 and budget["G_disk_slots"] == 26,
                "G admission journal no longer binds its proof and six reserved stages.")
