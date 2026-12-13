"""Synthetic CPU fixtures for G admission. These fixtures never issue a gate receipt."""

from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import math

from adaptive_evidence import HERE, METHOD_ENTRY, file_sha, make_job, paired_difference, read_json, stage_id
from adaptive_planner import DISK_PER_G_JOB, DISK_PER_JOB, DISK_RESERVE, Proposal, g_original_prefix, replication_proposal
from check_adaptive_planner import fixture, stage
from g_evidence import CAPACITY, DIRECTION, INDEX_SHA, LOSS, SHUFFLE, budget_receipt, g_checkpoint, measured_gate_seconds, validate_g_preflight


def rejects(callback, text):
    try:
        callback()
    except (ValueError, FileNotFoundError) as exc:
        assert text in str(exc), str(exc)
    else:
        raise AssertionError(f"Synthetic bad input was accepted: {text}")


def timing_and_budget():
    def timing(last):
        durations = [1.0] * 17 + [last]
        return {"seconds": {"G": {"main_loop_seconds": sum(durations),
                                  "slower_rank_per_step": {"main_loop_seconds": durations}}}}
    assert measured_gate_seconds(timing(16.6)) == 33.6
    rejects(lambda: measured_gate_seconds(timing(math.nextafter(16.6, math.inf) + 1e-10)), "33.6")
    rejects(lambda: measured_gate_seconds(timing(float("nan"))), "complete measured block")
    gate = 825
    n = 2
    needed = (46 + n) * 2820 + gate
    risk_disk = DISK_RESERVE + (2 + n + 20) * DISK_PER_JOB + 26 * DISK_PER_G_JOB
    diagnostics = 5 * 1024**3 // 2
    deadline = read_json(HERE / "trials.json")["deadline_utc"]
    from datetime import datetime

    now = datetime.fromisoformat(deadline) - timedelta(seconds=21600 + 3840 + needed)
    report = {"uncommitted_original_jobs": {"D": ["d1"], "E": [], "F": ["f1"]},
              "pending_jobs": ["b1", "b2"], "ordinary_disk_slots": 24, "g_disk_slots": 26,
              "diagnostic_bytes_already_used": 0, "required_seconds": needed, "research_required_bytes": risk_disk,
              "required_bytes": risk_disk + diagnostics, "available_bytes": risk_disk + diagnostics,
              "pending_cost_seconds": 3840, "time_utc": now.isoformat(), "plan_sha256": "a" * 64,
              "remaining_after_reserve_and_pending_seconds": needed, "original_comparison_jobs_pending": ["b1"],
              "broken_control_stages": [], "blockers": [], "terminal": False}
    budget_receipt(report, gate)
    rejects(lambda: budget_receipt({**report, "available_bytes": report["available_bytes"] - 1}, gate), "archived budget")
    rejects(lambda: budget_receipt({**report, "remaining_after_reserve_and_pending_seconds": needed - 1,
                                    "time_utc": (now + timedelta(seconds=1)).isoformat()}, gate), "archived budget")
    schedule = fixture()
    job = make_job("B0", 0, 1800)
    schedule.job_state[job["id"]] = {"training_verified": {}}
    assert schedule.pending_cost(job) == 2820
    schedule.job_state[job["id"]]["training_verified"] = {"step": 1800}
    assert schedule.pending_cost(job) == 1020
    schedule.pending = [job, make_job("G", 0, 900)]
    disk = DISK_RESERVE + DISK_PER_JOB + 2 * DISK_PER_G_JOB
    schedule.remaining_time = schedule.job_budget
    schedule.free_bytes = disk
    assert schedule.budget([make_job("G", 1, 900)]) is None
    schedule.free_bytes -= 1
    assert "disk" in schedule.budget([make_job("G", 1, 900)])
    schedule.free_bytes = disk
    schedule.remaining_time -= 1
    assert "time" in schedule.budget([make_job("G", 1, 900)])


def checkpoint_checks():
    import torch
    from g_evidence import check_directions, model_digest

    torch.set_num_threads(1)
    step = 900
    t = 56700
    ordinary = {f"model.weight{i}": torch.ones(1) * i for i in range(79)}
    buffers = {f"head{i}.{key}": value for i in range(2) for key, value in
               (("num_batches_tracked", torch.tensor(step)), ("mean", torch.zeros(1)), ("var", torch.ones(1)))}
    online = {**ordinary, **buffers}
    teacher = {key: value.clone() for key, value in online.items()}
    teacher["model.weight1"] *= 0.995
    keys = torch.zeros((CAPACITY, 128))
    keys[:, 1] = 1
    rng = {"python": (), "numpy": (), "torch": torch.tensor([0], dtype=torch.uint8),
           "cuda": torch.tensor([1], dtype=torch.uint8)}
    lr = 0.000505
    payload = {
        "metadata": {"target_steps": 1000, "initialization": {"seed": 0}, "loss": LOSS,
                     "index_manifest_sha256": INDEX_SHA, "g": {"loss_and_queue_dtype": "float32",
                     "direction_domain": DIRECTION.hex(), "shuffle_domain": SHUFFLE.hex()}},
        "global_step": step, "progress": {"step": step, "pairs": t, "ortho": 20000,
                                         "directions": [[0, 0], [18000, 18700], [10000, 10000]]},
        "scheduler": {"last_epoch": step, "_last_lr": [lr, lr]},
        "data_cursor": {"algorithm": "pair-stream-v1", "next_step": step, "seed": 0},
        "state_dict": online, "teacher": teacher, "optimizer": {
            "param_groups": [{"params": list(range(70)), "lr": lr}, {"params": list(range(70, 79)), "lr": lr}],
            "state": {index: {"step": torch.tensor(step)} for index in range(79)}},
        "queue": {"keys": keys, "gids": torch.arange(CAPACITY), "length": CAPACITY, "pointer": t % CAPACITY, "total": t},
        "encoder": None, "rng": [rng, deepcopy(rng)],
    }
    encoder = model_digest(ordinary)
    proof = g_checkpoint(payload, encoder)
    assert proof["replica"]["teacher"] != proof["replica"]["online"] and not proof["has_encoder_receipt"]
    for field, replacement, message in (
        ("teacher", {**teacher, "model.weight0": torch.tensor([float("nan")])}, "teacher tensors"),
        ("queue", {**payload["queue"], "pointer": 0}, "FIFO"),
        ("queue", {**payload["queue"], "gids": torch.full((CAPACITY,), -1)}, "FIFO"),
        ("data_cursor", {**payload["data_cursor"], "seed": 1}, "input cursor"),
        ("rng", [rng], "two CPU and CUDA"),
    ):
        rejects(lambda: g_checkpoint({**payload, field: replacement}, encoder), message)
    rejects(lambda: check_directions([[0, 0], [18000, 18500], [10000, 10000]], t, 20000), "direction counters")
    schedule = fixture()
    stage(schedule, "B0", 0, 900, 0.5)
    stage(schedule, "G", 0, 900, 0.6)
    b0 = schedule.evidence[stage_id("B0", 0, 900)]
    candidate = schedule.evidence[stage_id("G", 0, 900)]
    candidate.pairs += 1
    rejects(lambda: paired_difference(b0, candidate), "pair totals")
    candidate.pairs -= 1
    candidate.job = {**candidate.job, "seed": 1}
    rejects(lambda: paired_difference(b0, candidate), "seed")


def scheduler_checks():
    plan = read_json(HERE / "trials.json")
    g_original_prefix(plan)
    altered = deepcopy(plan)
    altered["jobs"][0]["seed"] = 4
    rejects(lambda: g_original_prefix(altered), "29-job")
    schedule = fixture()
    schedule.free_bytes = 99 * 1024**3
    schedule.deadline_delay = 200000
    for seed in (0, 1):
        for step in (900, 1800, 2700):
            stage(schedule, "B0", seed, step, 0.65)
    schedule.pending = [make_job("B", 1, 2700)]
    with patch.object(schedule, "uncommitted_screening", side_effect=lambda method: ["one"] if method == "D" else []):
        reserve = schedule.g_admission_budget()
    assert reserve["reserved_jobs"] == 47 and reserve["G_disk_slots"] == 26
    assert reserve["required_free_bytes"] == DISK_RESERVE + 22 * DISK_PER_JOB + 26 * DISK_PER_G_JOB
    with patch("adaptive_planner.validate_g_preflight", side_effect=ValueError("gate pending")):
        assert schedule.momentum_g() == (None, False)
    with patch("adaptive_planner.validate_g_preflight", return_value={"synthetic_test_only": True}) as seal:
        first, waiting = schedule.momentum_g()
        assert waiting and [job["seed"] for job in first.jobs] == [0, 1] and seal.call_count == 1
        schedule.pending = []
        assert schedule.momentum_g() == (None, False) and seal.call_count == 1
    for seed in (0, 1):
        stage(schedule, "G", seed, 900, 0.60)
    extension, pending = schedule.momentum_g()
    assert pending and all(job["target_steps"] == 1800 for job in extension.jobs)
    failed = extension.jobs[0]
    schedule.jobs[failed["id"]] = failed
    schedule.job_state[failed["id"]] = {"status": "failed"}
    stage(schedule, "G", 1, 1800, 0.59)
    extension, pending = schedule.momentum_g()
    assert pending and [(job["seed"], job["target_steps"]) for job in extension.jobs] == [(1, 2700)]
    assert stage_id("G", 0, 2700) in schedule.blocked
    for name in schedule.jobs:
        schedule.job_state.setdefault(name, {"status": "failed"})
    schedule.remaining_time = 0
    with patch.object(schedule, "diagnostic_d", return_value=(None, False)), \
         patch.object(schedule, "padding_e", return_value=(None, False)), \
         patch.object(schedule, "factor_f", return_value=(None, False)), \
         patch.object(schedule, "further", return_value=None):
        assert schedule.choose().action == "finalize"
    assert schedule.blocked["G budget_exhausted_terminal"]["uncommitted_jobs"] == [stage_id("G", 1, 2700)]
    stage(schedule, "G", 1, 2700, 0.70)
    assert not schedule.rank_methods()["candidates"]
    stage(schedule, "G", 0, 2700, 0.70)
    for seed in (0, 1):
        for method in ("A", "B", "D", "E", "F"):
            stage(schedule, method, seed, 2700, 0.70)
    assert [row["method"] for row in schedule.rank_methods()["candidates"]] == ["A", "B", "D", "E", "F", "G"]
    assert make_job("G", 1, 20_000)["parent_step"] == 19_800
    schedule.deadline_delay = 2820
    stage(schedule, "B0", 1, 3600, 0.65)
    schedule.free_bytes = DISK_RESERVE + DISK_PER_G_JOB
    proposal = replication_proposal(schedule, "G", {})
    assert proposal.action == "post_lock_pair" and [job["entry"] for job in proposal.jobs] == [METHOD_ENTRY["G"]]
    assert proposal.evidence["required_free_bytes"] == schedule.free_bytes
    schedule.free_bytes -= 1
    assert replication_proposal(schedule, "G", {}).action == "post_lock_diagnostic"


def resource_terminal_preserves_originals():
    schedule = fixture()
    for seed in (0, 1):
        for step in (900, 1800, 2700):
            stage(schedule, "B0", seed, step, 0.60)
            if step < 2700 or seed == 1:
                stage(schedule, "G", seed, step, 0.40)
    for name in schedule.jobs:
        schedule.job_state.setdefault(name, {"status": "failed"})
    needing_g = stage_id("G", 0, 2700)
    d = make_job("D", 0, 1800)
    proposal = Proposal("append", "Synthetic original comparison remains eligible.", [d], method="D")
    schedule.deadline_delay = 200000
    schedule.free_bytes = 99 * 1024**3
    schedule.remaining_time = 41 * schedule.job_budget
    def uncommitted(method):
        return {"D": [d["id"]], "G": [needing_g]}.get(method, [])

    with patch.object(schedule, "uncommitted_screening", side_effect=uncommitted), \
         patch.object(schedule, "diagnostic_d", return_value=(proposal, True)), \
         patch.object(schedule, "padding_e", return_value=(None, False)), \
         patch.object(schedule, "factor_f", return_value=(None, False)), \
         patch.object(schedule, "further", return_value=None):
        assert schedule.proposal_slots(proposal) == (42, 21)
        assert schedule.choose() == proposal
        assert schedule.g_budget_terminal["resource"] == "time"
        assert schedule.g_budget_terminal["uncommitted_jobs"] == [needing_g]
        assert schedule.proposal_slots(proposal) == (41, 0)
        schedule.g_budget_terminal = None
        schedule.pending = [make_job("B", 0, 2700)]
        assert schedule.choose().action == "wait" and schedule.g_budget_terminal is None


def waiting_is_not_a_pass():
    schedule = fixture()
    stage(schedule, "B0", 0, 900, 0.60)
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        path = directory / "diagnostics/G-preflight/receipt.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({"status": "waiting", "synthetic_test_only": True}))
        rejects(lambda: validate_g_preflight(directory, schedule.evidence[stage_id("B0", 0, 900)]), "passed GPU gate")
        path.write_text(json.dumps({"status": "failed", "synthetic_test_only": True}))
        rejects(lambda: validate_g_preflight(directory, schedule.evidence[stage_id("B0", 0, 900)]), "passed GPU gate")


def raw_tokens_and_reports():
    import sys
    from types import SimpleNamespace
    from g_evidence import GATE_NAMES, gate_inputs, replay_gpu_gate

    sys.path.insert(0, str(HERE / "evaluation"))
    from export_public_status import encoded
    from time_to_performance import public_report, reach

    with TemporaryDirectory() as folder:
        root = Path(folder)
        out = root / "diagnostics/G-preflight"
        for arm in ("B0", "G", "resumed_G"):
            directory = out / arm
            directory.mkdir(parents=True)
            for name in ("run.json", "summary.json", "final.ckpt", "metrics.jsonl", "rank-0.json", "rank-1.json",
                         "step-00000.ckpt", "step-00064.ckpt", "latest.ckpt"):
                (directory / name).write_text("1.0")
            (directory / "process.json").write_text('{"exit_code": 0}')
        resume = out / "resume-parent.ckpt"
        resume.write_text("Synthetic independent parent")
        module = root / GATE_NAMES[0]
        module.write_text("# synthetic assessor distinguished from gate source")
        source_sha = file_sha(module)

        def measurements():
            observed = float((out / "G/rank-0.json").read_text())
            values = [1.0] * 17 + [observed]
            return {"timing": {"seconds": {"G": {"main_loop_seconds": sum(values),
                                                 "slower_rank_per_step": {"main_loop_seconds": values}}}}}

        packet = out / "receipt.json"
        packet.write_text(json.dumps({"synthetic_test_only": True, "parent": {"step": 64, "path": str(resume)},
                                      "processes": {arm: {"exit_code": 0} for arm in ("B0", "G", "resumed_G")},
                                      "measurements": measurements()}))
        digest = file_sha(packet)
        gate = SimpleNamespace(__file__=str(module), assess=lambda *args: measurements())
        with patch("g_evidence.import_module", return_value=gate):
            assert replay_gpu_gate(root, source_sha, gate_inputs(out), digest) == 18
            (out / "G/rank-0.json").write_text("2.0")
            rejects(lambda: replay_gpu_gate(root, source_sha, gate_inputs(out), digest), "does not reproduce")
            rejects(lambda: replay_gpu_gate(root, "0" * 64, gate_inputs(out), digest), "loaded G verifier")
        native = {"checkpoint": str(root / "runs/G/step-00900.ckpt"), "values": [0.5, "a" * 64, 144]}
        public = public_report(native, root)
        assert public["checkpoint"] == "runs/G/step-00900.ckpt" and public["values"] == native["values"]
        assert encoded(public).decode().find(str(root)) == -1
        rejects(lambda: encoded({"file": "/tmp/foo"}), "host path")
        rejects(lambda: encoded({"file": "C:\\code\\file.json"}), "host path")
        first = reach([{"step": 900, "validation_z": 0.2}, {"step": 2700, "validation_z": 0.6}], 0.5)
        assert first["hit"]["step"] == 2700 and first["missing_earlier_checkpoint_steps"] == [1800]


if __name__ == "__main__":
    timing_and_budget()
    checkpoint_checks()
    scheduler_checks()
    resource_terminal_preserves_originals()
    waiting_is_not_a_pass()
    raw_tokens_and_reports()
    print("Synthetic CPU G admission, timing boundaries, before/after resource accounting, checkpoint and ranking checks passed.")
