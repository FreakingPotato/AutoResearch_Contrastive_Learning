"""CPU fixtures for G gate budgets, watch isolation, matched traces, and replay evidence."""

import argparse
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import distributed as dist

from adaptive_evidence import make_job
from check_e_gpu_gate import CheckGate as EFixtures
import g_gpu_gate as gate
import g_gpu_gate_worker as worker
from momentum_queue_g import GPairStream, directions, get_rng, shuffle_order, tensor_digest


class BudgetFixture:
    def __init__(self, seconds=164385, inaccessible=False):
        self.job_budget = gate.JOB_SECONDS
        self.plan_sha = "0" * 64
        self.plan = {"deadline_utc": gate.DEADLINE.isoformat(), "match_step": 900}
        controls = [make_job("B0", seed, step) for seed in (0, 1) for step in (900, 1800, 2700)]
        screening = [make_job(method, seed, 900) for method in ("A", "B", "D", "E", "F") for seed in (0, 1)]
        other = [{"id": f"history-{index}", "archive": "history"} for index in range(6)]
        self.pending = [*controls, *screening, *other]
        self.jobs = {row["id"]: row for row in self.pending}
        self.done_ids = set()
        self.evidence = {}
        if inaccessible:
            self.done_ids.add(controls[0]["id"])
            self.pending.remove(controls[0])
        self.now = gate.DEADLINE - timedelta(
            seconds=seconds + gate.FINAL_SECONDS + sum(self.pending_cost(job) for job in self.pending),
        )

    def pending_cost(self, job):
        return 1020 if job.get("archive") else gate.JOB_SECONDS

    def done(self, name):
        return name in self.done_ids

    def uncommitted_screening(self, method):
        return [make_job(method, seed, step)["id"] for seed in (0, 1) for step in (1800, 2700)]


def toy_payload(step, float_change=0.0):
    rng = get_rng(torch.device("cpu"))
    rng["cuda"] = torch.arange(8, dtype=torch.uint8)
    model = {"model.weight": torch.tensor([1.0 + step * 0.001 + float_change]),
             "contrastive_projection_head.bn.num_batches_tracked": torch.tensor(step)}
    teacher = {"model.weight": torch.tensor([1.0 + step * 0.0001 + float_change]),
               "contrastive_projection_head.bn.num_batches_tracked": torch.tensor(step)}
    return {
        "global_step": step, "state_dict": model, "teacher": teacher, "queue": {},
        "optimizer": {"state": {0: {"step": torch.tensor(float(step))}}, "param_groups": [{"params": [0]}]},
        "scheduler": {"last_epoch": step}, "rng": [rng, deepcopy(rng)],
        "data_cursor": {"algorithm": "pair-stream-v1", "seed": 0, "next_step": step},
    }


def synthetic_arms():
    arms = {}
    hashes = {}
    pending = torch.full((gate.CAPACITY,), -1, dtype=torch.int64)
    total = 0
    steps = [{}, {}]
    training = {}
    checkpoint = {}
    parent = {"path": "/scratch/g-checkpoint-copy", "source_sha256": "1" * 64, "step": gate.SAVE_STEP}
    for step in range(1, gate.END + 1):
        sizes = (9, 39) if step % 2 else (39, 39)
        groups, records, counts = [], [], []
        for rank, size in enumerate(sizes):
            gids = [(k + 3 * rank + step) % 23 for k in range(size)]
            groups.extend(gids)
            swap = directions(0, step - 1, rank, size)
            records.append({
                "gids": gids, "types": [1] * size, "directions": swap.tolist(),
                "v1_data_sha256": sha256(f"{step}/{rank}".encode()).hexdigest(),
                "gid_sha256": tensor_digest(torch.tensor(gids)), "direction_sha256": tensor_digest(swap),
                "nt": size * 100, "pairs": size, "ortho": 0, "padded_nt": size * 120,
            })
        choices = Counter([*pending[:min(gate.CAPACITY, total)].tolist(), *groups])
        for record in records:
            counts.append({"negative_counts": [min(gate.CAPACITY, total) + len(groups) - choices[gid]
                                               for gid in record["gids"]]})
        training[step] = {"rank_steps": counts, "shuffle_sha256": tensor_digest(shuffle_order(0, step - 1, len(groups)))}
        for offset, gid in enumerate(groups):
            pending[(total + offset) % gate.CAPACITY] = gid
        total += len(groups)
        queue_fields = {"queue_length": min(gate.CAPACITY, total), "queue_pointer": total % gate.CAPACITY,
                        "queue_total": total, "queue_physical_gid_sha256": tensor_digest(pending)}
        for rank, record in enumerate(records):
            steps[rank][str(step)] = {"batch": record, **queue_fields, "data_seconds": 0.2,
                                     "kernel_seconds": 1.1, "matched_core_seconds": 1.3, "main_loop_seconds": 1.5}
        if step in (gate.SAVE_STEP, gate.END):
            state = toy_payload(step)
            keys = torch.zeros(gate.CAPACITY, 128)
            keys[:min(gate.CAPACITY, total), 0] = 1
            state["queue"] = {"keys": keys, "gids": pending.clone(),
                             "length": min(gate.CAPACITY, total), "pointer": total % gate.CAPACITY, "total": total}
            checkpoint[step] = state
            hashes[str(step)] = {
                "encoder_sha256": gate.state_digest(state["state_dict"], prefix="model."),
                "online_sha256": gate.state_digest(state["state_dict"]),
                "teacher_sha256": gate.state_digest(state["teacher"]),
                "queue_sha256": tensor_digest(keys, pending, torch.tensor([min(gate.CAPACITY, total),
                                                                          total % gate.CAPACITY, total])),
                "rng_sha256": worker.rng_digest(state["rng"][0]),
            }
    for arm in ("G", "resumed_G"):
        branch = arm == "resumed_G"
        first_step = gate.SAVE_STEP if branch else 0
        rank_rows = []
        for rank in range(gate.DEVICES):
            rank_rows.append({
                "rank": rank, "steps": {step: row for step, row in steps[rank].items() if int(step) > first_step},
                "snapshots": hashes,
                "ema": {str(step): {"queued_preupdate_keys": True, "parameters": 79,
                                    "max_abs_error": 0.0, "max_parameter_change": 0.0001}
                        for step in ((65, 66) if branch else (1, 65, 66))},
                "rng_restore": {} if not branch else {
                    "expected_sha256": hashes[str(gate.SAVE_STEP)]["rng_sha256"],
                    "restored_sha256": hashes[str(gate.SAVE_STEP)]["rng_sha256"],
                },
            })
        arms[arm] = {
            "ranks": rank_rows, "training": training, "final": checkpoint[gate.END],
            "summary": {"encoder": {"sha256": hashes[str(gate.END)]["encoder_sha256"]}},
            "start": {"loaded_encoder_sha256": hashes[str(gate.SAVE_STEP)]["encoder_sha256"]},
            "manifest": {"parent": {"checkpoint": parent["path"], "sha256": parent["source_sha256"],
                                    "step": gate.SAVE_STEP}},
            "branch_start": checkpoint[gate.SAVE_STEP],
        }
    return deepcopy(arms["G"]), deepcopy(arms["resumed_G"]), checkpoint[gate.SAVE_STEP], parent


class CheckGate(unittest.TestCase):
    def test_budget_registered_guards(self):
        snapshot = BudgetFixture()
        allowed = 53.75 * gate.GIB
        reserve = gate.budget(snapshot, allowed)
        self.assertEqual(reserve["required_seconds"], 164385)
        self.assertEqual(reserve["required_bytes"], allowed)
        self.assertEqual(reserve["ordinary_disk_slots"], 54)
        self.assertEqual(reserve["g_disk_slots"], 26)
        self.assertEqual(reserve["blockers"], [])
        self.assertEqual(gate.budget(snapshot, allowed - 1)["blockers"],
                         ["Insufficient actual disk for training and diagnostics"])
        self.assertEqual(gate.budget(BudgetFixture(164384), allowed)["blockers"],
                         ["Insufficient conservative research time"])
        self.assertEqual(gate.budget(snapshot, allowed - gate.GIB, diagnostics_used=gate.GIB)["blockers"], [])
        self.assertTrue(gate.budget(snapshot, allowed, handoff=True)["terminal"])
        self.assertTrue(gate.budget(BudgetFixture(inaccessible=True), allowed)["terminal"])
        snapshot.plan["adaptive_ranking"] = {}
        self.assertTrue(gate.budget(snapshot, allowed)["terminal"])

    def test_dryrun_never_opens_cuda_or_writes(self):
        with TemporaryDirectory() as directory:
            out = Path(directory) / "dry-run"
            stdout = StringIO()
            with patch.object(gate, "compute_apps", side_effect=AssertionError("NVML called")), patch.object(
                torch, "empty", side_effect=AssertionError("CUDA allocation attempted")
            ), patch.object(sys, "argv", ["g_gpu_gate", "--out", str(out)]), redirect_stdout(stdout):
                gate.main()
            receipt = json.loads(stdout.getvalue())
            self.assertEqual(receipt["status"], "dry_run")
            self.assertFalse(out.exists())
            self.assertTrue(gate.is_sha(receipt["reviewed_sha256"]))

    def test_budget_blocked_watcher_never_queries_nvml(self):
        with TemporaryDirectory() as directory, patch.object(
            gate, "live_budget", return_value=(SimpleNamespace(), {"terminal": False, "blockers": ["time"]})
        ), patch.object(gate, "sleep", side_effect=InterruptedError("fixture stopped")), patch.object(
            gate, "compute_apps", side_effect=AssertionError("NVML called")
        ), patch.object(torch, "empty", side_effect=AssertionError("CUDA allocation attempted")):
            with self.assertRaisesRegex(InterruptedError, "fixture stopped"):
                gate.wait_for_reservation(Path(directory), {}, {})

    def test_e_isolation_inherited(self):
        EFixtures("test_cpu_window_identity").test_cpu_window_identity()
        EFixtures("test_reservation_check_tolerates_only_gone_owned_rank").test_reservation_check_tolerates_only_gone_owned_rank()
        EFixtures("test_worker_watchdog").test_worker_watchdog()
        self.assertIs(gate.check_reservation, sys.modules["e_gpu_gate"].check_reservation)

    def test_arm_cap_calls_cleanup(self):
        with TemporaryDirectory() as directory:
            start = 1000.0
            launcher = SimpleNamespace(poll=lambda: None, pid=123)
            with patch.object(gate, "monotonic", side_effect=[start, start + 241, start + 241, start + 242]), patch.object(
                gate.subprocess, "Popen", return_value=launcher
            ), patch.object(gate, "check_reservation"), patch.object(gate, "cleanup_arm") as cleanup:
                with self.assertRaisesRegex(ValueError, "execution cap"):
                    gate.run_arm(Path(directory), "G", {"gpu-A", "gpu-B"}, start + 825)
                cleanup.assert_called_once_with(launcher, {})
            receipt = gate.load_json(Path(directory) / "G" / "process.json")
            self.assertEqual(receipt["cleanup_seconds"], 1)

    def test_parent_bytes_are_independent(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "G").mkdir()
            source = out / "G" / "step-00064.ckpt"
            source.write_bytes(b"immutable step 64")
            receipt = gate.prepare_resume(out)
            Path(receipt["path"]).write_bytes(b"child changed")
            self.assertEqual(source.read_bytes(), b"immutable step 64")
            self.assertEqual(receipt["source_sha256"], gate.sha(source))

    def test_mask_hashes_on_real_batches(self):
        facts = gate.load_json(gate.INDEX.with_suffix(".json"))
        for rank in range(gate.DEVICES):
            b0 = worker.TracedB0Stream(gate.INDEX, facts, 0, rank)
            g = GPairStream(gate.INDEX, facts, 0, rank, trace_inputs=True)
            for step in (0, 1):
                baseline = b0["train", step]
                candidate = g["train", step]
                self.assertEqual(baseline[-1]["v1_data_sha256"], candidate[-1]["v1_data_sha256"])
                self.assertEqual(baseline[3], candidate[3])

    def test_matched_timing_and_replay(self):
        direct, resumed, warm, parent = synthetic_arms()
        evidence = gate.verify_g_trace(direct, resumed, warm, parent)
        self.assertEqual(evidence["encoder_difference_from_direct"]["relative_l2"], 0)
        self.assertGreater(evidence["encoder_delta_from_parent"]["relative_l2"], 0)
        self.assertEqual(evidence["end_rank_rng_bitwise_equal_to_direct"], [True, True])
        baseline = deepcopy(direct["ranks"])
        score = gate.compare_timing(baseline, direct["ranks"])
        self.assertEqual(score["G_query_count"], 1134)
        self.assertTrue(score["passes_time_limit"])
        direct["ranks"][0]["steps"]["67"]["main_loop_seconds"] = 10
        self.assertFalse(gate.compare_timing(baseline, direct["ranks"])["passes_time_limit"])
        resumed["ranks"][1]["steps"]["65"]["batch"]["direction_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "resumed rank 1"):
            gate.verify_g_trace(direct, resumed, warm, parent)
        baseline[0]["steps"]["1"]["batch"]["v1_data_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "disagree on masks"):
            gate.compare_timing(baseline, direct["ranks"])

    def test_baseline_worker_uses_the_measured_boundaries(self):
        fake_main = """
def main():
    state = {"step": 0}
    atomic_checkpoint(test_output / "latest.ckpt", {"global_step": 0})
    batches = loader()
    for step in range(1, 85):
        next(batches)
        dist.all_reduce(torch.tensor([1.], dtype=torch.float64))
        state["step"] = step
        if step == 64:
            atomic_checkpoint(test_output / "latest.ckpt", {"global_step": step})
        dist.all_reduce(test_stop, op=dist.ReduceOp.MAX)
"""
        features = torch.zeros((2, 6, 4))
        lengths, pair_types = torch.tensor([4, 3]), torch.tensor([1])
        item = (features, lengths, pair_types, {"pairs": 1, "nt": 7, "ortho": 0},
                {"v1_data_sha256": tensor_digest(features, lengths, pair_types)})
        peaks = {"peak_allocated_bytes": 10, "peak_reserved_bytes": 15, "rank_peak_rss_kib": 1}
        events = []
        stop = SimpleNamespace(dtype=torch.int64, item=lambda: events.append("stop-item"))
        original_clock = worker.monotonic

        def measure():
            events.append("clock")
            return original_clock()

        with TemporaryDirectory() as directory:
            out = Path(directory)
            with patch.dict(worker.b0.__dict__, {"test_output": out, "test_stop": stop}), patch.object(
                worker.b0, "loader", return_value=iter([item] * gate.END)
            ), patch.object(worker.b0, "atomic_checkpoint", side_effect=worker.b0.atomic_checkpoint), patch.object(
                worker.b0, "PairStream", worker.b0.PairStream
            ), patch.object(worker.b0, "main", worker.b0.main), patch.object(
                dist, "all_reduce"
            ), patch.object(torch.cuda, "synchronize"), patch.object(
                torch.cuda, "reset_peak_memory_stats"
            ) as reset, patch.object(worker, "resources", return_value=peaks), patch.object(
                worker, "monotonic", side_effect=measure
            ), patch.dict(
                os.environ, {"LOCAL_RANK": "0"}
            ), patch.object(sys, "argv", ["worker", "B0", "--out", str(out)]):
                exec(fake_main, worker.b0.__dict__)
                worker.main()
            result = gate.load_json(out / "rank-0.json")
            self.assertEqual(set(result["steps"]), {str(step) for step in range(1, 85)})
            self.assertEqual(result["steps"]["84"]["batch"]["nt"], 7)
            self.assertEqual(result["warm_resources"], peaks)
            self.assertTrue(all(row["main_loop_seconds"] >= row["matched_core_seconds"] > 0
                                for row in result["steps"].values()))
            self.assertEqual(torch.load(out / "step-00000.ckpt", weights_only=True)["global_step"], 0)
            self.assertEqual(torch.load(out / "step-00064.ckpt", weights_only=True)["global_step"], 64)
            reset.assert_called_once()
            self.assertEqual(events, ["clock", "clock", "clock", "stop-item", "clock"] * gate.END)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(CheckGate)
    names = [case.id().rsplit(".", 1)[-1] for case in suite]
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if args.out:
        inputs = gate.live_inputs()
        gate.atomic_json(args.out, {
            "status": "passed" if result.wasSuccessful() else "failed", "backend": "cpu",
            "tests": names, "tests_run": result.testsRun, "errors": len(result.errors),
            "failures": len(result.failures), "provenance": inputs,
            "checker_sha256": gate.sha(Path(__file__)),
        })
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
