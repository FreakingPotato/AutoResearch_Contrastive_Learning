"""Append qualified Orthrus trials under a separate, read-first scheduler."""

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
import fcntl
from functools import cmp_to_key
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import stat
from statistics import fmean
from tempfile import NamedTemporaryFile
from time import sleep

from adaptive_evidence import (
    FURTHER_ENTRY, FURTHER_SEED, HERE, METHOD_ENTRY, audit_stage, factorial_differences, file_sha, file_token, is_sha,
    make_job, paired_difference, read_json, require, restore_step, stage_id, validate_d_diagnostic,
    validate_e_preflight, validate_f_cpu, validate_further_receipt, validate_replication_suffix,
)
from g_evidence import validate_g_preflight
import e_walltime

RULE = "scheduler-plan.md"
RULE_SHA = "7a16e41cbe90cf0d5179dbb2b0ac29a641f804d54b45d5b7dde3a54c3e5e75fc"
BASE_JOB_COUNT = 20
G_REVIEWED_JOB_COUNT = 29
G_REVIEWED_ADMISSION_COUNT = 4
G_ORIGINAL_PLAN_SHA = "55fe60d9e351107c3e43783326437e0a422ed9fcd93e4c2163dc19f2cc1c3d64"
LAST_STEP = 20_000
LONG_CURVE_START = 2700
FINAL_RESERVE = 6 * 3600
HANDOFF_SECONDS = 120
DISK_RESERVE = 8 * 1024**3
DISK_PER_JOB = 512 * 1024**2
DISK_PER_G_JOB = 640 * 1024**2
TERMINAL = {"complete", "failed"}
METHODS = ("A", "B", "D", "E", "F", "G")
RANK_TOL = 1e-10


def utc_now():
    return datetime.now(timezone.utc)


def seconds(instant):
    return datetime.fromisoformat(instant).timestamp()


def document_sha(payload):
    return sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def next_step(step):
    return min(step + 900, LAST_STEP)


def remaining_rungs(step):
    return math.ceil((LAST_STEP - step) / 900)


def normal_wall_estimate(path, state):
    if not path.is_file():
        return 2400
    started = {}
    duration = defaultdict(dict)
    for text in path.read_text().splitlines():
        try:
            row = json.loads(text)
        except json.JSONDecodeError:
            continue
        event, job = row.get("event"), row.get("job")
        info = state.get("jobs", {}).get(job, {})
        if info.get("status") != "complete" or info.get("train_attempts") != 1 or info.get("evaluation_attempts") != 1:
            continue
        if event == "process_started":
            started[job, row["stage"]] = seconds(row["time_utc"])
        if event == "process_exited" and (job, row["stage"]) in started:
            stage = row["stage"]
            duration[job][stage] = max(0, seconds(row["time_utc"]) - started.pop((job, stage)))
    recent = []
    for job, stages in duration.items():
        train = stages.get("training", state["jobs"][job].get("training_elapsed_seconds", 0))
        if train > 0 and stages.get("evaluation", 0) > 0:
            recent.append(train + stages["evaluation"])
    recent = recent[-8:]
    if len(recent) < 2:
        return 2400
    percentile = sorted(recent)[math.ceil(0.75 * len(recent)) - 1]
    return max(2100, percentile + 60)


def g_original_prefix(plan):
    jobs = plan["jobs"]
    admissions = plan["adaptive_admissions"]
    prefix = {key: value for key, value in plan.items() if key != "adaptive_ranking"}
    prefix["jobs"] = jobs[:G_REVIEWED_JOB_COUNT]
    prefix["adaptive_admissions"] = admissions[:G_REVIEWED_ADMISSION_COUNT]
    require(sha256(json_bytes(prefix)).hexdigest() == G_ORIGINAL_PLAN_SHA,
            "The reviewed 29-job plan or its original decisions changed.")
    tail = [job for job in jobs[G_REVIEWED_JOB_COUNT:] if not job.get("post_lock_replication")]
    require(jobs[G_REVIEWED_JOB_COUNT:G_REVIEWED_JOB_COUNT + len(tail)] == tail,
            "Post-lock replication is not a contiguous suffix.")
    cursor = 0
    decisions = {admission["id"] for admission in admissions[:G_REVIEWED_ADMISSION_COUNT]}
    seen = {job["id"] for job in jobs[:G_REVIEWED_JOB_COUNT]}
    for admission in admissions[G_REVIEWED_ADMISSION_COUNT:]:
        identifiers = admission["jobs"]
        group = tail[cursor:cursor + len(identifiers)]
        require(identifiers and is_sha(admission["id"]) and admission["id"] not in decisions
                and [job["id"] for job in group] == identifiers
                and len(set(identifiers)) == len(identifiers) and not seen.intersection(identifiers),
                "An adaptive append is missing, reordered or duplicated.")
        seen.update(identifiers)
        decisions.add(admission["id"])
        method, kind = admission["method"], admission["kind"]
        require(kind in {"append", "paired_curve", e_walltime.EVENT} and (method is None or method in METHODS),
                "An append has an unregistered kind or method.")
        if kind == e_walltime.EVENT:
            cursor += len(group)
            continue
        for job in group:
            arm = next((label for label, entry in METHOD_ENTRY.items() if job.get("entry") == entry), None)
            if arm is None:
                entry = job.get("entry")
                tag = next((name.lower() for name, file in FURTHER_ENTRY.items() if entry == file), None)
                require(tag and method is None and kind == "append"
                        and job == {"id": f"further-20k-{tag}-s{FURTHER_SEED}-v1", "entry": entry,
                                    "seed": FURTHER_SEED, "adaptive_decision_sha256": admission["id"]},
                        "An appended warm-start job differs from its canonical definition.")
                continue
            step = restore_step(job, plan)
            seed = job["seed"]
            require(type(seed) is int and seed in (0, 1, 2) and type(step) is int
                    and (step == LAST_STEP or step in range(900, LAST_STEP, 900))
                    and (arm == method and kind == "append" and seed < 2 and step in (900, 1800, 2700)
                         or kind == "paired_curve" and arm in {"B0", method})
                    and job == {**make_job(arm, seed, step), "adaptive_decision_sha256": admission["id"]},
                    "An adaptive stage differs from its registered method, seed, or parent.")
        cursor += len(group)
    require(cursor == len(tail), "The plan contains unrecorded adaptive jobs.")
    e_walltime.history(plan)


def allocated_run_bytes(root):
    seen, total = set(), 0
    for path in root.rglob("*"):
        info = path.lstat()
        identity = info.st_dev, info.st_ino
        if stat.S_ISREG(info.st_mode) and identity not in seen:
            total += info.st_blocks * 512
            seen.add(identity)
    return total


@dataclass
class Proposal:
    action: str
    reason: str
    jobs: list = field(default_factory=list)
    evidence: dict = field(default_factory=dict)
    ranking: dict | None = None
    method: str | None = None


class Schedule:
    def __init__(self, directory, plan_path, state_path, now):
        self.directory = directory.resolve()
        self.plan_path = plan_path.resolve()
        self.state_path = state_path.resolve()
        self.plan_bytes = self.plan_path.read_bytes()
        self.plan_sha = sha256(self.plan_bytes).hexdigest()
        self.plan = json.loads(self.plan_bytes)
        g_original_prefix(self.plan)
        if any(job.get("post_lock_replication") for job in self.plan["jobs"]):
            require((self.directory / "finalizer-ready.json").is_file()
                    and (self.directory / "gpu-released-for-replication.json").is_file(),
                    "A replication suffix needs the frozen handoff and GPU-release receipt.")
        self.state = read_json(state_path)
        self.now = now
        self.rules_sha = file_sha(self.directory / RULE)
        require(self.rules_sha == RULE_SHA, "The scheduler policy does not match the reviewed rules.")
        self.panel = read_json(self.directory / "evaluation" / "panel.json")
        require(file_sha(self.directory / "evaluation" / "panel.json") == self.plan["panel_sha256"]
                and file_sha(self.directory / "evaluation" / "validation_probe.py") == self.plan["probe_source_sha256"],
                "The fixed exploration protocol has changed.")
        self.jobs = {job["id"]: job for job in self.plan["jobs"]}
        require(len(self.jobs) == len(self.plan["jobs"]), "Duplicate job id in plan.")
        self.job_state = self.state.get("jobs", {})
        require(all(entry["definition"] == self.jobs.get(name) for name, entry in self.job_state.items()),
                "A previously accepted definition has changed.")
        self.pending = [job for job in self.jobs.values() if not self.done(job["id"])]
        self.deadline_delay = seconds(self.plan["deadline_utc"]) - now.timestamp()
        self.job_budget = self.plan["train_seconds"] + self.plan["evaluation_timeout_seconds"] + HANDOFF_SECONDS
        self.remaining_time = self.deadline_delay - FINAL_RESERVE - sum(self.pending_cost(job) for job in self.pending)
        self.duration_estimate = normal_wall_estimate(self.directory / "supervisor.log", self.state)
        self.free_bytes = shutil.disk_usage(self.directory).free
        self.disk_costs = {"ordinary": DISK_PER_JOB, "G": DISK_PER_G_JOB}
        for name, job in self.jobs.items():
            if self.done(name) and not job.get("archive"):
                arm = "G" if job.get("entry") == METHOD_ENTRY["G"] else "ordinary"
                self.disk_costs[arm] = max(self.disk_costs[arm], allocated_run_bytes(self.directory / "runs" / name))
        self.evidence, self.blocked = {}, {}
        self.reservations = {}
        self._read_evidence()
        events = e_walltime.history(self.plan)
        self.e_terminal = recorded_e_terminal(self.directory / "adaptive-decisions.jsonl", events[0]["id"]) if events else None
        if self.g_admitted():
            self.g_budget_terminal = g_recorded_terminal(self, self.directory / "adaptive-decisions.jsonl")

    def done(self, name):
        return self.job_state.get(name, {}).get("status") in TERMINAL

    def pending_cost(self, job):
        entry = self.job_state.get(job["id"], {})
        cost = self.job_budget
        if job.get("archive") or entry.get("training_verified"):
            cost -= self.plan["train_seconds"]
        return cost

    def _read_evidence(self):
        for name, job in self.jobs.items():
            entry = self.job_state.get(name, {})
            if entry.get("status") != "complete" or job.get("entry") not in METHOD_ENTRY.values():
                continue
            try:
                self.evidence[name] = audit_stage(self.directory, self.plan, self.panel, job, entry, self.evidence)
            except (OSError, ValueError, KeyError, RuntimeError, TypeError, EOFError) as exc:
                self.blocked[name] = str(exc)

    def pair(self, method, seed, step):
        b0 = self.evidence.get(stage_id("B0", seed, step))
        variant = self.evidence.get(stage_id(method, seed, step))
        if b0 is None or variant is None:
            return None
        try:
            delta = paired_difference(b0, variant)
        except (ValueError, KeyError) as exc:
            self.blocked[variant.job["id"]] = str(exc)
            return None
        return {"seed": seed, "step": step, "delta": delta, "baseline": b0.receipt(), "candidate": variant.receipt()}

    def budget(self, jobs):
        return self.budget_slots(len(jobs), sum(job.get("entry") == METHOD_ENTRY["G"] for job in jobs))

    def disk_need(self, slots, g_slots=0):
        costs = getattr(self, "disk_costs", {"ordinary": DISK_PER_JOB, "G": DISK_PER_G_JOB})
        g_pending = sum(job.get("entry") == METHOD_ENTRY["G"] for job in self.pending)
        g_total = g_pending + g_slots
        return DISK_RESERVE + (len(self.pending) + slots - g_total) * costs["ordinary"] + g_total * costs["G"]

    def budget_slots(self, slots, g_slots=0):
        if self.remaining_time < slots * self.job_budget:
            return "Insufficient reserved time for the next complete group."
        if self.free_bytes < self.disk_need(slots, g_slots):
            return "Insufficient free disk after checkpoint and evaluation allowance."
        return None

    def initial_done(self):
        return all(self.done(job["id"]) for job in self.plan["jobs"][:BASE_JOB_COUNT])

    def diagnostic_d(self):
        """Prepare the pre-registered two-seed D comparison and its eligible extensions."""
        starts = [stage_id("D", seed, 900) for seed in (0, 1)]
        if not all(name in self.jobs for name in starts):
            b0 = self.evidence.get(stage_id("B0", 0, 900))
            if b0 is None:
                return None, True
            try:
                proof = validate_d_diagnostic(self.directory, b0)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.blocked["D diagnostic"] = str(exc)
                return None, not self.initial_done()
            return Proposal("append", "Both SyncBatchNorm diagnostics passed.",
                            [make_job("D", seed, 900) for seed in (0, 1) if starts[seed] not in self.jobs],
                            proof, method="D"), True

        first = [self.pair("D", seed, 900) for seed in (0, 1)]
        if not all(self.done(name) for name in starts):
            return None, True
        if not all(item and item["delta"] > 0 for item in first):
            self.blocked["D continuation"] = "D did not achieve positive complete 900-step differences on both seeds."
            return None, False

        for step in (1800, 2700):
            proposed = []
            for seed in (0, 1):
                name = stage_id("D", seed, step)
                parent = self.pair("D", seed, step - 900)
                control = self.evidence.get(stage_id("B0", seed, step))
                if parent and control and name not in self.jobs:
                    proposed.append(make_job("D", seed, step))
            if proposed:
                proof = {"screening_pairs": first, "extension_pairs": [
                    self.pair("D", job["seed"], job["parent_step"]) for job in proposed
                ], "same_step_controls": [
                    self.evidence[stage_id("B0", job["seed"], step)].receipt() for job in proposed
                ]}
                return Proposal("append", "Extend D following two positive 900-step screening differences.",
                                proposed, proof, method="D"), True
            if any(stage_id("D", seed, step) in self.jobs and not self.done(stage_id("D", seed, step))
                   for seed in (0, 1)):
                return None, True
        return None, False

    def further(self):
        jobs = [{"id": f"further-20k-{method.lower()}-s{FURTHER_SEED}-v1", "entry": entry, "seed": FURTHER_SEED}
                for method, entry in FURTHER_ENTRY.items()]
        jobs = [job for job in jobs if job["id"] not in self.jobs]
        if not jobs:
            return None
        screening = [self.pair(method, 0, 900) for method in ("A", "B")]
        if not all(screening):
            return None
        try:
            proof = validate_further_receipt(self.directory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            self.blocked["20k warm start"] = str(exc)
            return None
        return Proposal("append", "Both short-screening variants and the matched 20k reset receipt are verified.", jobs,
                        {"verification": proof, "screening_pairs": screening})

    def padding_e(self):
        starts = [stage_id("E", seed, 900) for seed in (0, 1)]
        if not all(name in self.jobs for name in starts):
            baseline = self.evidence.get(stage_id("B0", 0, 900))
            if baseline is None:
                return None, not self.initial_done()
            try:
                preflight = validate_e_preflight(self.directory, baseline)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                self.blocked["E GPU preflight"] = str(exc)
                return None, not self.initial_done()
            jobs = [make_job("E", seed, 900) for seed in (0, 1) if starts[seed] not in self.jobs]
            preregistered = [make_job("E", seed, step) for seed in (0, 1) for step in (900, 1800, 2700)
                             if stage_id("E", seed, step) not in self.jobs]
            reason = self.budget(preregistered)
            if reason:
                self.blocked["E pre-registered comparison"] = reason
                return None, not self.initial_done()
            return Proposal("append", "E passed the real synchronized throughput and recovery gate.",
                            jobs, preflight, method="E"), True

        return self.screening_extensions("E")

    def screening_extensions(self, method):
        waiting = False
        for step in (1800, 2700):
            jobs, proofs = [], []
            for seed in (0, 1):
                name = stage_id(method, seed, step)
                parent = stage_id(method, seed, step - 900)
                control = stage_id("B0", seed, step)
                if name in self.jobs:
                    waiting |= not self.done(name)
                    if method == "G" and self.done(name) and name not in self.evidence:
                        self.blocked[name] = self.blocked.get(name, "Admitted G stage has no eligible exact checkpoint.")
                    continue
                if parent not in self.jobs:
                    if method == "G" and parent in self.blocked:
                        self.blocked[name] = "An earlier G stage permanently blocked this seed."
                    continue
                if method == "G" and (self.done(parent) and parent not in self.evidence
                                      or self.done(control) and control not in self.evidence):
                    self.blocked[name] = "An exact G parent or same-step B0 comparison permanently failed."
                    continue
                if not self.done(parent) or not self.done(control):
                    waiting = True
                    continue
                previous = self.pair(method, seed, step - 900)
                if previous is None or control not in self.evidence:
                    self.blocked[name] = "An exact parent or same-step B0 comparison is unavailable."
                    continue
                jobs.append(make_job(method, seed, step))
                proofs.append({"parent_pair": previous, "same_step_control": self.evidence[control].receipt()})
            if jobs:
                return Proposal("append", f"Advance the pre-registered {method} comparison regardless of early score direction.",
                                jobs, {"stage_proofs": proofs}, method=method), True
        return None, waiting

    def uncommitted_screening(self, method):
        """Count only unscheduled stages that an intact branch can still reach."""
        starts = [stage_id(method, seed, 900) for seed in (0, 1)]
        if method == "D":
            for seed, start in enumerate(starts):
                if self.done(start) and start not in self.evidence:
                    return []
                if self.done(start) and self.done(stage_id("B0", seed, 900)):
                    paired = self.pair("D", seed, 900)
                    if not paired or paired["delta"] <= 0:
                        return []
        if method == "E" and not any(name in self.jobs for name in starts):
            try:
                gate = read_json(self.directory / "diagnostics" / "E-preflight" / "receipt.json")
                if gate["status"] not in {"waiting", "running", "passed"}:
                    return []
                if gate["status"] == "passed":
                    baseline = self.evidence.get(stage_id("B0", 0, 900))
                    if baseline is not None:
                        validate_e_preflight(self.directory, baseline)
            except FileNotFoundError:
                pass
            except (ValueError, KeyError, TypeError, RuntimeError, OSError):
                return []
        open_jobs = []
        for seed in (0, 1):
            for step in (900, 1800, 2700):
                name, control = stage_id(method, seed, step), stage_id("B0", seed, step)
                if (self.done(name) and name not in self.evidence) or (
                    self.done(control) and control not in self.evidence
                ):
                    break
                if self.done(name) and self.done(control) and self.pair(method, seed, step) is None:
                    break
                if name not in self.jobs:
                    open_jobs.append(name)
        return open_jobs

    def f_admission_budget(self):
        f = self.uncommitted_screening("F")
        d = self.uncommitted_screening("D")
        e = self.uncommitted_screening("E")
        primary_pairs = remaining_rungs(LONG_CURVE_START)
        primary_slots = 2 * primary_pairs
        return {
            "F_uncommitted_jobs": f, "D_conditional_uncommitted_jobs": d, "E_conditional_uncommitted_jobs": e,
            "primary_seed0_pairs_from_2700": primary_pairs, "primary_seed0_reserved_jobs": primary_slots,
            "reserved_jobs": len(f) + len(d) + len(e) + primary_slots,
        }

    def factor_f(self):
        starts = [stage_id("F", seed, 900) for seed in (0, 1)]
        if all(name in self.jobs for name in starts):
            return self.screening_extensions("F")
        try:
            proof = validate_f_cpu(self.directory)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self.blocked["F CPU qualification"] = str(exc)
            return None, not self.initial_done()
        reserve = self.f_admission_budget()
        self.reservations["F"] = {**reserve, "cpu_receipt_sha256": proof["cpu_receipt_sha256"]}
        jobs = [make_job("F", seed, 900) for seed in (0, 1)
                if starts[seed] not in self.jobs and starts[seed] in reserve["F_uncommitted_jobs"]]
        committed = sum(stage_id("F", seed, step) in self.jobs
                        for seed in (0, 1) for step in (900, 1800, 2700))
        if len(reserve["F_uncommitted_jobs"]) + committed != 6:
            self.blocked["F pre-registered comparison"] = "Both preregistered seeds require an intact B0 chain."
            return None, False
        reason = self.budget_slots(reserve["reserved_jobs"])
        if reason:
            self.blocked["F pre-registered comparison"] = reason
            return None, not self.initial_done()
        return Proposal("append", "F passed the CPU reference and retains the complete seed-0 curve budget.",
                        jobs, {"f_cpu_preflight": proof, "f_admission_budget": reserve}, method="F"), True

    def g_admitted(self):
        return any(job.get("entry") == METHOD_ENTRY["G"] for job in self.jobs.values())

    def g_admission_budget(self):
        originals = {method: self.uncommitted_screening(method) for method in ("D", "E", "F")}
        screening = [make_job("G", seed, step) for seed in (0, 1) for step in (900, 1800, 2700)]
        primary = 2 * remaining_rungs(LONG_CURVE_START)
        slots = sum(map(len, originals.values())) + primary + len(screening)
        g_slots = primary // 2 + len(screening)
        return {"uncommitted_original_jobs": originals, "G_reserved_jobs": screening,
                "primary_seed0_reserved_jobs": primary, "reserved_jobs": slots, "G_disk_slots": g_slots,
                "required_time_seconds": slots * self.job_budget, "required_free_bytes": self.disk_need(slots, g_slots)}

    def momentum_g(self):
        first = [make_job("G", seed, 900) for seed in (0, 1)]
        if self.g_admitted():
            require(all(job["id"] in self.jobs for job in first), "G must begin with both registered seeds.")
            return self.screening_extensions("G")
        if (self.plan.get("adaptive_ranking") is not None or (self.directory / "finalizer-ready.json").exists()
                or not any(job.get("entry") in METHOD_ENTRY.values() and restore_step(job, self.plan) <= LONG_CURVE_START
                           for job in self.pending)):
            self.blocked["G admission"] = "The original comparison window has closed."
            return None, False
        controls = [stage_id("B0", seed, step) for seed in (0, 1) for step in (900, 1800, 2700)]
        if any(name not in self.jobs or (self.done(name) and name not in self.evidence) for name in controls):
            self.blocked["G admission"] = "The full two-seed B0 comparison is unavailable."
            return None, False
        if controls[0] not in self.evidence:
            self.blocked["G admission"] = "B0 seed 0 lacks its verified first checkpoint."
            return None, False
        reserve = self.g_admission_budget()
        self.reservations["G"] = reserve
        reason = self.budget_slots(reserve["reserved_jobs"], reserve["G_disk_slots"])
        if reason:
            self.blocked["G admission"] = reason
            return None, False
        try:
            proof = validate_g_preflight(self.directory, self.evidence[controls[0]])
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError) as exc:
            self.blocked["G admission"] = str(exc)
            return None, False
        return Proposal("append", "G passed its sealed two-GPU gate and retains the six-stage allowance.", first,
                        {"g_preflight": proof, "g_admission_budget": reserve}, method="G"), True

    def proposal_slots(self, proposal):
        if proposal.action == e_walltime.EVENT:
            budget = proposal.evidence["e_walltime"]["budget"]
            return budget["total_unsubmitted_jobs"], budget["g_unsubmitted_jobs"]
        if "g_preflight" in proposal.evidence:
            reserve = proposal.evidence["g_admission_budget"]
            return reserve["reserved_jobs"], reserve["G_disk_slots"]
        jobs = proposal.jobs
        ids = {job["id"] for job in jobs}
        g_count = sum(job.get("entry") == METHOD_ENTRY["G"] for job in jobs)
        if "f_cpu_preflight" in proposal.evidence:
            slots = proposal.evidence["f_admission_budget"]["reserved_jobs"]
        else:
            slots = len(jobs)
        if (self.g_admitted() and not self.plan.get("adaptive_ranking") and proposal.ranking is None
                and proposal.action in {"append", "reclaim"}):
            primary = remaining_rungs(LONG_CURVE_START)
            if "f_cpu_preflight" not in proposal.evidence:
                originals = {name for method in ("D", "E", "F") for name in self.uncommitted_screening(method)}
                slots += 2 * primary + len(originals - ids)
            if not getattr(self, "g_budget_terminal", None):
                g_pending = sum(name not in ids for name in self.uncommitted_screening("G"))
                slots += g_pending
                g_count += g_pending + primary
        if proposal.action in {"paired_curve", "reclaim"}:
            slots += len(set(getattr(self, "e_open", ())) - ids)
        return slots, g_count

    def rank_methods(self):
        formal = []
        exploratory = []
        for method in METHODS:
            pairs = [pair for seed in (0, 1) if (pair := self.pair(method, seed, LONG_CURVE_START))]
            if not pairs or (method == "G" and len(pairs) != 2):
                continue
            deltas = [pair["delta"] for pair in pairs]
            row = {
                "method": method, "entry": METHOD_ENTRY[method], "eligible_seeds": [pair["seed"] for pair in pairs],
                "both_positive": len(pairs) == 2 and all(delta > 0 for delta in deltas),
                "mean_delta": fmean(deltas), "minimum_delta": min(deltas), "pairs": pairs,
            }
            (formal if len(pairs) == 2 else exploratory).append(row)

        def compare(a, b):
            if a["both_positive"] != b["both_positive"]:
                return -1 if a["both_positive"] else 1
            for field_name in ("mean_delta", "minimum_delta"):
                if abs(a[field_name] - b[field_name]) > RANK_TOL:
                    return -1 if a[field_name] > b[field_name] else 1
            return METHODS.index(a["method"]) - METHODS.index(b["method"])

        candidates = sorted(formal, key=cmp_to_key(compare)) if formal else exploratory
        attribution = {}
        for seed in (0, 1):
            a = self.pair("A", seed, LONG_CURVE_START)
            b = self.pair("B", seed, LONG_CURVE_START)
            if a and b:
                attribution[str(seed)] = {
                    "b_minus_a": b["delta"] - a["delta"],
                    "a_score_sha256": a["candidate"]["score_sha256"],
                    "b_score_sha256": b["candidate"]["score_sha256"],
                }
        return {
            "optimizer_step": LONG_CURVE_START, "candidates": candidates,
            "formal_two_seed_ranking": bool(formal), "attribution": attribution,
            "dcl_factorial": factorial_differences(self.evidence),
            "g_2700_paired_validation": [pair for seed in (0, 1) if (pair := self.pair("G", seed, LONG_CURVE_START))],
            "selection_status": "directionally_positive" if candidates and candidates[0]["both_positive"] else "exploratory",
        }

    def next_group(self, method, seed, start=LONG_CURVE_START):
        methods = ("B0", method) if method else ("B0",)
        evidence = self.pair(method, seed, start) if method else self.evidence.get(stage_id("B0", seed, start))
        if evidence is None:
            if start != 900 or seed != 2:
                return "blocked", start, [], None
            step = 900
        else:
            step = next_step(start)
        deepest = start if evidence else 0
        while deepest < LAST_STEP:
            group = [make_job(arm, seed, step) for arm in methods]
            complete = self.pair(method, seed, step) if method else self.evidence.get(stage_id("B0", seed, step))
            if complete is not None:
                deepest, evidence = step, complete
                step = next_step(step)
                continue
            existing = [job for job in group if job["id"] in self.jobs]
            if any(self.done(job["id"]) and job["id"] not in self.evidence for job in existing):
                return "blocked", deepest, [], evidence
            if len(existing) == len(group):
                status = "blocked" if all(self.done(job["id"]) for job in existing) else "pending"
                return status, deepest, [], evidence
            if any(not self.done(job["id"]) for job in existing):
                return "pending", deepest, [], evidence
            added = [job for job in group if job["id"] not in self.jobs]
            return "ready", deepest, added, evidence
        return "at_limit", deepest, [], evidence

    def curve_candidates(self, ranking):
        candidates = ranking["candidates"]
        last = next((event["method"] for event in reversed(self.plan.get("adaptive_admissions", []))
                     if event["kind"] == "paired_curve"), None)
        methods = [item["method"] for item in candidates]
        if last in methods:
            candidates = candidates[methods.index(last):]
        return candidates

    def active_method(self, ranking):
        return next((row["method"] for row in self.curve_candidates(ranking)
                     if any(self.next_group(row["method"], seed)[0] != "blocked"
                            for seed in row["eligible_seeds"])), None)

    def primary_missing(self, method, frontier):
        missing = []
        while frontier < LAST_STEP:
            frontier = next_step(frontier)
            missing.extend(job for arm in ("B0", method)
                           if (job := make_job(arm, 0, frontier))["id"] not in self.jobs)
        return missing

    def end_walltime(self, reason, **proof):
        view = self.e_view
        released = [name for name, item in view["stages"].items() if item["status"] == "unsubmitted"]
        terminal = {"booking_decision_sha256": view["booking_decision_sha256"], "reason": reason,
                    "released_jobs": released, **proof}
        if view["booking_decision_sha256"] and not getattr(self, "e_terminal", None) and released:
            self.e_terminal = terminal
            self.e_new_terminal = terminal
        view.update(status=reason, terminal=getattr(self, "e_terminal", None))
        for name in released:
            view["stages"][name]["status"] = "released_" + reason
        self.e_open = ()

    def prepare_walltime(self):
        self.e_open = ()
        self.e_view = None
        ranking = self.plan.get("adaptive_ranking")
        if (not ranking or not ranking["candidates"] or ranking["formal_two_seed_ranking"] is not True
                or ranking["optimizer_step"] != LONG_CURVE_START):
            return
        events = e_walltime.history(self.plan)
        if not any(event["kind"] == "paired_curve" and event["method"]
                   for event in self.plan.get("adaptive_admissions", [])):
            return
        active = self.active_method(ranking)
        if ranking["candidates"][0]["method"] == "E" and not events:
            return
        ledger = e_walltime.stage_ledger(self)
        self.e_view = {"protocol_sha256": e_walltime.PROTOCOL_SHA, "frozen_ranking_sha256": e_walltime.ranking_pin(ranking),
                       "booking_decision_sha256": events[0]["id"] if events else None, "active_primary_method": active,
                       "status": "reserved" if events else "eligible", "stages": ledger}
        if getattr(self, "e_terminal", None):
            self.end_walltime(self.e_terminal["reason"])
            return
        regular_e = active == "E" or any(event["kind"] == "paired_curve" and event["method"] == "E"
                                         for event in self.plan.get("adaptive_admissions", []))
        if active is None or regular_e:
            self.end_walltime("regular_e_takeover" if regular_e else "regular_primary_unavailable")
            return
        active_row = next(row for row in ranking["candidates"] if row["method"] == active)
        if (active_row["eligible_seeds"] != [0, 1]
                or active_row["pairs"] != [self.pair(active, seed, LONG_CURVE_START) for seed in (0, 1)]):
            self.end_walltime("unavailable_anchor_chain")
            return
        if self.deadline_delay <= FINAL_RESERVE:
            self.end_walltime("final_reserve")
            return
        try:
            e_walltime.protocol_pin(self.directory)
            if events:
                verify_e_booking(self.directory / "adaptive-decisions.jsonl", events[0])
            anchors = e_walltime.anchor_evidence(self)
        except (OSError, ValueError, KeyError) as exc:
            self.blocked["E wall-time evidence"] = str(exc)
            self.end_walltime("unavailable_evidence")
            return
        if anchors is None:
            self.end_walltime("unavailable_anchor_chain")
            return
        self.e_anchors = anchors
        if events:
            self.e_open = tuple(name for name, item in ledger.items() if item["status"] == "unsubmitted")
            if not self.e_open and not any(item["status"] == "pending" for item in ledger.values()):
                self.e_view["status"] = "settled"

    def walltime_budget(self, active, requested):
        # Pending jobs are already deducted by remaining_time and represented in disk_need.
        disk_jobs = {job["id"]: job for job in requested}
        original = []
        for method in ("D", "E", "F", "G"):
            if (method == "G" and getattr(self, "g_budget_terminal", None)
                    or not all(stage_id(method, seed, 900) in self.jobs for seed in (0, 1))):
                continue
            uncommitted = set(self.uncommitted_screening(method))
            original.extend(make_job(method, seed, step) for seed in (0, 1) for step in (900, 1800, 2700)
                            if stage_id(method, seed, step) in uncommitted)
        primary_status, frontier, _, _ = self.next_group(active, 0)
        primary = self.primary_missing(active, frontier) if primary_status != "blocked" else []
        for job in original + primary:
            disk_jobs.setdefault(job["id"], job)
        require(not set(disk_jobs).intersection(self.jobs), "E wall-time budget double-counted queued work.")
        slots = len(disk_jobs)
        g_slots = sum(job["entry"] == METHOD_ENTRY["G"] for job in disk_jobs.values())
        return {"unsubmitted_e_jobs": [job["id"] for job in requested],
                "unsubmitted_original_jobs": [job["id"] for job in original],
                "protected_primary_seed0_jobs": [job["id"] for job in primary],
                "primary_seed0_frontier_step": frontier, "primary_seed0_status": primary_status,
                "total_unsubmitted_jobs": slots, "g_unsubmitted_jobs": g_slots,
                "required_seconds": slots * self.job_budget, "required_free_bytes": self.disk_need(slots, g_slots),
                "available_seconds": self.remaining_time, "usable_starting_free_bytes": self.free_bytes}

    def walltime_proposal(self):
        view = self.e_view
        if not view or view["status"] not in {"eligible", "reserved"}:
            return None
        ledger = view["stages"]
        booked = view["booking_decision_sha256"]
        jobs = e_walltime.next_diagnostics(ledger)
        if not jobs:
            return None
        requested = [e_walltime.diagnostic_job(seed, step) for step in e_walltime.STEPS for seed in e_walltime.SEEDS
                     if not booked or stage_id("E", seed, step) in self.e_open]
        budget = self.walltime_budget(view["active_primary_method"], requested)
        view["budget"] = budget
        reason = self.budget_slots(budget["total_unsubmitted_jobs"], budget["g_unsubmitted_jobs"])
        if reason:
            self.blocked["E wall-time surplus"] = reason
            if booked and not self.pending:
                self.end_walltime("budget_exhausted_terminal", budget=budget)
            return None
        parents = [self.evidence[job["parent"]].receipt() for job in jobs]
        proof = {**view, "anchor_pairs": self.e_anchors, "parent_checkpoints": parents,
                 "booked_jobs": requested if not booked else None}
        return Proposal(e_walltime.EVENT, "Spend surplus on the registered E wall-time comparison.", jobs,
                        {"e_walltime": proof}, method="E")

    def long_curve(self, ranking):
        for row in self.curve_candidates(ranking):
            method = row["method"]
            eligible = row["eligible_seeds"]
            branches = {seed: self.next_group(method, seed) for seed in eligible}
            if all(branch[0] == "blocked" for branch in branches.values()):
                self.blocked[f"{method} long curve"] = "No eligible seed can continue its verified parent chain."
                continue
            if all(branch[0] == "at_limit" for branch in branches.values()):
                if eligible != [0, 1]:
                    return None
                seed2 = self.next_group(method, 2, start=900)
                if seed2[0] == "ready":
                    return self.curve_proposal(method, 2, seed2, ranking, "Run the pre-registered third training seed.")
                return None
            if any(branch[0] == "pending" for branch in branches.values()):
                return None
            ready = sorted((seed for seed, branch in branches.items() if branch[0] == "ready"),
                           key=lambda seed: (branches[seed][1], seed))
            if not ready:
                return None
            seed = ready[0]
            if seed == 1 and 0 in ready:
                primary = self.primary_missing(method, branches[0][1])
                others = branches[1][2]
                unit = self.job_budget if stage_id("F", 0, 900) in self.jobs or self.g_admitted() else self.duration_estimate
                slots = primary + others
                g_count = sum(job["entry"] == METHOD_ENTRY["G"] for job in slots)
                claimed = len(getattr(self, "e_open", ()))
                path_cost = len(primary) * unit + (len(others) + claimed) * self.job_budget
                if self.remaining_time < path_cost or getattr(self, "free_bytes", math.inf) < self.disk_need(len(slots) + claimed, g_count):
                    seed = 0
            return self.curve_proposal(method, seed, branches[seed], ranking,
                                       "Continue the frozen candidate and B0 from their exact shared checkpoint.")

        baseline = {seed: self.next_group(None, seed) for seed in (0, 1)}
        ready = [seed for seed in sorted(baseline, key=lambda seed: (baseline[seed][1], seed))
                 if baseline[seed][0] == "ready"]
        if ready and not any(branch[0] == "pending" for branch in baseline.values()):
            seed = ready[0]
            return self.curve_proposal(None, seed, baseline[seed], ranking,
                                       "Preserve the B0 learning curve after candidate chains were unavailable.")
        return None

    def curve_proposal(self, method, seed, branch, ranking, reason):
        _, step, jobs, proof = branch
        input_receipts = {} if proof is None else proof if isinstance(proof, dict) else {"baseline": proof.receipt()}
        if jobs and jobs[0].get("parent"):
            target = jobs[0]["target_steps"]
            matched_baseline = self.evidence.get(stage_id("B0", seed, target))
            if matched_baseline is not None:
                input_receipts = {**input_receipts, "reused_control": matched_baseline.receipt()}
        return Proposal("paired_curve", reason, jobs, {"seed": seed, "frontier_step": step, "parent_pair": input_receipts},
                        ranking, method)

    def choose(self):
        ranked = self.plan.get("adaptive_ranking")
        self.prepare_walltime()
        if self.deadline_delay <= FINAL_RESERVE:
            action = "wait" if self.pending else "finalize"
            if self.g_admitted() and (unreachable := self.uncommitted_screening("G")):
                self.blocked["G incomplete at final reserve"] = unreachable
            ranking = ranked if ranked is not None else self.rank_methods()
            return Proposal(action, "The six-hour confirmation and official-test reserve has started.", ranking=ranking)
        if not ranked:
            d, waiting_for_d = self.diagnostic_d()
            e, waiting_for_e = self.padding_e()
            f, waiting_for_f = self.factor_f()
        else:
            d, waiting_for_d = None, False
            e, waiting_for_e = None, False
            f, waiting_for_f = None, False
        additions = [item for item in (d, self.further(), e, f) if item is not None]
        for proposal in additions:
            reason = self.budget_slots(*self.proposal_slots(proposal))
            if reason is None:
                return proposal
            self.blocked[proposal.method or "20k warm start"] = reason
        if ranked is None and not getattr(self, "g_budget_terminal", None):
            g, waiting_for_g = self.momentum_g()
            if g is not None:
                reason = self.budget_slots(*self.proposal_slots(g))
                if reason is None:
                    return g
                self.blocked["G comparison allowance"] = reason
                if self.g_admitted() and "disk" in reason and not self.pending:
                    g.action, g.reason = "reclaim", reason
                    return g
                if self.g_admitted() and not self.pending:
                    self.g_budget_terminal = {
                        "resource": "time", "uncommitted_jobs": self.uncommitted_screening("G"),
                        "required_seconds": self.proposal_slots(g)[0] * self.job_budget,
                        "available_seconds": self.remaining_time,
                    }
                    self.blocked["G budget_exhausted_terminal"] = self.g_budget_terminal
                    return self.choose()
            if self.g_admitted() and waiting_for_g:
                return Proposal("wait", "The admitted G comparison still has a reachable, unresolved stage.")
        if not self.initial_done():
            return Proposal("wait", "The initially committed jobs are still producing paired evidence.")
        if waiting_for_d and self.pending:
            return Proposal("wait", "The admitted D screening or extension is still running.")
        if waiting_for_e and self.pending:
            return Proposal("wait", "The admitted E comparison must settle before freezing the two-seed ranking.")
        if waiting_for_f and self.pending:
            return Proposal("wait", "The admitted F comparison must settle before freezing the two-seed ranking.")
        if ranked is None:
            ranked = self.rank_methods()
        proposal = self.long_curve(ranked)
        diagnostic = self.walltime_proposal()
        if diagnostic and (proposal is None or proposal.evidence["seed"] != 0):
            return diagnostic
        if proposal:
            reason = self.budget_slots(*self.proposal_slots(proposal))
            if reason and self.e_open and not self.pending and self.budget(proposal.jobs) is None:
                self.end_walltime("budget_exhausted_terminal", protected_job_ids=[job["id"] for job in proposal.jobs])
                reason = self.budget(proposal.jobs)
            if reason is None:
                return proposal
            if "disk" in reason and not self.pending:
                proposal.action = "reclaim"
                proposal.reason = reason
                return proposal
            action = "wait" if self.pending else "finalize"
            return Proposal(action, reason, evidence=proposal.evidence, ranking=ranked, method=proposal.method)
        action = "wait" if self.pending else "finalize"
        return Proposal(action, "No new complete paired group is eligible at this snapshot.", ranking=ranked)

    def handoff(self, proposal):
        rank = proposal.ranking or self.plan.get("adaptive_ranking") or {"candidates": []}
        ranked = []
        if rank.get("formal_two_seed_ranking") is True and rank.get("optimizer_step") == LONG_CURVE_START:
            for item in rank["candidates"]:
                candidate = item["method"]
                observed = [self.pair(candidate, seed, LONG_CURVE_START) for seed in (0, 1)]
                if all(observed) and item["eligible_seeds"] == [0, 1] and item["pairs"] == observed:
                    ranked.append(candidate)
        active = next((event["method"] for event in reversed(self.plan.get("adaptive_admissions", []))
                       if event["kind"] == "paired_curve" and event["method"]), None)
        if active in ranked:
            ranked = ranked[ranked.index(active):]
        selected = None
        method = None
        shared = None
        for candidate in ranked:
            by_seed = {}
            for seed in (0, 1):
                steps = {restore_step(stage.job, self.plan) for stage in self.evidence.values()
                         if stage.job["entry"] == METHOD_ENTRY[candidate] and stage.job["seed"] == seed}
                by_seed[seed] = {step: pair for step in sorted(steps) if (pair := self.pair(candidate, seed, step))}
            if LONG_CURVE_START in by_seed[0] and LONG_CURVE_START in by_seed[1]:
                method = candidate
                selected = by_seed[0][max(by_seed[0])]
                both = by_seed[0].keys() & by_seed[1].keys()
                shared = max(both) if both else None
                break
        return {
            "schema_version": 1, "status": "finalizer_ready", "ready_at_utc": self.now.isoformat(),
            "plan_sha256": self.plan_sha, "deadline_utc": self.plan["deadline_utc"],
            "committed_job_ids": list(self.jobs), "ranking": rank,
            "selected_method": method, "selected_entry": METHOD_ENTRY.get(method),
            "eligible_entries": [METHOD_ENTRY[name] for name in ranked],
            "pair": selected, "deepest_two_seed_shared_step": shared, "reason": proposal.reason,
        }


def json_bytes(payload):
    return (json.dumps(payload, indent=2, allow_nan=False) + "\n").encode()


def atomic_bytes(path, content, expected=None):
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as draft:
        temporary = Path(draft.name)
        try:
            draft.write(content)
            draft.flush()
            os.fsync(draft.fileno())
            if expected is not None:
                require(path.read_bytes() == expected, "Plan compare-and-swap lost to another writer.")
            temporary.replace(path)
            descriptor = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        finally:
            temporary.unlink(missing_ok=True)


def log(journal, record):
    with journal.open("a") as stream:
        print(json.dumps(record, allow_nan=False, sort_keys=True), file=stream)
        stream.flush()
        os.fsync(stream.fileno())


def record_snapshot(snapshot, proposal):
    record = {
        "time_utc": snapshot.now.isoformat(),
        "rule_sha256": snapshot.rules_sha, "planner_source_sha256": file_sha(Path(__file__)),
        "evidence_source_sha256": file_sha(snapshot.directory / "adaptive_evidence.py"),
        "g_evidence_source_sha256": file_sha(Path(__file__).resolve().with_name("g_evidence.py")),
        "old_plan_sha256": snapshot.plan_sha, "kind": proposal.action, "reason": proposal.reason,
        "method": proposal.method, "jobs": proposal.jobs, "evidence": proposal.evidence,
        "ranking": proposal.ranking, "blocked": snapshot.blocked, "pending_jobs": len(snapshot.pending),
        "reservations": getattr(snapshot, "reservations", {}),
        "remaining_after_reserve_and_pending_seconds": snapshot.remaining_time,
        "estimated_normal_job_seconds": snapshot.duration_estimate,
        "conservative_new_job_seconds": snapshot.job_budget, "free_disk_bytes": snapshot.free_bytes,
    }
    if view := getattr(snapshot, "e_view", None):
        record["e_walltime_ledger"] = view
        record["e_walltime_source_sha256"] = file_sha(Path(e_walltime.__file__))
    return record


def decision_id(record):
    items = ("old_plan_sha256", "rule_sha256", "kind", "reason", "method", "jobs", "evidence", "ranking", "blocked",
             "reservations")
    payload = {key: record[key] for key in items}
    if "e_walltime_ledger" in record:
        payload["e_walltime_ledger"] = {key: value for key, value in record["e_walltime_ledger"].items()
                                        if key != "budget"}
        payload["e_walltime_source_sha256"] = record["e_walltime_source_sha256"]
    return document_sha(payload)


def job_key(job, plan):
    return job.get("entry"), job.get("seed"), restore_step(job, plan), job.get("parent"), job.get("archive")


def evidence_stages(value):
    if isinstance(value, dict):
        if isinstance(value.get("job"), str) and "score_sha256" in value:
            yield value
        for child in value.values():
            yield from evidence_stages(child)
    elif isinstance(value, list):
        for child in value:
            yield from evidence_stages(child)


def queue_readiness(jobs):
    return {name: (item["definition"], item.get("status"), bool(item.get("training_verified")))
            for name, item in jobs.items()}


def append_plan(snapshot, proposal, journal):
    path = snapshot.plan_path
    with path.with_suffix(".append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(path.read_bytes() == snapshot.plan_bytes, "Plan changed while gathering validation evidence.")
        require(file_sha(snapshot.directory / RULE) == snapshot.rules_sha, "The reviewed scheduling rules changed.")
        g_preflight = proposal.evidence.get("g_preflight")
        e_extension = proposal.action == e_walltime.EVENT
        if g_preflight:
            snapshot = Schedule(snapshot.directory, path, snapshot.state_path, utc_now())
            fresh, _ = snapshot.momentum_g()
            require(fresh is not None and fresh.jobs == proposal.jobs and fresh.evidence["g_preflight"] == g_preflight,
                    "G evidence, B0 chain, original comparison window or protected allowance changed before admission.")
            proposal = fresh
        if e_extension:
            reviewed = proposal.evidence["e_walltime"]
            snapshot = Schedule(snapshot.directory, path, snapshot.state_path, utc_now())
            fresh = snapshot.choose()
            require(fresh.action == e_walltime.EVENT and fresh.jobs == proposal.jobs,
                    "The E wall-time stage or its scheduling priority changed before admission.")
            observed = fresh.evidence["e_walltime"]
            require(all(observed[key] == reviewed[key] for key in
                        ("protocol_sha256", "frozen_ranking_sha256", "booking_decision_sha256",
                         "anchor_pairs", "parent_checkpoints")),
                    "The E wall-time protocol, ranking or parent evidence changed before admission.")
            proposal = fresh
        remaining = (proposal.evidence["remaining_post_lock_seconds"] if proposal.action == "post_lock_pair"
                     else snapshot.remaining_time)
        slots, g_slots = snapshot.proposal_slots(proposal)
        if "f_cpu_preflight" in proposal.evidence:
            reserve = snapshot.f_admission_budget()
            require(reserve == proposal.evidence["f_admission_budget"]
                    and validate_f_cpu(snapshot.directory) == proposal.evidence["f_cpu_preflight"],
                    "The F diagnostic or protected screening allowance changed before admission.")
        elapsed = (utc_now() - snapshot.now).total_seconds()
        require(remaining - elapsed >= slots * snapshot.job_budget
                and shutil.disk_usage(snapshot.directory).free
                >= snapshot.disk_need(slots, g_slots),
                "The remaining deadline or disk allowance changed before admission.")
        witnesses = {stage["job"]: stage for stage in evidence_stages([proposal.evidence, proposal.ranking])}
        for name, witness in witnesses.items():
            expected = snapshot.evidence.get(name)
            scored = snapshot.directory / "runs" / name / "panel" / "scores-exploration.json"
            require(expected is not None and expected.score_sha == witness["score_sha256"] == file_sha(scored)
                    and expected.checkpoint_sha == witness["checkpoint_sha256"] == file_sha(expected.checkpoint),
                    f"Validation evidence changed before admission: {name}")
        if "launch_sha256" in proposal.evidence:
            baseline = snapshot.evidence[stage_id("B0", 0, 900)]
            require(validate_d_diagnostic(snapshot.directory, baseline) == proposal.evidence,
                    "D diagnostic evidence changed before admission.")
        if "verification" in proposal.evidence:
            require(validate_further_receipt(snapshot.directory) == proposal.evidence["verification"],
                    "Further-training CPU evidence changed before admission.")
        if "gpu_receipt_sha256" in proposal.evidence:
            baseline = snapshot.evidence[stage_id("B0", 0, 900)]
            require(validate_e_preflight(snapshot.directory, baseline) == proposal.evidence,
                    "E preflight evidence changed before admission.")
        if proposal.action == "post_lock_pair":
            refreshed = post_lock(snapshot, snapshot.directory / "finalizer-ready.json")
            require(refreshed == proposal, "The frozen selection or released GPU window changed before admission.")
        if g_preflight or e_extension:
            newest = read_json(snapshot.state_path).get("jobs", {})
            require(queue_readiness(newest) == queue_readiness(snapshot.job_state)
                    and not (snapshot.directory / "finalizer-ready.json").exists()
                    and file_sha(snapshot.directory / RULE) == snapshot.rules_sha,
                    "Queue, handoff or reviewed rules changed at the point of diagnostic append.")
            if e_extension:
                e_walltime.protocol_pin(snapshot.directory)
            require(snapshot.remaining_time - (utc_now() - snapshot.now).total_seconds() >= slots * snapshot.job_budget
                    and shutil.disk_usage(snapshot.directory).free >= snapshot.disk_need(slots, g_slots),
                    "The diagnostic no longer retains its full time and disk reservation.")
        record = record_snapshot(snapshot, proposal)
        event = decision_id(record)
        new_jobs = [{**job, "adaptive_decision_sha256": event} for job in proposal.jobs]
        if proposal.action == "post_lock_pair":
            for job in new_jobs:
                job["post_lock_replication"] = True
                if "parent" in job:
                    job["post_lock_parent_checkpoint_sha256"] = snapshot.evidence[job["parent"]].checkpoint_sha
        by_id = list(snapshot.jobs)
        by_key = [job_key(job, snapshot.plan) for job in snapshot.jobs.values()]
        require(new_jobs and len({*by_id, *(job["id"] for job in new_jobs)}) == len(by_id) + len(new_jobs),
                "Proposed append repeats a scheduled job id.")
        for job in new_jobs:
            key = job_key(job, snapshot.plan)
            require(key not in by_key, f"Equivalent work is already committed: {job['id']}")
            by_key.append(key)
            if job.get("parent"):
                parent = snapshot.evidence.get(job["parent"])
                require(parent is not None and parent.job["seed"] == job["seed"] and parent.job["entry"] == job["entry"]
                        and restore_step(parent.job, snapshot.plan) == job["parent_step"]
                        and file_sha(parent.checkpoint) == parent.checkpoint_sha,
                        f"Parent changed just before admission: {job['id']}")
        updated = {**snapshot.plan, "jobs": snapshot.plan["jobs"] + new_jobs}
        if proposal.action == "post_lock_pair":
            committed = snapshot.directory / "evaluation" / "finalization" / "committed-plan.json"
            validate_replication_suffix(read_json(committed), updated, proposal.method)
        else:
            prior = snapshot.plan.get("adaptive_admissions", [])
            admission = {
                "id": event, "kind": proposal.action, "method": proposal.method,
                "jobs": [job["id"] for job in new_jobs],
            }
            if e_extension:
                admission.update({e_walltime.TAG: e_walltime.PROTOCOL_SHA,
                                  "frozen_ranking_sha256": e_walltime.ranking_pin(snapshot.plan["adaptive_ranking"])})
            updated["adaptive_admissions"] = prior + [admission]
            if proposal.ranking is not None and "adaptive_ranking" not in updated:
                updated["adaptive_ranking"] = proposal.ranking
        require(updated["jobs"][:len(by_id)] == snapshot.plan["jobs"], "The accepted job prefix has changed.")
        if e_extension:
            e_walltime.history(updated)
        content = json_bytes(updated)
        receipt = {**record, "event_id": event, "new_plan_sha256": sha256(content).hexdigest()}
        log(journal, {**receipt, "status": "proposed"})
        atomic_bytes(path, content, expected=snapshot.plan_bytes)
        log(journal, {**receipt, "status": "committed"})
        return receipt


def recover_journal(snapshot, journal):
    if not journal.is_file():
        return set()
    ignored = {}
    finished = set()
    for line in journal.read_text().splitlines():
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        event = row.get("event_id")
        if row["status"] == "proposed":
            ignored[event] = row
        else:
            finished.add(event)
    for event, receipt in ignored.items():
        if event in finished:
            continue
        found = all(snapshot.jobs.get(job["id"], {}).get("adaptive_decision_sha256") == event
                    for job in receipt["jobs"])
        log(journal, {**receipt, "time_utc": snapshot.now.isoformat(),
                      "status": "committed_recovered" if found else "uncommitted_recovered"})
        finished.add(event)
    return finished


def e_journal_records(journal, *, reverse=False):
    if journal.is_file():
        lines = journal.read_text().splitlines()
        for line in reversed(lines) if reverse else lines:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def verify_e_booking(journal, booking):
    expected_jobs = [e_walltime.diagnostic_job(seed, step) for step in e_walltime.STEPS for seed in e_walltime.SEEDS]
    for row in e_journal_records(journal, reverse=True):
        if row.get("event_id") != booking["id"] or row.get("status") not in {"committed", "committed_recovered"}:
            continue
        proof = row["evidence"]["e_walltime"]
        require(row["kind"] == e_walltime.EVENT and row["method"] == "E" and decision_id(row) == booking["id"]
                and proof["booking_decision_sha256"] is None and proof["frozen_ranking_sha256"] == booking["frozen_ranking_sha256"]
                and proof["protocol_sha256"] == e_walltime.PROTOCOL_SHA and proof["booked_jobs"] == expected_jobs,
                "The original E wall-time reservation does not match its committed journal.")
        return
    raise ValueError("The original E wall-time reservation lacks a committed or recovered journal receipt.")


def recorded_e_terminal(journal, booking_id):
    for row in e_journal_records(journal, reverse=True):
        if row.get("status") == "e_walltime_terminal" and row["terminal"]["booking_decision_sha256"] == booking_id:
            terminal = row["terminal"]
            require(row["event_id"] == document_sha(terminal) and terminal["reason"] in {
                "regular_e_takeover", "regular_primary_unavailable", "final_reserve", "unavailable_evidence",
                "unavailable_anchor_chain", "budget_exhausted_terminal",
            }, "An E wall-time terminal decision is invalid.")
            return terminal
    return None


def persist_e_terminal(snapshot, journal, terminal):
    path = snapshot.plan_path
    with path.with_suffix(".append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.read_bytes() != snapshot.plan_bytes:
            return False
        if recorded_e_terminal(journal, terminal["booking_decision_sha256"]):
            return True
        freshest = read_json(snapshot.state_path).get("jobs", {})
        if queue_readiness(freshest) != queue_readiness(snapshot.job_state):
            return False
        log(journal, {"status": "e_walltime_terminal", "event_id": document_sha(terminal),
                      "old_plan_sha256": snapshot.plan_sha, "time_utc": snapshot.now.isoformat(),
                      "rule_sha256": snapshot.rules_sha, "e_walltime_source_sha256": file_sha(Path(e_walltime.__file__)),
                      "terminal": terminal})
    return True


def reclaim_features(snapshot, proposal, journal):
    """Reclaim only content-checked, reproducible matrices from old verified runs."""
    newest = {}
    for stage in snapshot.evidence.values():
        key = stage.job["entry"], stage.job["seed"]
        if key not in newest or stage.receipt()["step"] > newest[key].receipt()["step"]:
            newest[key] = stage
    protected = {item.job["id"] for item in newest.values()}
    required = snapshot.disk_need(*snapshot.proposal_slots(proposal))
    before = snapshot.free_bytes
    removed = 0
    for name, stage in snapshot.evidence.items():
        if name in protected or len(stage.rows) != 144 or shutil.disk_usage(snapshot.directory).free >= required:
            continue
        panel = snapshot.directory / "runs" / name / "panel"
        root = panel / "features"
        if not root.is_dir() or root.resolve() != root:
            continue
        try:
            if file_sha(panel / "scores-exploration.json") != stage.score_sha or file_sha(stage.checkpoint) != stage.checkpoint_sha:
                continue
        except (OSError, ValueError):
            continue
        for feature in sorted(root.glob("*.npy")):
            if shutil.disk_usage(snapshot.directory).free >= required:
                break
            try:
                info = feature.lstat()
                if not stat.S_ISREG(info.st_mode):
                    continue
                token = (info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns)
                receipt = read_json(feature.with_suffix(".json"))
                digest = file_sha(feature)
                score_hashes = {row["feature_sha256"] for (dataset, _, _), row in stage.rows.items()
                                if dataset == feature.stem}
                if (receipt["identity"]["checkpoint_sha256"] != stage.checkpoint_sha
                        or receipt["identity"]["encoder_sha256"] != stage.encoder_sha
                        or receipt["identity"]["step"] != restore_step(stage.job, snapshot.plan)
                        or receipt["identity"]["dataset"] != feature.stem or receipt["feature_sha256"] != digest
                        or score_hashes != {digest} or feature.is_symlink() or file_token(feature) != token):
                    continue
            except (OSError, ValueError, KeyError):
                continue
            count = info.st_size
            log(journal, {"status": "reclaiming_feature", "time_utc": snapshot.now.isoformat(), "path": str(feature),
                          "feature_sha256": digest, "checkpoint_sha256": stage.checkpoint_sha,
                          "score_sha256": stage.score_sha, "bytes": count})
            feature.unlink()
            removed += count
    return {"before": before, "after": shutil.disk_usage(snapshot.directory).free, "removed": removed,
            "required_bytes": required}


def g_admission_decision(snapshot):
    return snapshot.jobs[stage_id("G", 0, 900)]["adaptive_decision_sha256"]


def g_recorded_terminal(snapshot, journal):
    if not journal.is_file():
        return None
    for line in reversed(journal.read_text().splitlines()):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if (row.get("status") == "g_screening_terminal"
                and row.get("g_admission_decision_sha256") == g_admission_decision(snapshot)):
            return row["g_budget_exhausted_terminal"]
    return None


def persist_g_terminal(snapshot, journal, receipt, terminal):
    with snapshot.plan_path.with_suffix(".append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if snapshot.plan_path.read_bytes() != snapshot.plan_bytes:
            return False
        latest = read_json(snapshot.state_path)["jobs"]
        if any(latest.get(name, {}).get("status") not in TERMINAL
               or latest[name]["definition"] != job for name, job in snapshot.jobs.items()):
            return False
        if terminal["resource"] == "disk" and shutil.disk_usage(snapshot.directory).free >= terminal["required_bytes"]:
            return False
        log(journal, {**receipt, "status": "g_screening_terminal", "g_budget_exhausted_terminal": terminal,
                      "g_admission_decision_sha256": g_admission_decision(snapshot)})
    return True


def validate_finalizer_artifacts(snapshot, finalization, pair, released):
    expected = {"candidate": pair["candidate"], "reference": pair["baseline"]}
    paths = {"candidate": finalization / "selection-lock.json", "reference": finalization / "reference-lock.json"}
    lock_hashes = {"candidate": released["selection_sha256"], "reference": released["reference_selection_sha256"]}
    comparison_hashes = released["confirmation_sha256"]
    require(set(comparison_hashes) == set(paths), "Both confirmation hashes are required.")
    for primary, secondary in (("candidate", "reference"), ("reference", "candidate")):
        require(file_sha(paths[primary]) == lock_hashes[primary]
                and file_sha(finalization / f"{primary}-confirmation.json") == comparison_hashes[primary],
                f"The {primary} selection lock or confirmation receipt does not match its release hash.")
        lock = read_json(paths[primary])
        require(lock["phase"] == "frozen_exploration_selection" and lock["cut"] == "validation"
                and lock["comparison_basis"] == "matched-step" and lock["panel_sha256"] == snapshot.plan["panel_sha256"]
                and lock["probe_source_sha256"] == snapshot.plan["probe_source_sha256"],
                f"The {primary} selection lock uses a different protocol.")
        for role, stage in (("candidate", expected[primary]), ("reference", expected[secondary])):
            sealed = lock[role]
            require(sealed["checkpoint_sha256"] == stage["checkpoint_sha256"]
                    and sealed["exploration_receipt_sha256"] == stage["score_sha256"]
                    and sealed["training_seed"] == pair["seed"] and sealed["step"] == pair["step"]
                    and abs(sealed["validation_z"] - stage["validation_z"]) <= RANK_TOL,
                    f"The {primary} selection lock does not identify the exact paired stage.")

    bundle_path = finalization / "feature-bundle.json"
    require(file_sha(bundle_path) == released["feature_bundle_sha256"], "The two-role feature bundle changed.")
    bundle = read_json(bundle_path)
    extra = snapshot.directory / "evaluation" / "official-additional.json"
    require(file_sha(extra) == "796c949138fc83c647e2bb269228cfbc3c881a3e048dfc3c9bb9a6fe25e1728b",
            "The fixed official feature manifest changed.")
    names = set(snapshot.panel["datasets"]) | set(read_json(extra))
    require(set(bundle) == set(paths) and len(names) == 19, "The feature bundle lacks its two complete roles.")
    for role, entries in bundle.items():
        require(set(entries) == names and all(item["rows"] > 0 and is_sha(item["feature_sha256"])
                                                     for item in entries.values()),
                f"The {role} feature bundle is incomplete.")


def exhausted_seed1_job(snapshot, method, deepest):
    for arm in ("B0", method):
        name = stage_id(arm, 1, next_step(deepest))
        state = snapshot.job_state.get(name, {})
        if state.get("status") != "failed" or state.get("definition") != snapshot.jobs.get(name) or state.get("process"):
            continue
        phase, reason = state.get("stage"), state.get("reason")
        if (phase in {"training", "evaluation"} and reason == "Attempt limit reached."
                and state.get("train_attempts" if phase == "training" else "evaluation_attempts", 0) >= 2):
            return {"job": name, "stage": phase, "reason": reason}
        if (phase == "training" and reason == "Training budget elapsed before a final checkpoint was recovered."
                and state.get("training_elapsed_seconds", 0) >= snapshot.plan["train_seconds"] + 20):
            return {"job": name, "stage": phase, "reason": reason}
    return None


def replication_proposal(snapshot, method, evidence):
    available = snapshot.deadline_delay - sum(snapshot.pending_cost(job) for job in snapshot.pending)
    status, frontier, jobs, parent = snapshot.next_group(method, 1)
    evidence.update(remaining_post_lock_seconds=available, seed1_frontier_status=status,
                    seed1_frontier_step=frontier, seed2_frontier_status="not_considered")
    if snapshot.pending or status == "pending":
        return Proposal("wait", "Wait for committed post-lock work to finish.", evidence=evidence, method=method)
    seed = 1
    trigger = "continue_seed1"
    if status == "blocked":
        failure = exhausted_seed1_job(snapshot, method, frontier)
        if failure is None:
            return Proposal("wait", "The exact seed-1 replication evidence is unavailable.", evidence=evidence, method=method)
        evidence["seed1_terminal_failure"] = failure
    if status in {"at_limit", "blocked"}:
        seed = 2
        existing = any(stage_id(arm, 2, 900) in snapshot.jobs for arm in ("B0", method))
        complete = snapshot.pair(method, 0, LAST_STEP) if status == "at_limit" else None
        if not existing and complete is None:
            evidence["seed2_frontier_status"] = "new_seed_requires_two_complete_20k_pairs"
            return Proposal("post_lock_diagnostic", "A fresh seed 2 requires complete seed-0 and seed-1 20k pairs.",
                            evidence=evidence, method=method)
        trigger = "continue_existing_seed2" if existing else "both_primary_seeds_at_20k"
        if not existing:
            evidence["seed2_start_qualification"] = {"seed0": complete, "seed1": parent}
        status, frontier, jobs, parent = snapshot.next_group(method, 2, start=900)
        evidence.update(seed2_frontier_status=status, seed2_frontier_step=frontier)
        if status == "pending":
            return Proposal("wait", "Wait for the existing seed-2 parent stage.", evidence=evidence, method=method)
    evidence.update(replication_seed=seed, replication_trigger=trigger, replication_parent_pair=parent)
    if status == "ready":
        step = restore_step(jobs[0], snapshot.plan)
        reused = [snapshot.evidence[stage_id(arm, seed, step)].receipt() for arm in ("B0", method)
                  if stage_id(arm, seed, step) in snapshot.evidence]
        need_seconds = len(jobs) * snapshot.job_budget
        need_bytes = snapshot.disk_need(len(jobs), sum(job["entry"] == METHOD_ENTRY["G"] for job in jobs))
        evidence.update(reused_same_step_arms=reused, required_seconds=need_seconds, required_free_bytes=need_bytes)
        if available >= need_seconds and snapshot.free_bytes >= need_bytes:
            return Proposal("post_lock_pair", f"Continue the locked B0 comparison on training seed {seed}.",
                            jobs, evidence, method=method)
    return Proposal("post_lock_diagnostic", f"No complete next seed-{seed} pair fits the post-lock window.",
                    evidence=evidence, method=method)


def post_lock(snapshot, handoff_path):
    release_path = snapshot.directory / "gpu-released-for-replication.json"
    if snapshot.deadline_delay <= 0:
        return Proposal("stop", "Reached the fixed research deadline.")
    if not release_path.is_file():
        return Proposal("wait", "The finalizer still holds or has yet to acquire the GPU window.")
    try:
        lock = read_json(handoff_path)
        released = read_json(release_path)
        pair = lock["pair"]
        require(pair is not None and pair["seed"] == 0, "No locked seed-0 pair for independent replication.")
        finalization = snapshot.directory / "evaluation" / "finalization"
        committed_path = finalization / "committed-plan.json"
        committed = read_json(committed_path)
        require(file_sha(committed_path) == lock["plan_sha256"]
                and [job["id"] for job in committed["jobs"]] == lock["committed_job_ids"],
                "The locked selection or immutable plan prefix changed.")
        suffix = validate_replication_suffix(committed, snapshot.plan, lock["selected_method"])
        for job in suffix:
            if "parent" in job:
                parent = snapshot.evidence.get(job["parent"])
                require(parent is not None and parent.checkpoint_sha == job["post_lock_parent_checkpoint_sha256"],
                        f"Post-lock parent validation or checkpoint SHA changed: {job['id']}")
        require(released["schema_version"] == 1 and released["status"] == "gpu_released_for_replication"
                and released["plan_sha256"] == lock["plan_sha256"]
                and released["handshake_sha256"] == file_sha(handoff_path)
                and released["selected_method"] == lock["selected_method"]
                and released["selected_entry"] == lock["selected_entry"]
                and released["seed"] == pair["seed"] and released["step"] == pair["step"]
                and released["checkpoint_sha256"] == {
                    "candidate": pair["candidate"]["checkpoint_sha256"], "reference": pair["baseline"]["checkpoint_sha256"],
                }, "Released GPU window does not bind the frozen final decision.")
        method = lock["selected_method"]
        require(method in METHODS and lock["selected_entry"] == METHOD_ENTRY[method]
                and lock["ranking"]["formal_two_seed_ranking"] is True
                and snapshot.pair(method, 0, pair["step"]) == pair
                and all(snapshot.pair(method, seed, LONG_CURVE_START) for seed in (0, 1)),
                "The released pair lacks its formal two-seed validation evidence.")
        validate_finalizer_artifacts(snapshot, finalization, pair, released)
        evidence = {
            "release_sha256": file_sha(release_path), "finalizer_ready_sha256": file_sha(handoff_path),
            "locked_selection_sha256": released["selection_sha256"],
            "reference_selection_sha256": released["reference_selection_sha256"],
            "feature_bundle_sha256": released["feature_bundle_sha256"],
            "locked_pair": pair,
        }
        return replication_proposal(snapshot, method, evidence)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        return Proposal("wait", f"Post-lock GPU release cannot be verified: {exc}")


def run_post_lock_diagnostics(snapshot, proposal):
    import subprocess

    workspace = snapshot.directory.parents[2]
    directory = snapshot.directory / "diagnostics" / "joint-encoder-post-lock-v1"
    marker = directory / "launch-status.json"
    limit, grace = 360, 40
    if marker.is_file():
        return {"status": "already_attempted", "path": str(marker)}
    if snapshot.deadline_delay < 2 * (limit + grace) + 30:
        return {"status": "too_little_time", "minimum_seconds": 2 * (limit + grace) + 30}
    baseline = snapshot.evidence.get(stage_id("B0", 0, 900))
    if baseline is None:
        return {"status": "blocked", "reason": "The exact B0 seed-0 reference is unavailable."}
    gpu_jobs = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits"], text=True, timeout=10,
    )
    if gpu_jobs.strip():
        return {"status": "waiting_for_idle_gpus"}
    directory.mkdir(parents=True, exist_ok=True)
    diagnostics = snapshot.directory / "check_joint_encoder.py"
    environment = {**os.environ, "CUDA_VISIBLE_DEVICES": "0,1", "PYTHONDONTWRITEBYTECODE": "1",
                   "OMP_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
    result = {"status": "running", "checkpoint": baseline.receipt(), "diagnostic_source_sha256": file_sha(diagnostics),
              "locked_release": proposal.evidence, "modes": {}}
    atomic_bytes(marker, json_bytes(result))
    for mode in ("bf16", "fp32"):
        if seconds(snapshot.plan["deadline_utc"]) - utc_now().timestamp() < limit + grace:
            result["modes"][mode] = {"status": "too_little_time"}
            continue
        target = directory / f"{mode}.json"
        command = [
            "timeout", "--signal=TERM", f"--kill-after={grace}s", f"{limit}s",
            str(workspace / "work/venv/bin/torchrun"), "--standalone", "--nproc-per-node=2", "--max-restarts=0",
            str(diagnostics), "--gpu", "--precision", mode, "--checkpoint", str(baseline.checkpoint),
            "--index", baseline.manifest["index"], "--out", str(target),
        ]
        try:
            with (directory / f"{mode}.log").open("w") as stdout:
                run = subprocess.run(command, cwd=workspace, env=environment, stdout=stdout, stderr=subprocess.STDOUT)
            proof = read_json(target) if target.is_file() else {}
            passed = run.returncode == 0 and proof.get("status") == "finished" and proof.get("pass") is True
            result["modes"][mode] = {"status": "passed" if passed else "failed", "exit_code": run.returncode,
                                     "sha256": file_sha(target) if target.is_file() else None}
        except (OSError, ValueError) as exc:
            result["modes"][mode] = {"status": "failed", "reason": str(exc)}
        atomic_bytes(marker, json_bytes(result))
    passed = len(result["modes"]) == 2 and all(value["status"] == "passed" for value in result["modes"].values())
    result["status"] = "passed" if passed else "failed"
    atomic_bytes(marker, json_bytes(result))
    return {"status": result["status"], "path": str(marker), "sha256": file_sha(marker)}


def loop(args):
    path = args.plan.resolve()
    directory = path.parent
    state = path.with_suffix(".state.json")
    journal = directory / "adaptive-decisions.jsonl"
    activity = directory / "adaptive-status.json"
    handoff_path = directory / "finalizer-ready.json"
    seen = None
    while True:
        snapshot = Schedule(directory, path, state, utc_now())
        prior_terminal = None
        if snapshot.g_admitted():
            prior_terminal = g_recorded_terminal(snapshot, journal)
            if prior_terminal:
                snapshot.g_budget_terminal = prior_terminal
                snapshot.blocked["G budget_exhausted_terminal"] = prior_terminal
        if args.apply and seen is None:
            seen = recover_journal(snapshot, journal)
        proposal = post_lock(snapshot, handoff_path) if handoff_path.is_file() else snapshot.choose()
        receipt = record_snapshot(snapshot, proposal)
        event = decision_id(receipt)
        receipt["event_id"] = event
        if not args.apply:
            print(json.dumps({**receipt, "status": "dry_run"}, indent=2, allow_nan=False))
            return
        terminal = getattr(snapshot, "g_budget_terminal", None)
        if terminal and not prior_terminal and not persist_g_terminal(snapshot, journal, receipt, terminal):
            continue
        e_terminal = getattr(snapshot, "e_new_terminal", None)
        if e_terminal and not persist_e_terminal(snapshot, journal, e_terminal):
            continue
        if proposal.action in ("append", "paired_curve", "post_lock_pair", e_walltime.EVENT):
            try:
                committed = append_plan(snapshot, proposal, journal)
                atomic_bytes(activity, json_bytes({**committed, "status": "committed"}))
            except (OSError, ValueError) as exc:
                log(journal, {**receipt, "status": "rejected", "rejection": str(exc)})
        elif proposal.action == "finalize":
            with path.with_suffix(".append.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                require(path.read_bytes() == snapshot.plan_bytes, "Plan changed before finalizer handoff.")
                require(not snapshot.pending and not handoff_path.exists(), "Finalizer handoff is no longer available.")
                handoff = snapshot.handoff(proposal)
                atomic_bytes(handoff_path, json_bytes(handoff))
            log(journal, {**receipt, "status": "finalizer_ready", "handshake_sha256": file_sha(handoff_path),
                          "selected_pair": handoff["pair"]})
        elif proposal.action == "reclaim":
            cleanup = reclaim_features(snapshot, proposal, journal)
            log(journal, {**receipt, "status": "reclaimed", "disk": cleanup})
            if (cleanup["after"] < cleanup["required_bytes"] and not snapshot.pending
                    and proposal.method == "G" and proposal.ranking is None):
                terminal = {"resource": "disk", "uncommitted_jobs": snapshot.uncommitted_screening("G"),
                            "required_bytes": cleanup["required_bytes"], "available_bytes": cleanup["after"]}
                persist_g_terminal(snapshot, journal, receipt, terminal)
                continue
            elif cleanup["removed"] == 0 and not snapshot.pending:
                fallback = Proposal("finalize", "Insufficient space after verifying reclaimable features.",
                                    ranking=proposal.ranking, method=proposal.method)
                with path.with_suffix(".append.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    require(path.read_bytes() == snapshot.plan_bytes and not handoff_path.exists(),
                            "Plan changed before disk-limited handoff.")
                    atomic_bytes(handoff_path, json_bytes(snapshot.handoff(fallback)))
        elif proposal.action == "post_lock_diagnostic":
            result = run_post_lock_diagnostics(snapshot, proposal)
            log(journal, {**receipt, "status": "post_lock_diagnostic", "diagnostic": result})
            atomic_bytes(activity, json_bytes({**receipt, "status": "post_lock_diagnostic", "diagnostic": result}))
            if result["status"] != "waiting_for_idle_gpus":
                return
        else:
            if event not in seen:
                log(journal, {**receipt, "status": proposal.action})
                seen.add(event)
            atomic_bytes(activity, json_bytes({**receipt, "status": proposal.action}))
            if proposal.action == "stop" or snapshot.deadline_delay <= 0:
                return
        if not args.watch:
            return
        sleep(60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=HERE / "trials.json", type=Path)
    parser.add_argument("--apply", action="store_true", help="Enable writes after review.")
    parser.add_argument("--watch", action="store_true", help="Keep refreshing the independently managed plan.")
    args = parser.parse_args()
    if args.watch and not args.apply:
        parser.error("Use dry-run mode for a single read-only proposal.")
    if args.apply:
        with args.plan.resolve().with_suffix(".planner.lock").open("a") as service_lock:
            fcntl.flock(service_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            loop(args)
    else:
        loop(args)


if __name__ == "__main__":
    main()
