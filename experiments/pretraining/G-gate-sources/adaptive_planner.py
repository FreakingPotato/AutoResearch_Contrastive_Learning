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

RULE = "scheduler-plan.md"
RULE_SHA = "7874f6b3e24ee4cf1d2e68052edaa3fdafed52eea52cbeff220cb33cc45eb45a"
BASE_JOB_COUNT = 20
LAST_STEP = 20_000
LONG_CURVE_START = 2700
FINAL_RESERVE = 6 * 3600
HANDOFF_SECONDS = 120
DISK_RESERVE = 8 * 1024**3
DISK_PER_JOB = 512 * 1024**2
TERMINAL = {"complete", "failed"}
METHODS = ("A", "B", "D", "E", "F")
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
        self.plan_bytes = self.plan_path.read_bytes()
        self.plan_sha = sha256(self.plan_bytes).hexdigest()
        self.plan = json.loads(self.plan_bytes)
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
        self.evidence, self.blocked = {}, {}
        self.reservations = {}
        self._read_evidence()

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
        return self.budget_slots(len(jobs))

    def budget_slots(self, slots):
        if self.remaining_time < slots * self.job_budget:
            return "Insufficient reserved time for the next complete group."
        if self.free_bytes < DISK_RESERVE + (len(self.pending) + slots) * DISK_PER_JOB:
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
                    continue
                if parent not in self.jobs:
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

    def rank_methods(self):
        formal = []
        exploratory = []
        for method in METHODS:
            pairs = [pair for seed in (0, 1) if (pair := self.pair(method, seed, LONG_CURVE_START))]
            if not pairs:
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

    def long_curve(self, ranking):
        candidates = ranking["candidates"]
        last = next((event["method"] for event in reversed(self.plan.get("adaptive_admissions", []))
                     if event["kind"] == "paired_curve"), None)
        methods = [item["method"] for item in candidates]
        if last in methods:
            candidates = candidates[methods.index(last):]
        for row in candidates:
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
                cost = self.job_budget * len(branches[1][2])
                unit = self.job_budget if stage_id("F", 0, 900) in self.jobs else self.duration_estimate
                path_cost = 2 * remaining_rungs(branches[0][1]) * unit
                if self.remaining_time - cost < path_cost:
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
        if self.deadline_delay <= FINAL_RESERVE:
            action = "wait" if self.pending else "finalize"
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
            reason = self.budget(proposal.jobs)
            if reason is None:
                return proposal
            self.blocked[proposal.method or "20k warm start"] = reason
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
        if proposal:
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
    return {
        "time_utc": snapshot.now.isoformat(),
        "rule_sha256": snapshot.rules_sha, "planner_source_sha256": file_sha(Path(__file__)),
        "evidence_source_sha256": file_sha(snapshot.directory / "adaptive_evidence.py"),
        "old_plan_sha256": snapshot.plan_sha, "kind": proposal.action, "reason": proposal.reason,
        "method": proposal.method, "jobs": proposal.jobs, "evidence": proposal.evidence,
        "ranking": proposal.ranking, "blocked": snapshot.blocked, "pending_jobs": len(snapshot.pending),
        "reservations": getattr(snapshot, "reservations", {}),
        "remaining_after_reserve_and_pending_seconds": snapshot.remaining_time,
        "estimated_normal_job_seconds": snapshot.duration_estimate,
        "conservative_new_job_seconds": snapshot.job_budget, "free_disk_bytes": snapshot.free_bytes,
    }


def decision_id(record):
    items = ("old_plan_sha256", "rule_sha256", "kind", "reason", "method", "jobs", "evidence", "ranking", "blocked",
             "reservations")
    return document_sha({key: record[key] for key in items})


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


def append_plan(snapshot, proposal, journal):
    path = snapshot.plan_path
    with path.with_suffix(".append.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        require(path.read_bytes() == snapshot.plan_bytes, "Plan changed while gathering validation evidence.")
        require(file_sha(snapshot.directory / RULE) == snapshot.rules_sha, "The reviewed scheduling rules changed.")
        remaining = (proposal.evidence["remaining_post_lock_seconds"] if proposal.action == "post_lock_pair"
                     else snapshot.remaining_time)
        slots = len(proposal.jobs)
        if "f_cpu_preflight" in proposal.evidence:
            reserve = snapshot.f_admission_budget()
            require(reserve == proposal.evidence["f_admission_budget"]
                    and validate_f_cpu(snapshot.directory) == proposal.evidence["f_cpu_preflight"],
                    "The F diagnostic or protected screening allowance changed before admission.")
            slots = reserve["reserved_jobs"]
        elapsed = (utc_now() - snapshot.now).total_seconds()
        require(remaining - elapsed >= slots * snapshot.job_budget
                and shutil.disk_usage(snapshot.directory).free
                >= DISK_RESERVE + (len(snapshot.pending) + slots) * DISK_PER_JOB,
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
            updated["adaptive_admissions"] = prior + [{
                "id": event, "kind": proposal.action, "method": proposal.method,
                "jobs": [job["id"] for job in new_jobs],
            }]
            if proposal.ranking is not None and "adaptive_ranking" not in updated:
                updated["adaptive_ranking"] = proposal.ranking
        require(updated["jobs"][:len(by_id)] == snapshot.plan["jobs"], "The accepted job prefix has changed.")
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


def reclaim_features(snapshot, proposal, journal):
    """Reclaim only content-checked, reproducible matrices from old verified runs."""
    newest = {}
    for stage in snapshot.evidence.values():
        key = stage.job["entry"], stage.job["seed"]
        if key not in newest or stage.receipt()["step"] > newest[key].receipt()["step"]:
            newest[key] = stage
    protected = {item.job["id"] for item in newest.values()}
    required = DISK_RESERVE + (len(snapshot.pending) + len(proposal.jobs)) * DISK_PER_JOB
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
    return {"before": before, "after": shutil.disk_usage(snapshot.directory).free, "removed": removed}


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
        need_bytes = DISK_RESERVE + len(jobs) * DISK_PER_JOB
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
        if args.apply and seen is None:
            seen = recover_journal(snapshot, journal)
        proposal = post_lock(snapshot, handoff_path) if handoff_path.is_file() else snapshot.choose()
        receipt = record_snapshot(snapshot, proposal)
        event = decision_id(receipt)
        receipt["event_id"] = event
        if not args.apply:
            print(json.dumps({**receipt, "status": "dry_run"}, indent=2, allow_nan=False))
            return
        if proposal.action in ("append", "paired_curve", "post_lock_pair"):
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
            if cleanup["removed"] == 0 and not snapshot.pending:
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
