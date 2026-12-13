"""Registered E equal-wall-time continuation scope and resource ledger."""

from hashlib import sha256
import json

from adaptive_evidence import METHOD_ENTRY, file_sha, finite, is_sha, make_job, require, stage_id

PROTOCOL = "E-time-extension-protocol.md"
PROTOCOL_SHA = "0e91f64a3009ea4067bb88a05cef2026f188b3be5a1163b5177a275ce7374caf"
EVENT = "e_walltime_diagnostic"
TAG = "e_walltime_protocol_sha256"
LIMIT = 5400
STEPS = (3600, 4500)
ANCHORS = (900, 1800, 2700)
SEEDS = (0, 1)


def protocol_pin(directory):
    require(file_sha(directory / PROTOCOL) == PROTOCOL_SHA, "The registered E wall-time protocol changed.")
    return PROTOCOL_SHA


def ranking_pin(ranking):
    return sha256(json.dumps(ranking, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def diagnostic_job(seed, step):
    require(seed in SEEDS and step in STEPS, "E wall-time diagnostic stage is outside the registration.")
    return {**make_job("E", seed, step), TAG: PROTOCOL_SHA}


def is_diagnostic(job):
    return TAG in job


def history(plan):
    """Validate the exact E extension shape without opening any score or test output."""
    events = []
    jobs = {job["id"]: job for job in plan["jobs"]}
    ranking = plan.get("adaptive_ranking")
    primary_seen = False
    took_over = False
    previous = None
    used = set()
    for row in plan.get("adaptive_admissions", []):
        if row.get("kind") == "paired_curve" and row.get("method"):
            primary_seen = True
            took_over |= row["method"] == "E"
        if row.get("kind") != EVENT:
            continue
        require(primary_seen and not took_over and ranking and ranking["formal_two_seed_ranking"] is True
                and ranking["optimizer_step"] == 2700 and ranking["candidates"][0]["method"] != "E"
                and row["method"] == "E" and row[TAG] == PROTOCOL_SHA and is_sha(row["id"])
                and row["frozen_ranking_sha256"] == ranking_pin(ranking), "E wall-time booking or frozen ranking differs.")
        ids = row["jobs"]
        group = [jobs[name] for name in ids]
        stages = [(job["target_steps"], job["seed"]) for job in group]
        require(stages and len(group) <= 2 and stages == sorted(set(stages))
                and all(step == stages[0][0] for step, _ in stages)
                and not used.intersection(ids)
                and (stages[0][0] == 3600 if previous is None else stages[0][0] == 4500),
                "E wall-time stages are duplicated, out of order, or across rungs.")
        for job, (step, seed) in zip(group, stages, strict=True):
            require(type(seed) is int and type(step) is int
                    and job == {**diagnostic_job(seed, step), "adaptive_decision_sha256": row["id"]}
                    and (step == 3600 or stage_id("E", seed, 3600) in used),
                    "E wall-time stage lacks its canonical seed and preceding rung.")
        used.update(ids)
        previous = stages[0][0]
        events.append(row)
    require(used == {job["id"] for job in jobs.values() if is_diagnostic(job)},
            "An E wall-time job is missing its registered booking event.")
    return events


def cumulative_wall(evidence, stage):
    """Sum the checkpoint main clocks over the measured parent chain."""
    clocks = []
    while stage:
        clock = stage.stage_seconds
        if not finite(clock) or clock <= 0:
            return None
        clocks.append(clock)
        name = stage.job.get("parent")
        if name is None:
            return sum(reversed(clocks))
        parent = evidence.get(name)
        if parent is None or not parent.matched or parent.job["entry"] != stage.job["entry"] \
                or parent.job["seed"] != stage.job["seed"] or parent.actual_step != stage.job["parent_step"]:
            return None
        stage = parent
    return None


def anchor_evidence(schedule):
    checks = {}
    for seed in SEEDS:
        pairs = []
        for step in ANCHORS:
            pair = schedule.pair("E", seed, step)
            if pair is None:
                return None
            baseline = schedule.evidence[stage_id("B0", seed, step)]
            candidate = schedule.evidence[stage_id("E", seed, step)]
            e_clock = cumulative_wall(schedule.evidence, candidate)
            b0_clock = cumulative_wall(schedule.evidence, baseline)
            if e_clock is None or b0_clock is None:
                return None
            pairs.append({**pair, "candidate_cumulative_wall_seconds": e_clock,
                          "baseline_cumulative_wall_seconds": b0_clock})
        checks[str(seed)] = pairs
    return checks


def stage_ledger(schedule):
    """Classify booked stages and reserve each absent reachable stage exactly once."""
    rows = {}
    for step in STEPS:
        for seed in SEEDS:
            job = diagnostic_job(seed, step)
            name, parent = job["id"], job["parent"]
            current = schedule.evidence.get(name)
            parent_stage = schedule.evidence.get(parent)
            before = cumulative_wall(schedule.evidence, parent_stage)
            if name in schedule.jobs:
                cumulative = cumulative_wall(schedule.evidence, current)
                if not schedule.done(name):
                    status = "pending"
                elif current is None or cumulative is None:
                    status = "terminal_failed_or_missing_exact_checkpoint"
                elif cumulative > LIMIT:
                    status = "excluded_over_ceiling"
                else:
                    status = "validated"
                rows[name] = {"status": status, "checkpoint_cumulative_wall_seconds": cumulative}
            elif parent in rows and rows[parent]["status"] in {"unsubmitted", "pending"}:
                rows[name] = {"status": "unsubmitted", "parent_ceiling_seconds": before}
            elif parent_stage is None or before is None:
                rows[name] = {"status": "released_failed_parent_or_clock", "parent_ceiling_seconds": before}
            elif before >= LIMIT:
                rows[name] = {"status": "released_parent_at_ceiling", "parent_ceiling_seconds": before}
            else:
                rows[name] = {"status": "unsubmitted", "parent_ceiling_seconds": before}
    return rows


def next_diagnostics(ledger):
    for step in STEPS:
        proposed = [diagnostic_job(seed, step) for seed in SEEDS
                    if ledger[stage_id("E", seed, step)]["status"] == "unsubmitted"]
        if any(ledger[stage_id("E", seed, step)]["status"] == "pending" for seed in SEEDS):
            return []
        if proposed:
            return proposed
    return []


def admissible_extra_point(point):
    clock = point["cumulative_training_wall_seconds"]
    return finite(clock) and clock <= LIMIT
