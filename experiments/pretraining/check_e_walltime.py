"""CPU-only tests of the E supplemental ledger and isolated append transaction."""

from copy import deepcopy
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest.mock import patch

import e_walltime as extension
from adaptive_evidence import HERE, file_sha, make_job, read_json, stage_id
from adaptive_planner import (
    DISK_PER_G_JOB, DISK_PER_JOB, DISK_RESERVE, Schedule, append_plan, g_original_prefix, json_bytes,
    recover_journal, recorded_e_terminal, persist_e_terminal, utc_now,
)
from check_adaptive_planner import stage
from check_g_admission import rejects


def configured(directory, *, selected="A"):
    schedule = Schedule.__new__(Schedule)
    original = read_json(HERE / "trials.json")
    original = {key: value for key, value in original.items() if key != "adaptive_ranking"}
    original["jobs"] = original["jobs"][:29]
    original["adaptive_admissions"] = original["adaptive_admissions"][:4]
    schedule.plan = deepcopy(original)
    schedule.jobs = {job["id"]: job for job in original["jobs"]}
    for step, decision in ((1800, "1" * 64), (2700, "2" * 64)):
        group = [{**make_job("E", seed, step), "adaptive_decision_sha256": decision} for seed in (0, 1)]
        schedule.plan["jobs"].extend(group)
        schedule.jobs.update({job["id"]: job for job in group})
        schedule.plan["adaptive_admissions"].append({"id": decision, "kind": "append", "method": "E",
                                                    "jobs": [job["id"] for job in group]})
    schedule.pending = []
    schedule.job_state = {}
    schedule.evidence = {}
    schedule.blocked = {}
    schedule.reservations = {}
    schedule.remaining_time = 200000
    schedule.deadline_delay = 225000
    schedule.duration_estimate = 2400
    schedule.job_budget = 2820
    schedule.free_bytes = 100 * 1024**3
    schedule.now = utc_now()
    schedule.directory = directory
    schedule.e_terminal = None
    (directory / extension.PROTOCOL).write_bytes((HERE / extension.PROTOCOL).read_bytes())
    for name in ("scheduler-plan.md", "adaptive_evidence.py"):
        (directory / name).write_bytes((HERE / name).read_bytes())
    schedule.rules_sha = file_sha(directory / "scheduler-plan.md")
    for seed in (0, 1):
        for step in extension.ANCHORS:
            for method, score in (("B0", 0.5), ("A", 0.70 if selected == "A" else 0.52),
                                  ("E", 0.60 if selected == "A" else 0.70)):
                measured(schedule, method, seed, step, score, 1400)
    for name in schedule.jobs:
        schedule.job_state.setdefault(name, {"status": "failed", "definition": schedule.jobs[name]})
    schedule.plan["adaptive_ranking"] = schedule.rank_methods()
    assert schedule.plan["adaptive_ranking"]["candidates"][0]["method"] == selected
    regular_decision = "a" * 64
    ordinary = [{**make_job(arm, 0, 3600), "adaptive_decision_sha256": regular_decision}
                for arm in ("B0", selected)]
    for job in ordinary:
        schedule.jobs[job["id"]] = job
    schedule.plan["jobs"].extend(ordinary)
    schedule.plan["adaptive_admissions"].append({"id": regular_decision, "kind": "paired_curve", "method": selected,
                                                "jobs": [job["id"] for job in ordinary]})
    for arm in ("B0", selected):
        measured(schedule, arm, 0, 3600, 0.65, 1000)
    schedule.plan_path = directory / "trials.json"
    schedule.state_path = directory / "trials.state.json"
    stage_state(schedule)
    g_original_prefix(schedule.plan)
    return schedule, original


def measured(schedule, method, seed, step, score, seconds):
    stage(schedule, method, seed, step, score)
    item = schedule.evidence[stage_id(method, seed, step)]
    item.actual_step = step
    item.stage_seconds = seconds
    run = schedule.directory / "runs" / item.job["id"]
    panel = run / "panel"
    panel.mkdir(parents=True, exist_ok=True)
    receipt = panel / "scores-exploration.json"
    receipt.write_text(json.dumps({"synthetic_fixture_validation_z": score}))
    item.score_sha = file_sha(receipt)
    item.checkpoint = run / "synthetic-step.ckpt"
    item.checkpoint.write_text(f"Synthetic test bytes for {item.job['id']}")
    item.checkpoint_sha = file_sha(item.checkpoint)
    return item


def stage_state(schedule):
    schedule.plan_bytes = json_bytes(schedule.plan)
    schedule.plan_path.write_bytes(schedule.plan_bytes)
    schedule.plan_sha = file_sha(schedule.plan_path)
    schedule.state_path.write_bytes(json_bytes({"jobs": schedule.job_state}))


def resnapshot(schedule):
    schedule.plan = read_json(schedule.plan_path)
    schedule.plan_bytes = schedule.plan_path.read_bytes()
    schedule.plan_sha = file_sha(schedule.plan_path)
    schedule.jobs = {job["id"]: job for job in schedule.plan["jobs"]}
    schedule.pending = [job for job in schedule.jobs.values() if not schedule.done(job["id"])]


def budget_and_real_synthetic_cas():
    with TemporaryDirectory() as folder:
        schedule, original = configured(Path(folder))
        schedule.prepare_walltime()
        proposal = schedule.walltime_proposal()
        budget = proposal.evidence["e_walltime"]["budget"]
        assert budget["total_unsubmitted_jobs"] == 42 and budget["g_unsubmitted_jobs"] == 0
        assert len(budget["protected_primary_seed0_jobs"]) == 38
        assert budget["required_seconds"] == 42 * 2820 and budget["required_free_bytes"] == DISK_RESERVE + 42 * DISK_PER_JOB
        assert len(proposal.evidence["e_walltime"]["booked_jobs"]) == 4
        schedule.remaining_time = budget["required_seconds"]
        schedule.free_bytes = budget["required_free_bytes"]
        assert schedule.walltime_proposal() is not None
        schedule.remaining_time -= 1
        assert schedule.walltime_proposal() is None
        schedule.remaining_time += 1
        schedule.free_bytes -= 1
        assert schedule.walltime_proposal() is None
        schedule.free_bytes += 1
        assert schedule.walltime_proposal() is not None
        schedule.remaining_time += 120
        schedule.free_bytes = 100 * 1024**3
        proposal = schedule.choose()
        assert proposal.action == extension.EVENT and [job["seed"] for job in proposal.jobs] == [0, 1]
        journal = schedule.directory / "adaptive-decisions.jsonl"
        prior_jobs = deepcopy(schedule.plan["jobs"])
        prior_rank = deepcopy(schedule.plan["adaptive_ranking"])
        with patch("adaptive_planner.Schedule", return_value=schedule):
            record = append_plan(schedule, proposal, journal)
            rejects(lambda: append_plan(schedule, proposal, journal), "Plan changed")
        resnapshot(schedule)
        assert schedule.plan["jobs"][:len(prior_jobs)] == prior_jobs
        assert schedule.plan["jobs"][:29] == original["jobs"] and schedule.plan["adaptive_ranking"] == prior_rank
        assert len(extension.history(schedule.plan)) == 1
        assert all(extension.is_diagnostic(job) for job in schedule.pending)
        assert schedule.curve_candidates(prior_rank)[0]["method"] == "A"
        # A crash after compare-and-swap and before the final journal write.
        journal.write_text(journal.read_text().splitlines()[0] + "\n")
        assert record["event_id"] in recover_journal(schedule, journal)
        assert json.loads(journal.read_text().splitlines()[-1])["status"] == "committed_recovered"
        schedule.prepare_walltime()
        assert len(schedule.e_open) == 2 and schedule.walltime_proposal() is None
        quota = schedule.walltime_budget("A", [extension.diagnostic_job(seed, 4500) for seed in (0, 1)])
        assert quota["total_unsubmitted_jobs"] == 40
        assert quota["required_free_bytes"] == DISK_RESERVE + 42 * DISK_PER_JOB
        schedule.job_state[stage_id("E", 0, 3600)] = {"status": "failed", "definition": schedule.jobs[stage_id("E", 0, 3600)]}
        measured(schedule, "E", 1, 3600, 0.90, 1199)
        resnapshot(schedule)
        assert not schedule.pending
        stage_state(schedule)
        schedule.prepare_walltime()
        resume = schedule.walltime_proposal()
        assert [(job["seed"], job["target_steps"]) for job in resume.jobs] == [(1, 4500)]
        assert len(schedule.e_open) == 1
        # Neither beating the 2700-step reference nor falling below it stops work.
        schedule.evidence[stage_id("E", 1, 3600)].score = -10.0
        assert schedule.walltime_proposal().jobs == resume.jobs
        schedule.evidence[stage_id("E", 1, 3600)].stage_seconds = 1200
        schedule.prepare_walltime()
        assert not schedule.e_open and schedule.walltime_proposal() is None
        schedule.evidence[stage_id("E", 1, 3600)].stage_seconds = 1300
        ledger = extension.stage_ledger(schedule)
        assert ledger[stage_id("E", 1, 3600)]["status"] == "excluded_over_ceiling"


def pending_original_protection():
    with TemporaryDirectory() as folder:
        schedule, _ = configured(Path(folder))
        schedule.prepare_walltime()
        # Model outstanding and unsubmitted G originals without reading a GPU gate.
        pending = make_job("G", 0, 1800)
        schedule.pending = [pending]
        schedule.jobs[pending["id"]] = pending
        for seed in (0, 1):
            initial = make_job("G", seed, 900)
            schedule.jobs[initial["id"]] = initial
        guard = make_job("G", 1, 1800)
        jobs = [extension.diagnostic_job(seed, step) for step in extension.STEPS for seed in extension.SEEDS]
        with patch.object(schedule, "uncommitted_screening", side_effect=lambda method: [guard["id"]] if method == "G" else []):
            budget = schedule.walltime_budget("A", jobs)
        assert budget["g_unsubmitted_jobs"] == 1
        assert budget["total_unsubmitted_jobs"] == 43
        assert budget["required_free_bytes"] == DISK_RESERVE + 42 * DISK_PER_JOB + 2 * DISK_PER_G_JOB
        assert pending["id"] not in budget["unsubmitted_original_jobs"]


def primary_and_takeover():
    with TemporaryDirectory() as folder:
        schedule, _ = configured(Path(folder), selected="E")
        schedule.prepare_walltime()
        assert schedule.e_view is None and schedule.walltime_proposal() is None
    with TemporaryDirectory() as folder:
        schedule, _ = configured(Path(folder))
        schedule.prepare_walltime()
        journal = schedule.directory / "adaptive-decisions.jsonl"
        first = schedule.choose()
        with patch("adaptive_planner.Schedule", return_value=schedule):
            append_plan(schedule, first, journal)
        resnapshot(schedule)
        for seed in (0, 1):
            measured(schedule, "E", seed, 3600, 0.55, 1050)
        # Break the regular A branches, so the pre-existing fallback selects E.
        schedule.evidence.pop(stage_id("A", 0, 3600))
        a1 = make_job("A", 1, 3600)
        schedule.jobs[a1["id"]] = a1
        schedule.job_state[a1["id"]] = {"status": "failed", "definition": a1}
        schedule.pending = []
        stage_state(schedule)
        schedule.prepare_walltime()
        assert schedule.e_view["status"] == "regular_e_takeover"
        assert not schedule.e_open and schedule.walltime_proposal() is None
        assert persist_e_terminal(schedule, journal, schedule.e_new_terminal)
        loaded = recorded_e_terminal(journal, schedule.e_view["booking_decision_sha256"])
        assert set(loaded["released_jobs"]) == {stage_id("E", seed, 4500) for seed in (0, 1)}
        # Same-step B0 on seed 0 permits reuse. Seed 1 only needs its B0 arm.
        assert schedule.pair("E", 0, 3600)
        kind, _, jobs, _ = schedule.next_group("E", 1)
        assert kind == "ready" and [job["entry"] for job in jobs] == ["train.py"]
        assert all(job["id"] not in schedule.jobs for job in jobs)
        bad = deepcopy(schedule.plan)
        bad["adaptive_ranking"]["optimizer_step"] = 3600
        rejects(lambda: extension.history(bad), "frozen ranking")


def priority_and_reserve_terminal():
    from g_evidence import validate_g_preflight

    with TemporaryDirectory() as folder:
        directory = Path(folder)
        schedule, _ = configured(directory)
        failed_gate = directory / "diagnostics/G-preflight/receipt.json"
        failed_gate.parent.mkdir(parents=True)
        failed_gate.write_text(json.dumps({"status": "failed", "synthetic_fixture": True}))
        baseline = schedule.evidence[stage_id("B0", 0, 900)]
        rejects(lambda: validate_g_preflight(directory, baseline), "passed GPU gate")
        original_open = Path.open

        def only_visible_evidence(path, *args, **kwargs):
            assert not any(part.startswith(("official", "confirmation", "heldout")) for part in path.parts), path
            return original_open(path, *args, **kwargs)

        active_name = stage_id("A", 0, 3600)
        schedule.evidence.pop(active_name)
        schedule.job_state[active_name]["status"] = "running"
        schedule.pending = [schedule.jobs[active_name]]
        stage_state(schedule)
        with patch.object(Path, "open", only_visible_evidence):
            first = schedule.choose()
        assert first.action == extension.EVENT
        # The existing A job is ahead of every E job in the unchanged prefix.
        journal = directory / "adaptive-decisions.jsonl"
        with patch("adaptive_planner.Schedule", return_value=schedule):
            append_plan(schedule, first, journal)
        resnapshot(schedule)
        assert schedule.plan["jobs"].index(schedule.jobs[stage_id("A", 0, 3600)]) < len(schedule.plan["jobs"]) - 2
        measured(schedule, "A", 0, 3600, 0.65, 1000)
        for seed in (0, 1):
            measured(schedule, "E", seed, 3600, 0.61, 1100)
        resnapshot(schedule)
        assert not schedule.pending
        stage_state(schedule)
        schedule.remaining_time = 39 * 2820
        next_step = schedule.choose()
        assert next_step.action == "paired_curve"
        assert schedule.e_new_terminal["reason"] == "budget_exhausted_terminal"
        assert not schedule.e_open and persist_e_terminal(schedule, journal, schedule.e_new_terminal)
        assert recorded_e_terminal(journal, schedule.e_view["booking_decision_sha256"]) == schedule.e_new_terminal


def timing_filters():
    import sys

    sys.path.insert(0, str(HERE / "evaluation"))
    from time_to_performance import e_supplement, paired_mean, reach, within

    def point(seed, step, seconds, score, diagnostic=False, on_grid=True):
        return {"seed": seed, "step": step, "validation_z": score, "cumulative_training_wall_seconds": seconds,
                "score_sha256": f"Synthetic CPU only {seed}/{step}", "on_preregistered_grid": on_grid,
                **({"e_walltime_diagnostic": True} if diagnostic else {})}

    e = {seed: [point(seed, 900, 1400, 0.2), point(seed, 1800, 2800, 0.3), point(seed, 2700, 4200, 0.4)]
         for seed in (0, 1)}
    baseline = {seed: [point(seed, 900, 1600, 0.1), point(seed, 1800, 3200, 0.3),
                       point(seed, 2700, 4800, 0.6), point(seed, 3600, 6200, 0.7)]
                for seed in (0, 1)}
    extras = {
        0: [point(0, 3600, 5300, 0.58, True), point(0, 4500, 5400.001, 1.1, True)],
        1: [point(1, 3600, 5400, 0.65, True), point(1, 4400, 5410, 1.5, True, False)],
    }
    packets = {seed: e[seed] + extras[seed] for seed in (0, 1)}
    assert reach(packets[0], 0.60)["status"] == "not_observed"
    assert reach(packets[1], 0.60)["hit"]["step"] == 3600
    assert [point["step"] for point in paired_mean(packets)] == [900, 1800, 2700, 3600]
    assert within(packets[0], 6000)["step"] == 3600 and within(packets[1], 6000)["step"] == 3600
    assert reach(baseline[0], 0.65)["hit"]["step"] == 3600
    assert paired_mean(baseline)[-1]["cumulative_training_wall_seconds"] == 6200
    assert within(baseline[1], 6300)["step"] == 3600
    references = {seed: baseline[seed][2] for seed in (0, 1)}
    result = e_supplement(extras, {"B0": baseline, "E": e}, references, 0.6, 1.1647386409321967)
    assert result["excluded_diagnostic_points"][0][0]["score_sha256"] == extras[0][1]["score_sha256"]
    assert result["excluded_diagnostic_points"][1][0]["step"] == 4400
    assert result["earlier_observed_than_b0_by_training_seed"] == {0: None, 1: False}
    assert result["comparisons"]["same_time_budgets_by_training_seed"][1]["5400"]["validation_z_delta_vs_b0"] > 0
    reuse = {key: value for key, value in extras[0][1].items() if key != "e_walltime_diagnostic"}
    reuse["regular_paired_reuse"] = True
    assert reach([reuse], 1.0)["hit"]["step"] == 4500


if __name__ == "__main__":
    budget_and_real_synthetic_cas()
    pending_original_protection()
    primary_and_takeover()
    priority_and_reserve_terminal()
    timing_filters()
    print("Synthetic E CPU checks passed for exact resource bounds, CAS, restart, takeover, source isolation and all timing filters.")
