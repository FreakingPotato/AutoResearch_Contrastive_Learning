"""Exercise selection and append-only updates without changing the active plan."""

import copy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from adaptive_evidence import (
    HERE, METHOD_ENTRY, Stage, audited_score, file_sha, read_json, stage_id, validate_f_cpu, validate_replication_suffix,
)
from adaptive_planner import (
    DISK_PER_JOB, DISK_RESERVE, Schedule, Proposal, append_plan, document_sha, json_bytes, make_job, post_lock,
    recover_journal, replication_proposal, utc_now,
)


def fixture():
    schedule = Schedule.__new__(Schedule)
    schedule.directory = HERE
    schedule.plan = read_json(HERE / "trials.json")
    schedule.plan["jobs"] = schedule.plan["jobs"][:20]
    schedule.jobs = {job["id"]: job for job in schedule.plan["jobs"]}
    schedule.job_state = {}
    schedule.evidence = {}
    schedule.blocked = {}
    schedule.reservations = {}
    schedule.remaining_time = 200_000
    schedule.duration_estimate = 2400
    schedule.job_budget = 2820
    schedule.pending = []
    return schedule


def stage(schedule, method, seed, step, score):
    name = stage_id(method, seed, step)
    job = schedule.jobs.setdefault(name, make_job(method, seed, step))
    schedule.job_state[name] = {"status": "complete", "definition": job}
    manifest = {
        "initial_encoder_sha256": str(seed), "index_manifest_sha256": "index",
        "model": {}, "projector": {}, "optimizer": {}, "data": {}, "precision": "bf16", "world_size": 2,
        "scheduler": {"warmup_steps": 2000},
    }
    schedule.evidence[name] = Stage(job, manifest, {}, score, f"score:{name}", Path("/synthetic") / name,
                                    f"checkpoint:{name}", f"encoder:{name}", 1600, 56000, 230_000_000)


def selection_checks():
    schedule = fixture()
    for seed in (0, 1):
        stage(schedule, "B0", seed, 2700, 0.5)
        stage(schedule, "A", seed, 2700, (0.54, 0.49)[seed])
        stage(schedule, "B", seed, 2700, (0.51, 0.51)[seed])
        stage(schedule, "D", seed, 2700, (0.51, 0.51)[seed])
    ranking = schedule.rank_methods()
    assert [item["method"] for item in ranking["candidates"]] == ["B", "D", "A"]
    proposal = schedule.long_curve(ranking)
    assert [(job["entry"], job["seed"], job["parent_step"], job["target_steps"]) for job in proposal.jobs] == [
        ("train.py", 0, 2700, 3600), (METHOD_ENTRY["B"], 0, 2700, 3600),
    ]
    stage(schedule, "B0", 0, 3600, 0.5)
    assert [job["entry"] for job in schedule.long_curve(ranking).jobs] == [METHOD_ENTRY["B"]]
    stage(schedule, "B", 0, 3600, 0.49)
    assert schedule.long_curve(ranking).jobs[0]["seed"] == 1
    schedule.remaining_time = 2 * 19 * schedule.duration_estimate
    assert schedule.long_curve(ranking).jobs[0]["seed"] == 0
    for seed in (0, 1):
        next_stage = 4500 if seed == 0 else 3600
        failed = make_job("B", seed, next_stage)
        schedule.jobs[failed["id"]] = failed
        schedule.job_state[failed["id"]] = {"status": "failed"}
    assert schedule.long_curve(ranking).method == "D"
    assert make_job("B", 0, 20_000)["parent_step"] == 19_800
    assert ranking["candidates"][0]["both_positive"] is True


def compare_and_swap_checks():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        snapshot = fixture()
        snapshot.now = utc_now()
        snapshot.rules_sha = file_sha(HERE / "scheduler-plan.md")
        snapshot.free_bytes = 50 * 1024**3
        snapshot.plan_path = root / "trials.json"
        snapshot.plan_bytes = json_bytes(snapshot.plan)
        snapshot.plan_sha = document_sha(snapshot.plan)
        snapshot.plan_path.write_bytes(snapshot.plan_bytes)
        journal = root / "decisions.jsonl"
        proposal = Proposal("append", "Synthetic new experiment.", [make_job("D", 0, 900)])
        record = append_plan(snapshot, proposal, journal)
        changed = read_json(snapshot.plan_path)
        assert changed["jobs"][:-1] == snapshot.plan["jobs"]
        assert changed["jobs"][-1]["adaptive_decision_sha256"] == record["event_id"]
        assert [json.loads(line)["status"] for line in journal.read_text().splitlines()] == ["proposed", "committed"]
        try:
            append_plan(snapshot, proposal, journal)
        except ValueError as exc:
            assert "Plan changed" in str(exc)
        else:
            raise AssertionError("A stale append unexpectedly passed compare-and-swap.")
        assert read_json(snapshot.plan_path) == changed
        journal.write_text(journal.read_text().splitlines()[0] + "\n")
        snapshot.jobs = {job["id"]: job for job in changed["jobs"]}
        assert record["event_id"] in recover_journal(snapshot, journal)
        assert json.loads(journal.read_text().splitlines()[-1])["status"] == "committed_recovered"


def tamper_checks():
    plan = read_json(HERE / "trials.json")
    panel = read_json(HERE / "evaluation/panel.json")
    path = HERE / "runs/baseline-scratch-s0-v1/panel/scores-exploration.json"
    score = read_json(path)
    audited_score(plan, panel, score, score["checkpoint_sha256"])
    for bad in ({**score, "validation_z": score["validation_z"] + 1e-4}, {**score, "cut": "test"}):
        try:
            audited_score(plan, panel, bad, score["checkpoint_sha256"])
        except ValueError:
            continue
        raise AssertionError("An invalid validation packet was accepted.")
    duplicate = copy.deepcopy(score)
    duplicate["results"][-1] = duplicate["results"][0]
    try:
        audited_score(plan, panel, duplicate, score["checkpoint_sha256"])
    except ValueError:
        return
    raise AssertionError("Duplicate validation units were accepted.")


def post_lock_checks(method="B"):
    with TemporaryDirectory() as directory:
        root = Path(directory)
        schedule = fixture()
        schedule.directory = root
        schedule.panel = read_json(HERE / "evaluation" / "panel.json")
        if method == "G":
            screening = [make_job("G", seed, step) for seed in (0, 1) for step in (900, 1800, 2700)]
            schedule.plan["jobs"].extend(screening)
            schedule.jobs.update({job["id"]: job for job in screening})
        schedule.deadline_delay = 20_000
        schedule.free_bytes = 50 * 1024**3
        for seed in (0, 1):
            for arm, score in (("B0", 0.5), (method, 0.52)):
                stage(schedule, arm, seed, 2700, score)
                name = stage_id(arm, seed, 2700)
                item = schedule.evidence[name]
                folder = root / "runs" / name
                panel = folder / "panel"
                panel.mkdir(parents=True)
                score_path = panel / "scores-exploration.json"
                score_path.write_bytes(json_bytes({"value": score}))
                item.score_sha = file_sha(score_path)
                item.checkpoint = folder / "final.ckpt"
                item.checkpoint.write_text(f"fixture weights for {name}")
                item.checkpoint_sha = file_sha(item.checkpoint)
        finalization = root / "evaluation" / "finalization"
        finalization.mkdir(parents=True)
        extra = root / "evaluation" / "official-additional.json"
        extra.write_bytes((HERE / "evaluation" / extra.name).read_bytes())
        committed = finalization / "committed-plan.json"
        committed.write_bytes(json_bytes(schedule.plan))
        selection = finalization / "selection-lock.json"
        reference = finalization / "reference-lock.json"
        pair = schedule.pair(method, 0, 2700)

        def sealed(stage):
            return {"checkpoint_sha256": stage["checkpoint_sha256"],
                    "exploration_receipt_sha256": stage["score_sha256"],
                    "training_seed": stage["seed"], "step": stage["step"],
                    "validation_z": stage["validation_z"] + 1e-15}

        protocol = {"phase": "frozen_exploration_selection", "cut": "validation", "comparison_basis": "matched-step",
                    "panel_sha256": schedule.plan["panel_sha256"], "probe_source_sha256": schedule.plan["probe_source_sha256"]}
        selection.write_bytes(json_bytes({**protocol, "candidate": sealed(pair["candidate"]), "reference": sealed(pair["baseline"])}))
        reference.write_bytes(json_bytes({**protocol, "candidate": sealed(pair["baseline"]), "reference": sealed(pair["candidate"])}))
        confirmation = {}
        names = set(schedule.panel["datasets"]) | set(read_json(extra))
        matrices = {}
        for role in ("candidate", "reference"):
            path = finalization / f"{role}-confirmation.json"
            path.write_bytes(b"Synthetic receipt used only for its hash.\n")
            confirmation[role] = file_sha(path)
            matrices[role] = {name: {"rows": 5, "feature_sha256": "0" * 64} for name in names}
        bundle = finalization / "feature-bundle.json"
        bundle.write_bytes(json_bytes(matrices))
        initial = {
            "pair": pair, "selected_method": method, "selected_entry": METHOD_ENTRY[method],
            "plan_sha256": file_sha(committed), "committed_job_ids": [job["id"] for job in schedule.plan["jobs"]],
            "ranking": schedule.rank_methods(), "schema_version": 1, "status": "finalizer_ready",
            "deadline_utc": schedule.plan["deadline_utc"],
        }
        handoff = root / "finalizer-ready.json"
        handoff.write_bytes(json_bytes(initial))
        release = root / "gpu-released-for-replication.json"
        proof = {
            "schema_version": 1, "status": "gpu_released_for_replication", "handshake_sha256": file_sha(handoff),
            "selection_sha256": file_sha(selection), "plan_sha256": initial["plan_sha256"],
            "reference_selection_sha256": file_sha(reference), "feature_bundle_sha256": file_sha(bundle),
            "confirmation_sha256": confirmation,
            "selected_method": method, "selected_entry": METHOD_ENTRY[method], "seed": 0, "step": 2700,
            "checkpoint_sha256": {"candidate": pair["candidate"]["checkpoint_sha256"],
                                  "reference": pair["baseline"]["checkpoint_sha256"]},
        }
        release.write_bytes(json_bytes(proof))
        proposal = post_lock(schedule, handoff)
        assert proposal.action == "post_lock_pair"
        assert len(proposal.jobs) == 2 and all(job["seed"] == 1 and job["target_steps"] == 3600 for job in proposal.jobs)
        schedule.deadline_delay = 5639
        assert post_lock(schedule, handoff).action == "post_lock_diagnostic"
        changed = reference.read_bytes()
        reference.write_bytes(json_bytes({"scope": "changed"}))
        assert post_lock(schedule, handoff).action == "wait"
        reference.write_bytes(changed)
        incomplete = copy.deepcopy(matrices)
        incomplete["reference"].pop(next(iter(names)))
        bundle.write_bytes(json_bytes(incomplete))
        assert post_lock(schedule, handoff).action == "wait"
        release.write_bytes(json_bytes({**proof, "feature_bundle_sha256": file_sha(bundle)}))
        assert post_lock(schedule, handoff).action == "wait"
        bundle.write_bytes(json_bytes(matrices))
        release.write_bytes(json_bytes(proof))
        schedule.deadline_delay = 20_000
        schedule.plan_path = root / "trials.json"
        schedule.plan_bytes = committed.read_bytes()
        schedule.plan_path.write_bytes(schedule.plan_bytes)
        schedule.plan_sha = file_sha(committed)
        schedule.now = utc_now()
        rules = root / "scheduler-plan.md"
        rules.write_bytes((HERE / rules.name).read_bytes())
        (root / "adaptive_evidence.py").write_bytes((HERE / "adaptive_evidence.py").read_bytes())
        schedule.rules_sha = file_sha(rules)
        appended = append_plan(schedule, post_lock(schedule, handoff), root / "decisions.jsonl")
        saved = read_json(schedule.plan_path)
        suffix = validate_replication_suffix(schedule.plan, saved, method)
        assert [job["post_lock_parent_checkpoint_sha256"] for job in suffix] == [
            schedule.evidence[job["parent"]].checkpoint_sha for job in proposal.jobs
        ] and appended["new_plan_sha256"] == file_sha(schedule.plan_path)
        restart_checks(root, finalization, handoff, release, schedule, proposal.jobs, method)


def restart_checks(root, finalization, handoff, release, schedule, jobs, method):
    original = copy.deepcopy(schedule.plan)
    suffix = []
    for job in jobs:
        digest = "a" * 64
        parent = schedule.evidence[job["parent"]]
        parent.checkpoint_sha = digest
        folder = root / "runs" / job["parent"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "panel-input.json").write_bytes(json_bytes({
            "step": job["parent_step"], "checkpoint_sha256": digest, "panel_sha256": original["panel_sha256"],
            "probe_source_sha256": original["probe_source_sha256"],
        }))
        suffix.append({**job, "adaptive_decision_sha256": "b" * 64, "post_lock_replication": True,
                       "post_lock_parent_checkpoint_sha256": digest})
    plan = {**original, "jobs": original["jobs"] + suffix}
    assert validate_replication_suffix(original, plan, method) == suffix
    args = SimpleNamespace(plan=root / "trials.json", signal=handoff, release=release, output=finalization)
    sys.path.insert(0, str(HERE / "evaluation"))
    from finalize_research import read_handoff
    args.plan.write_bytes(json_bytes(plan))
    restored, digest, ready, signal_digest = read_handoff(args)
    assert restored == original and digest == ready["plan_sha256"] and signal_digest == file_sha(handoff)
    schedule.plan = {**original, "jobs": original["jobs"] + suffix}
    schedule.pending = suffix
    schedule.jobs.update({job["id"]: job for job in suffix})
    assert post_lock(schedule, handoff).action == "wait"

    def reject(action):
        try:
            action()
        except ValueError:
            return
        raise AssertionError("Invalid frozen-plan suffix was accepted.")

    for bad_suffix in (
        list(reversed(suffix)), suffix[:1], [*suffix, *suffix],
        [{**suffix[0], "seed": 0}, suffix[1]],
        [{**suffix[0], "entry": METHOD_ENTRY["A"]}, suffix[1]],
        [{**suffix[0], "parent_step": 1800}, suffix[1]],
        [{**suffix[0], "adaptive_decision_sha256": "bad"}, suffix[1]],
        [{**suffix[0], "post_lock_replication": 1}, suffix[1]],
        [{**suffix[0], "post_lock_parent_checkpoint_sha256": "bad"}, suffix[1]],
        [{**suffix[0], "target_steps": 4500}, suffix[1]],
    ):
        reject(lambda: validate_replication_suffix(original, {**original, "jobs": original["jobs"] + bad_suffix}, method))
    reject(lambda: validate_replication_suffix(original, {**plan, "train_seconds": 1}, method))
    new_seed = [{**make_job(arm, 2, 900), "adaptive_decision_sha256": "c" * 64, "post_lock_replication": True}
                for arm in ("B0", method)]
    reject(lambda: validate_replication_suffix(original, {**original, "jobs": original["jobs"] + new_seed}, method))
    at_20k = {**original, "jobs": original["jobs"] + [make_job(arm, seed, 20_000)
               for arm in ("B0", method) for seed in (0, 1)]}
    assert validate_replication_suffix(at_20k, {**at_20k, "jobs": at_20k["jobs"] + new_seed}, method) == new_seed
    wrong_parent = [{**suffix[0], "post_lock_parent_checkpoint_sha256": "d" * 64}, suffix[1]]
    schedule.plan = {**original, "jobs": original["jobs"] + wrong_parent}
    assert "checkpoint SHA changed" in post_lock(schedule, handoff).reason
    args.plan.write_bytes(json_bytes(schedule.plan))
    reject(lambda: read_handoff(args))
    args.plan.write_bytes(json_bytes(plan))
    release.unlink()
    reject(lambda: read_handoff(args))


def replication_seed_checks():
    schedule = fixture()
    schedule.deadline_delay = 20_000
    schedule.free_bytes = 50 * 1024**3
    for seed in (0, 1):
        for arm in ("B0", "B"):
            stage(schedule, arm, seed, 2700, 0.5)
    for arm in ("B0", "B"):
        stage(schedule, arm, 2, 900, 0.5)
    assert replication_proposal(schedule, "B", {}).jobs[0]["seed"] == 1
    schedule.deadline_delay = 2 * schedule.job_budget - 1
    assert replication_proposal(schedule, "B", {}).evidence["replication_seed"] == 1
    schedule.deadline_delay += 1
    schedule.free_bytes = DISK_RESERVE + 2 * DISK_PER_JOB - 1
    assert replication_proposal(schedule, "B", {}).action == "post_lock_diagnostic"
    schedule.free_bytes += 1
    assert replication_proposal(schedule, "B", {}).action == "post_lock_pair"
    stage(schedule, "B0", 1, 3600, 0.5)
    schedule.deadline_delay = schedule.job_budget
    half = replication_proposal(schedule, "B", {})
    assert [job["entry"] for job in half.jobs] == [METHOD_ENTRY["B"]]
    assert half.evidence["reused_same_step_arms"] == [schedule.evidence[stage_id("B0", 1, 3600)].receipt()]
    schedule.deadline_delay = 20_000
    failed = make_job("B", 1, 3600)
    schedule.jobs[failed["id"]] = failed
    schedule.job_state[failed["id"]] = {"status": "failed", "definition": failed, "stage": "evaluation",
                                        "reason": "Hash mismatch.", "evaluation_attempts": 2}
    assert replication_proposal(schedule, "B", {}).action == "wait"
    schedule.job_state[failed["id"]]["reason"] = "Attempt limit reached."
    after_failure = replication_proposal(schedule, "B", {})
    assert after_failure.jobs[0]["seed"] == 2 and after_failure.jobs[0]["target_steps"] == 1800
    for arm in ("B0", "B"):
        name = stage_id(arm, 2, 900)
        schedule.jobs.pop(name)
        schedule.evidence.pop(name)
        schedule.job_state.pop(name)
    assert replication_proposal(schedule, "B", {}).action == "post_lock_diagnostic"
    schedule.job_state[failed["id"]].update(status="complete")
    assert replication_proposal(schedule, "B", {}).action == "wait"
    for step in (*range(3600, 19_801, 900), 20_000):
        for arm in ("B0", "B"):
            stage(schedule, arm, 1, step, 0.5)
    assert replication_proposal(schedule, "B", {}).action == "post_lock_diagnostic"
    for step in (*range(3600, 19_801, 900), 20_000):
        for arm in ("B0", "B"):
            stage(schedule, arm, 0, step, 0.5)
    fresh = replication_proposal(schedule, "B", {})
    assert fresh.evidence["replication_trigger"] == "both_primary_seeds_at_20k"
    assert [job["seed"] for job in fresh.jobs] == [2, 2] and all("parent" not in job for job in fresh.jobs)
    for step in range(900, 19_801, 900):
        for arm in ("B0", "B"):
            stage(schedule, arm, 2, step, 0.5)
    last = replication_proposal(schedule, "B", {})
    assert [(job["parent_step"], job["target_steps"]) for job in last.jobs] == [(19_800, 20_000)] * 2


def formal_handoff_checks(method="B"):
    schedule = fixture()
    schedule.now = utc_now()
    schedule.plan_sha = document_sha(schedule.plan)
    stage(schedule, "B0", 0, 2700, 0.50)
    stage(schedule, method, 0, 2700, 0.52)
    single_seed = schedule.handoff(Proposal("finalize", "Synthetic incomplete pair.", ranking=schedule.rank_methods()))
    assert single_seed["pair"] is None and single_seed["selected_entry"] is None
    stage(schedule, "B0", 1, 2700, 0.55)
    stage(schedule, method, 1, 2700, 0.57)
    stage(schedule, "B0", 0, 3600, 0.60)
    stage(schedule, method, 0, 3600, 0.59)
    both = schedule.handoff(Proposal("finalize", "Synthetic complete pair.", ranking=schedule.rank_methods()))
    assert both["pair"]["seed"] == 0 and both["pair"]["step"] == 3600
    assert both["deepest_two_seed_shared_step"] == 2700


    sys.path.insert(0, str(HERE / "evaluation"))
    from finalize_research import choose_pair

    pair, rejection = choose_pair(both, schedule.evidence)
    assert rejection is None and pair["candidate"].job["entry"] == METHOD_ENTRY[method]


def padding_e_checks():
    schedule = fixture()
    schedule.free_bytes = 50 * 1024**3
    for seed in (0, 1):
        stage(schedule, "B0", seed, 900, 0.60)
        stage(schedule, "B0", seed, 1800, 0.63)
        stage(schedule, "B0", seed, 2700, 0.65)
    with patch("adaptive_planner.validate_e_preflight", return_value={"gpu_receipt_sha256": "validated"}):
        first, waiting = schedule.padding_e()
    assert waiting and [job["seed"] for job in first.jobs] == [0, 1]
    assert all("target_steps" not in job for job in first.jobs)
    for seed in (0, 1):
        stage(schedule, "E", seed, 900, 0.59)
    second, waiting = schedule.padding_e()
    assert waiting and all(job["target_steps"] == 1800 for job in second.jobs)
    for seed in (0, 1):
        stage(schedule, "E", seed, 1800, 0.62)
    third, waiting = schedule.padding_e()
    assert waiting and all(job["target_steps"] == 2700 for job in third.jobs)
    for seed in (0, 1):
        for method in ("A", "B", "D", "E"):
            stage(schedule, method, seed, 2700, 0.67)
    assert [row["method"] for row in schedule.rank_methods()["candidates"]] == ["A", "B", "D", "E"]


def factorial_f_checks():
    proof = validate_f_cpu(HERE)
    assert set(proof["b0_manifest_sha256"]) == {"0", "1"}
    schedule = fixture()
    schedule.free_bytes = 90 * 1024**3
    for seed in (0, 1):
        start = make_job("D", seed, 900)
        schedule.jobs[start["id"]] = start
    with patch("adaptive_planner.read_json", return_value={"status": "waiting"}):
        first, waiting = schedule.factor_f()
        reserve = first.evidence["f_admission_budget"]
        assert waiting and [job["seed"] for job in first.jobs] == [0, 1]
        assert reserve["primary_seed0_reserved_jobs"] == 40
        assert len(reserve["D_conditional_uncommitted_jobs"]) == 4
        assert len(reserve["E_conditional_uncommitted_jobs"]) == 6
        assert reserve["reserved_jobs"] == 56
        schedule.remaining_time = 55 * schedule.job_budget
        assert schedule.factor_f()[0] is None
        assert "reserved time" in schedule.blocked["F pre-registered comparison"]
        stage(schedule, "D", 0, 900, 0.5)
        stage(schedule, "D", 1, 900, 0.6)
        stage(schedule, "B0", 0, 900, 0.6)
        stage(schedule, "B0", 1, 900, 0.6)
        assert not schedule.f_admission_budget()["D_conditional_uncommitted_jobs"]
    for seed in (0, 1):
        for step in (900, 1800, 2700):
            stage(schedule, "B0", seed, step, 0.60)
        stage(schedule, "F", seed, 900, 0.54)
    next_stage, waiting = schedule.factor_f()
    assert waiting and all(job["parent_step"] == 900 and job["target_steps"] == 1800 for job in next_stage.jobs)
    for seed in (0, 1):
        stage(schedule, "F", seed, 1800, 0.55)
    next_stage, waiting = schedule.factor_f()
    assert waiting and all(job["parent_step"] == 1800 and job["target_steps"] == 2700 for job in next_stage.jobs)
    for name in schedule.jobs:
        schedule.job_state.setdefault(name, {"status": "failed"})
    second_seed_final = next_stage.jobs[-1]
    schedule.jobs[second_seed_final["id"]] = second_seed_final
    schedule.job_state[second_seed_final["id"]] = {"status": "running"}
    stage(schedule, "F", 0, 2700, 0.65)
    for seed in (0, 1):
        for method in ("A", "B", "D", "E"):
            stage(schedule, method, seed, 2700, 0.65)
    schedule.pending = [second_seed_final]
    schedule.deadline_delay = 220_000
    schedule.remaining_time = 200_000
    with patch.object(schedule, "padding_e", return_value=(None, False)), patch.object(schedule, "further", return_value=None):
        assert schedule.choose().reason.startswith("The admitted F comparison")
        stage(schedule, "F", 1, 2700, 0.65)
        schedule.pending = []
        assert schedule.choose().action == "paired_curve"
    ranking = schedule.rank_methods()
    assert [item["method"] for item in ranking["candidates"]] == ["A", "B", "D", "E", "F"]
    f = ranking["dcl_factorial"]["2700"]
    assert f["training_seeds"]["0"]["score_sha256"]["F"] == f"score:{stage_id('F', 0, 2700)}"
    interaction = f["two_seed_effects"]["interaction"]
    assert abs(interaction["mean"] + 0.05) < 1e-12 and interaction["range"] == [interaction["mean"]] * 2
    assert "interaction" not in ranking["dcl_factorial"]["900"]["two_seed_effects"]


def factorial_append_checks():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        schedule = fixture()
        schedule.now = utc_now()
        schedule.rules_sha = file_sha(HERE / "scheduler-plan.md")
        schedule.free_bytes = 90 * 1024**3
        schedule.plan_path = root / "trials.json"
        schedule.plan_bytes = json_bytes(schedule.plan)
        schedule.plan_sha = document_sha(schedule.plan)
        schedule.plan_path.write_bytes(schedule.plan_bytes)
        journal = root / "decisions.jsonl"
        first, _ = schedule.factor_f()
        slots = first.evidence["f_admission_budget"]["reserved_jobs"]
        schedule.remaining_time = (slots - 1) * schedule.job_budget
        try:
            append_plan(schedule, first, journal)
        except ValueError as exc:
            assert "remaining deadline or disk allowance" in str(exc)
        else:
            raise AssertionError("F was admitted without time for the protected stages.")
        assert schedule.plan_path.read_bytes() == schedule.plan_bytes and not journal.exists()
        schedule.remaining_time = slots * schedule.job_budget + 60
        with patch("adaptive_planner.validate_f_cpu", return_value={}):
            try:
                append_plan(schedule, first, journal)
            except ValueError as exc:
                assert "F diagnostic" in str(exc)
            else:
                raise AssertionError("F was admitted with different CPU evidence.")
        assert schedule.plan_path.read_bytes() == schedule.plan_bytes and not journal.exists()
        record = append_plan(schedule, first, journal)
        current = read_json(schedule.plan_path)
        assert current["jobs"][:-2] == schedule.plan["jobs"]
        assert all(job["entry"] == METHOD_ENTRY["F"] for job in current["jobs"][-2:])
        assert record["evidence"]["f_admission_budget"]["primary_seed0_reserved_jobs"] == 40


if __name__ == "__main__":
    selection_checks()
    compare_and_swap_checks()
    tamper_checks()
    post_lock_checks()
    post_lock_checks("G")
    replication_seed_checks()
    formal_handoff_checks()
    formal_handoff_checks("G")
    padding_e_checks()
    factorial_f_checks()
    factorial_append_checks()
    print("Planner ranking, budget, immutable append, recovery, score validation, GPU release, replication and F/G admission paths passed.")
