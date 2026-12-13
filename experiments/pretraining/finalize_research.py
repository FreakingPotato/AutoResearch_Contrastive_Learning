"""Resume the locked Orthrus validation and official benchmark closeout."""

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import monotonic, sleep, time

from panel_common import (
    HERE, OFFICIAL_ADDENDUM_SHA256, PANEL_SHA256, ROOT, WORK, atomic_json, load_json,
    load_official_panel, load_panel, sha,
)
from export_public_status import encoded
from report import write_temporary

PRETRAINING = HERE.parent
sys.path.insert(0, str(PRETRAINING))
from adaptive_evidence import METHOD_ENTRY, aggregate, audit_stage, file_sha, paired_difference, require, validate_replication_suffix


POLL_SECONDS = 10
MAX_ATTEMPTS = 2
TERMINAL_QUEUE = {"complete", "failed"}
TERMINAL_CLOSEOUT = {"complete", "exploration_only", "validation_incomplete", "deadline_reached", "failed"}
CV_PYTHON = WORK / "mrnabench-eval/cv-env/bin/python"
TRAIN_PYTHON = WORK / "venv/bin/python"
PROBE = HERE / "validation_probe.py"
EMBED = HERE / "embed_encoder.py"
OFFICIAL = HERE / "official_test.py"
LOCK = HERE / "lock_finalist.py"
ROLES = ("candidate", "reference")
EXTRACTION_GROUPS = (
    ("mrl-sample-egfp", "mrl-sample-varying", "mrl-hl-lbkwk"),
    ("mrl-sample-mcherry", "mrl-sample-designed", "translation-efficiency-mouse",
     "eclip-binding-k562", "vep-traitgym-complex", "utr-variants-bohn-utr3"),
)
VALIDATION_GROUPS = (
    ("eclip-binding-hepg2", "rna-loc-fazal", "rnahl-mouse", "mrl-sugimoto", "vep-traitgym-mendelian",
     "translation-efficiency-human"),
    ("mirna-target", "rna-lifecycle-ietswaart", "rnahl-human", "utr-variants-bohn-utr5"),
)


class CloseoutTimeout(RuntimeError):
    pass


class CloseoutInterrupted(RuntimeError):
    pass


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def timestamp(series):
    return datetime.fromisoformat(series).timestamp()


def json_receipt(path):
    raw = path.read_bytes()
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def process_identity(pid):
    try:
        fields = (Path(f"/proc/{pid}") / "stat").read_text().rsplit(")", 1)[1].split()
    except (FileNotFoundError, ProcessLookupError):
        return None
    return None if fields[0] == "Z" else fields[19]


def departed(handle):
    identity = process_identity(handle["pid"])
    return identity is None or identity != handle["identity"]


def gpu_idle():
    try:
        result = subprocess.check_output([
            "nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader,nounits",
        ], text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return False
    return not result.strip()


def read_handoff(args):
    plan, plan_digest = json_receipt(args.plan)
    signal_path = args.signal or args.plan.parent / "finalizer-ready.json"
    if not signal_path.is_file():
        return plan, plan_digest, None, None
    ready, ready_digest = json_receipt(signal_path)
    if args.release.is_file() and plan_digest != ready.get("plan_sha256"):
        original, original_digest = json_receipt(args.output / "committed-plan.json")
        released = load_json(args.release)
        method = ready.get("selected_method")
        require(original_digest == ready.get("plan_sha256")
                and released.get("schema_version") == 1 and released.get("status") == "gpu_released_for_replication"
                and released.get("plan_sha256") == original_digest and released.get("handshake_sha256") == ready_digest
                and released.get("selected_method") == method
                and released.get("selected_entry") == ready.get("selected_entry") == METHOD_ENTRY.get(method),
                "The post-release plan was not authorized by the frozen handoff.")
        suffix = validate_replication_suffix(original, plan, method)
        for job in suffix:
            if "parent" in job:
                receipt = args.plan.parent / "runs" / job["parent"] / "panel-input.json"
                parent = load_json(receipt)
                require(parent["step"] == job["parent_step"]
                        and parent["checkpoint_sha256"] == job["post_lock_parent_checkpoint_sha256"]
                        and parent["panel_sha256"] == original["panel_sha256"]
                        and parent["probe_source_sha256"] == original["probe_source_sha256"],
                        "The replication parent differs from its recorded validation input.")
        plan, plan_digest = original, original_digest
    ids = [job["id"] for job in plan["jobs"]]
    require(ready.get("schema_version") == 1 and ready.get("status") == "finalizer_ready"
            and ready["plan_sha256"] == plan_digest and ready["deadline_utc"] == plan["deadline_utc"]
            and ready["committed_job_ids"] == ids and len(ids) == len(set(ids)),
            "The handoff does not identify the complete frozen queue.")
    if plan.get("adaptive_ranking"):
        require(ready.get("ranking") == plan["adaptive_ranking"],
                "The handoff ranking differs from the frozen training plan.")
    return plan, plan_digest, ready, ready_digest


def queue_evidence(state_path, ready, released=False):
    if not state_path.is_file():
        return None, ready["committed_job_ids"]
    state = load_json(state_path)
    jobs = state.get("jobs", {})
    open_jobs = []
    for name in ready["committed_job_ids"]:
        job = jobs.get(name, {})
        handle = job.get("process")
        if job.get("status") not in TERMINAL_QUEUE or (handle and not departed(handle)):
            open_jobs.append(name)
    if not released and (state.get("plan_sha256") != ready["plan_sha256"]
                         or state.get("status") not in {"idle", "deadline_reached"}):
        return None, open_jobs
    return (state if not open_jobs else None), open_jobs


def audit_exploration(directory, plan, panel, queue, check_clock=None):
    stages, rejected = {}, {}
    for job in plan["jobs"]:
        state = queue["jobs"].get(job["id"], {})
        if job.get("entry") not in METHOD_ENTRY.values() or state.get("status") != "complete":
            continue
        if check_clock is not None:
            check_clock()
        try:
            stages[job["id"]] = audit_stage(directory, plan, panel, job, state, stages)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, EOFError) as error:
            rejected[job["id"]] = str(error)
    return stages, rejected


def matched_stages(stages, selected_entry):
    index = defaultdict(dict)
    for stage in stages.values():
        job = stage.job
        if job["entry"] in (METHOD_ENTRY["B0"], selected_entry):
            key = job["seed"], stage.receipt()["step"]
            index[key][job["entry"]] = stage
    pairs = {}
    for key, entries in index.items():
        if len(entries) == 2:
            a, b = entries[selected_entry], entries[METHOD_ENTRY["B0"]]
            try:
                paired_difference(b, a)
            except ValueError:
                continue
            pairs[key] = a, b
    return pairs


def choose_pair(ready, stages):
    """Check the planner's frozen choice and the strongest eligible matched depth."""
    proposed = ready.get("pair")
    selected_entry = ready.get("selected_entry")
    if proposed is None or not selected_entry:
        return None, "no_frozen_pair"
    require(ready.get("selected_method") in (METHOD_ENTRY.keys() - {"B0"})
            and METHOD_ENTRY[ready["selected_method"]] == selected_entry
            and selected_entry in ready["eligible_entries"] and ready.get("ranking"),
            "The handoff lacks the frozen two-training-seed method selection.")
    pairs = matched_stages(stages, selected_entry)
    shared = {step for seed, step in pairs if seed == 0} & {step for seed, step in pairs if seed == 1}
    ranking = ready["ranking"]
    if 2700 not in shared or ranking.get("formal_two_seed_ranking") is not True or ranking.get("optimizer_step") != 2700:
        return None, "two_training_seeds_not_verified"
    ranked = [item for item in ranking["candidates"] if item["entry"] == selected_entry]
    require(len(ranked) == 1 and ranked[0]["method"] == ready["selected_method"]
            and set(ranked[0]["eligible_seeds"]) == {0, 1} and len(ranked[0]["pairs"]) == 2,
            "The selected method lacks its two ranked 2700-step pairs.")
    require({item["seed"] for item in ranked[0]["pairs"]} == {0, 1}, "Ranking pairs must use both training seeds.")
    for item in ranked[0]["pairs"]:
        candidate, baseline = pairs[item["seed"], 2700]
        require(item["step"] == 2700 and item["candidate"] == candidate.receipt()
                and item["baseline"] == baseline.receipt()
                and abs(item["delta"] - paired_difference(baseline, candidate)) <= 1e-10,
                "The ranked 2700-step evidence differs from the audited checkpoints.")
    require(max(shared) == ready["deepest_two_seed_shared_step"],
            "The independently verified shared depth differs from the planner evidence.")
    seed = 0
    step = max(depth for candidate_seed, depth in pairs if candidate_seed == seed)
    expected = pairs[seed, step]
    require((proposed["seed"], proposed["step"]) == (seed, step),
            "The handoff does not identify the deepest primary-seed pair.")
    for role, stage in zip(ROLES, expected, strict=True):
        sealed = proposed["baseline" if role == "reference" else role]
        require(all(sealed[key] == value for key, value in stage.receipt().items()),
                "A handoff checkpoint or exploration receipt differs from the verified pair.")
    return dict(zip(ROLES, expected, strict=True)), None


def validate_sources(plan):
    panel = load_panel()
    seal = load_json(HERE / "panel-lock.json")
    require(plan["panel_sha256"] == PANEL_SHA256 == seal["panel_sha256"]
            and plan["probe_source_sha256"] == seal["probe_sha256"] == sha(PROBE),
            "The fixed validation panel or probe identity has changed.")
    source_lock = load_json(PRETRAINING / "official-baseline/baseline-lock.json")["sources"]
    for path in (EMBED, OFFICIAL):
        require(sha(path) == source_lock[str(path.relative_to(ROOT))],
                f"The locked official evaluation source has changed: {path.name}")
    require(set().union(*map(set, EXTRACTION_GROUPS)) ==
            set(load_official_panel()["datasets"]) - set(panel["datasets"]),
            "The post-confirmation GPU assignment does not cover the nine remaining datasets.")
    require(set().union(*map(set, VALIDATION_GROUPS)) == set(panel["datasets"]),
            "The validation recovery assignment does not cover the ten fixed datasets.")
    return panel


def checked_feature(folder, name, spec, stage):
    array = folder / f"{name}.npy"
    receipt = array.with_suffix(".json")
    if not (array.is_file() and receipt.is_file()):
        return None
    saved = load_json(receipt)
    identity = saved["identity"]
    require(identity["dataset"] == name and identity["data_sha256"] == spec["data_sha256"]
            and identity["checkpoint_sha256"] == stage.checkpoint_sha
            and identity["encoder_sha256"] == stage.encoder_sha
            and identity["step"] == stage.receipt()["step"]
            and identity["embedding_width"] == 512 and identity["precision"] == "float32"
            and identity["input_policy"] == "full transcript, six tracks, unpadded mean pooling"
            and file_sha(array) == saved["feature_sha256"],
            f"Feature data or provenance changed for {stage.job['id']}/{name}.")
    return saved


def stage_exploration_features(directory, output, stage, panel):
    """Reuse original feature files and identify any reclaimed matrices."""
    source = directory / "runs" / stage.job["id"] / "panel/features"
    destination = output / "features"
    destination.mkdir(parents=True, exist_ok=True)
    missing = set()
    for name, spec in panel["datasets"].items():
        expected = {row["feature_sha256"] for key, row in stage.rows.items() if key[0] == name}
        saved = checked_feature(destination, name, spec, stage)
        if saved is None:
            saved = checked_feature(source, name, spec, stage)
            if saved is None:
                missing.add(name)
                continue
            require(expected == {saved["feature_sha256"]},
                    f"Source feature differs from the original selection: {stage.job['id']}/{name}.")
            for suffix in (".npy", ".json"):
                target = source / (name + suffix)
                path = destination / target.name
                if not path.exists():
                    os.link(target, path)
            saved = checked_feature(destination, name, spec, stage)
        require(expected == {saved["feature_sha256"]},
                f"Validation feature content differs from the original selection: {stage.job['id']}/{name}.")
    return missing


def confirmation_result(path, stage, panel, plan, lock_paths):
    if not path.is_file():
        return None
    score = load_json(path)
    seeds = panel["confirmation_seeds"]
    expected = {(name, target, seed) for name, spec in panel["datasets"].items()
                for target in spec["targets"] for seed in seeds}
    rows = {(row["dataset"], row["target"], row["seed"]): row for row in score["results"]}
    identity = {"checkpoint_sha256": stage.checkpoint_sha, "panel_sha256": PANEL_SHA256,
                "probe_source_sha256": plan["probe_source_sha256"], "phase": "confirmation", "cut": "validation"}
    require(path.stat().st_mtime_ns >= max(lock.stat().st_mtime_ns for lock in lock_paths)
            and score["complete"] is True and score["seeds"] == seeds
            and not score["datasets_without_features"]
            and all(score[key] == value for key, value in identity.items())
            and score["successful_jobs"] == score["expected_jobs"] == len(score["results"]) == len(rows) == 336
            and set(rows) == expected, "Confirmation receipt violates the locked protocol.")
    for key, row in rows.items():
        spec = panel["datasets"][key[0]]
        exploration = stage.rows[(key[0], key[1], panel["exploration_seeds"][0])]
        require(all(row[field] == value for field, value in identity.items())
                and all(row[field] == spec[field] for field in ("group", "task", "data_sha256", "split"))
                and row["probe"] == score["probe"] and row["unevaluable"] is None
                and row["feature_sha256"] == exploration["feature_sha256"]
                and math.isfinite(row["score"]) and math.isfinite(row["z"]),
                f"Confirmation unit differs from the fixed protocol: {key}")
    require(math.isfinite(score["validation_z"]) and abs(score["validation_z"] - aggregate(rows)) <= 1e-10,
            "Confirmation aggregate is inconsistent.")
    return score


def locked_result(path, candidate, reference, plan):
    if not path.is_file():
        return None
    lock = load_json(path)
    require(lock["phase"] == "frozen_exploration_selection" and lock["cut"] == "validation"
            and lock["comparison_basis"] == "matched-step" and lock["panel_sha256"] == PANEL_SHA256
            and lock["probe_source_sha256"] == plan["probe_source_sha256"],
            "The selection lock has the wrong protocol.")
    for role, stage in zip(ROLES, (candidate, reference), strict=True):
        entry = lock[role]
        require(entry["checkpoint_sha256"] == stage.checkpoint_sha
                and entry["exploration_receipt_sha256"] == stage.score_sha
                and entry["step"] == stage.receipt()["step"] and entry["training_seed"] == stage.job["seed"]
                and abs(entry["validation_z"] - stage.score) <= 1e-10,
                "The selection lock is bound to different exploration evidence.")
    return lock


def paired_confirmation(path, candidate, reference, lock_paths, panel, plan):
    if not path.is_file():
        return None
    receipt = load_json(path)
    fields = ("dataset", "group", "target", "seed", "split_sha256", "data_sha256")
    require(path.stat().st_mtime_ns >= max(lock.stat().st_mtime_ns for lock in lock_paths)
            and (receipt["phase"], receipt["cut"], receipt["panel_sha256"], receipt["probe_source_sha256"], receipt["seeds"])
                == ("confirmation", "validation", PANEL_SHA256, plan["probe_source_sha256"], panel["confirmation_seeds"])
            and (receipt["candidate"], receipt["reference"]) == (candidate["checkpoint_sha256"], reference["checkpoint_sha256"])
            and len(receipt["rows"]) == 336,
            "Paired confirmation has the wrong locked weights or protocol.")
    for actual, left, right in zip(receipt["rows"], candidate["results"], reference["results"], strict=True):
        require(all(actual[key] == left[key] == right[key] for key in fields)
                and all(actual[key] == left[key] - right[key] for key in ("z", "score")),
                "Paired confirmation does not match the original validation rows.")
    require(abs(receipt["paired_difference"]["validation_z"] -
                (candidate["validation_z"] - reference["validation_z"])) <= 1e-10,
            "Paired confirmation aggregate differs from the locked scores.")
    return receipt


def official_result(folder, stage, lock, comparison, panel):
    path = folder / "official-test-summary.json"
    if not path.is_file():
        return None
    result = load_json(path)
    metrics = folder / "official-test-metrics-790.csv"
    seeds = panel["exploration_seeds"] + panel["confirmation_seeds"]
    require(result["complete"] is True and result["protocol"] == "neurips2026-camera-ready"
            and result["cut"] == "test" and result["checkpoint_sha256"] == stage.checkpoint_sha
            and result["panel_sha256"] == PANEL_SHA256 and result["official_addendum_sha256"] == OFFICIAL_ADDENDUM_SHA256
            and result["probe_source_sha256"] == sha(OFFICIAL) and result["confirmation_sha256"] == sha(comparison)
            and result["selection_sha256"] == sha(lock) and result["seeds"] == seeds
            and result["datasets"] == 19 and result["metrics"] == 790
            and result["published_model_count"] == 76 and 1 <= result["offline_inserted_rank"] <= 77
            and math.isfinite(result["score"]) and result["metrics_sha256"] == sha(metrics),
            "The official result does not match the locked model, receipts, or leaderboard.")
    expected = {(name, target, seed, spec["split"], spec["task"])
                for name, spec in panel["datasets"].items() for target in spec["targets"] for seed in seeds}
    seen = set()
    with metrics.open(newline="") as handle:
        for row in csv.DictReader(handle):
            key = row["dataset"], row["target"], int(row["seed"]), row["split"], row["task"]
            metric, empty = ("test_r", "test_auprc") if row["task"] == "regression" else ("test_auprc", "test_r")
            value = float(row[metric])
            require(key in expected and key not in seen and row[empty] == "" and math.isfinite(value),
                    "The official metric table contains an invalid or duplicate result.")
            seen.add(key)
    require(seen == expected, "The official table lacks some of the 790 required results.")
    return result


class Closeout:
    def __init__(self, args, lease, deadline):
        self.args = args
        self.lease = lease
        self.deadline = deadline
        self.state_path = args.output / "state.json"
        self.state = load_json(self.state_path) if self.state_path.is_file() else {
            "started_at_utc": utc(), "operations": {},
        }
        self.stopping = False
        self.public = {"schema_version": 1, "panel_sha256": PANEL_SHA256,
                       "status": "waiting_for_signal", "rows": []}
        self.environment = {**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
                            "MKL_NUM_THREADS": "1", "CUDA_VISIBLE_DEVICES": ""}

    def record(self, status, **details):
        self.state.update(status=status, updated_at_utc=utc(),
                          pid=os.getpid(), pid_identity=process_identity(os.getpid()), **details)
        atomic_json(self.state_path, self.state)

    def check_clock(self):
        if self.stopping:
            raise CloseoutInterrupted("Stop requested.")
        if time() >= self.deadline:
            raise CloseoutTimeout("The 72-hour research deadline has been reached.")

    def wait(self):
        self.check_clock()
        sleep(min(POLL_SECONDS, max(0, self.deadline - time())))

    def check_plan(self):
        _, digest, _, ready_digest = read_handoff(self.args)
        require(digest == self.state["plan_sha256"] and ready_digest == self.state["signal_sha256"],
                "The frozen planner handoff changed during closeout.")

    def call(self, name, commands, result, timeout, gpu=False):
        operation = self.state["operations"].setdefault(name, {"attempts": []})
        if previous := result():
            if operation.get("status") != "complete":
                operation.update(status="complete", resumed_from_receipt=True)
                self.record(name)
            return previous
        tries = operation["attempts"]
        if tries and tries[-1]["status"] == "running":
            tries[-1].update(status="interrupted", detected_at_utc=utc())
        while len(tries) < MAX_ATTEMPTS:
            self.check_clock()
            self.check_plan()
            if gpu:
                require(not self.args.release.exists(), "The finalizer already returned the GPU lease.")
                while not gpu_idle():
                    self.record("waiting_for_idle_gpus", next_operation=name)
                    self.wait()
                    self.check_plan()
            started = monotonic()
            attempt = {"status": "running", "started_at_utc": utc(), "processes": []}
            tries.append(attempt)
            operation["status"] = "running"
            self.record(name)
            processes = []
            env = dict(self.environment)
            if gpu:
                env.update(CUDA_VISIBLE_DEVICES="0,1", PYTHONPATH=str(WORK / "mrnabench-eval/deps"))
            failure = None
            try:
                for index, command in enumerate(commands):
                    log_path = self.args.output / "logs" / f"{name}-{len(tries)}-{index}.log"
                    with log_path.open("a") as log:
                        child = subprocess.Popen([str(part) for part in command], cwd=ROOT, env=env,
                                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                                                 pass_fds=(self.lease,))
                    processes.append(child)
                    attempt["processes"].append({"pid": child.pid, "identity": process_identity(child.pid)})
                    self.record(name)
                while True:
                    self.check_clock()
                    self.check_plan()
                    exits = [child.poll() for child in processes]
                    if any(code is not None and code != 0 for code in exits):
                        failure = f"Child exit codes {exits}."
                        break
                    if all(code == 0 for code in exits):
                        break
                    if monotonic() - started >= timeout:
                        failure = f"The operation exceeded its {timeout}-second attempt budget."
                        break
                    self.wait()
            except (CloseoutInterrupted, CloseoutTimeout, ValueError) as error:
                attempt.update(status="interrupted", reason=str(error))
                operation["status"] = "interrupted"
                raise
            except OSError as error:
                failure = str(error)
            finally:
                for child in processes:
                    send_process_group(child, signal.SIGTERM)
                for child in processes:
                    try:
                        child.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        send_process_group(child, signal.SIGKILL)
                        child.wait(timeout=10)
                attempt.update(wall_seconds=monotonic() - started, finished_at_utc=utc(),
                               exit_codes=[child.returncode for child in processes])
                self.record(name)
            if failure is None:
                completed = result()
                if completed:
                    attempt["status"] = operation["status"] = "complete"
                    self.record(name)
                    return completed
                failure = "The command did not leave a complete verified receipt."
            attempt.update(status="failed", reason=failure)
            operation["status"] = "failed"
            self.record(name)
        raise RuntimeError(f"{name} exhausted its {MAX_ATTEMPTS} attempts.")


def send_process_group(child, sig):
    if child.poll() is None:
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            pass


def feature_bundle(folder, stage, panel):
    result = {}
    for name, spec in panel["datasets"].items():
        saved = checked_feature(folder / "features", name, spec, stage)
        if saved is None:
            return None
        result[name] = {key: saved[key] for key in ("rows", "seconds", "feature_sha256")}
    return result


def embedding_commands(stage, folder, groups, pending, official=False):
    commands = []
    for gpu, group in enumerate(groups):
        names = [name for name in group if name in pending]
        if names:
            commands.append([TRAIN_PYTHON, "-B", EMBED, stage.checkpoint, folder / "features", "--trusted-run",
                             *(["--official"] if official else []), "--device", f"cuda:{gpu}", "--datasets", *names])
    return commands


def release_gpus(worker, ready, pair, locks, comparisons, bundle):
    path = worker.args.release
    identity = {
        "schema_version": 1, "status": "gpu_released_for_replication", "plan_sha256": ready["plan_sha256"],
        "handshake_sha256": worker.state["signal_sha256"], "selection_sha256": sha(locks["candidate"]),
        "reference_selection_sha256": sha(locks["reference"]),
        "confirmation_sha256": {role: sha(path) for role, path in comparisons.items()},
        "selected_method": ready["selected_method"], "selected_entry": ready["selected_entry"],
        "seed": ready["pair"]["seed"], "step": ready["pair"]["step"],
        "checkpoint_sha256": {role: stage.checkpoint_sha for role, stage in pair.items()},
        "feature_bundle_sha256": sha(bundle),
        "remaining_stages": ["official_cpu_candidate", "official_cpu_reference", "publish_local_report"],
    }
    if path.exists():
        saved = load_json(path)
        require(all(saved[k] == v for k, v in identity.items()), "The GPU release does not match the locked pair.")
        return saved
    while not gpu_idle():
        worker.record("waiting_to_release_gpus")
        worker.wait()
        worker.check_plan()
    worker.check_clock()
    worker.check_plan()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.part")
    receipt = {**identity, "released_at_utc": utc(), "finalizer_pid": os.getpid()}
    try:
        atomic_json(temporary, receipt)
        os.link(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    worker.record("gpu_released_for_replication", release_sha256=sha(path))
    return receipt


def public_row(stage, phase, units, score, role=None, **fields):
    return {"job": stage.job["id"], "training_seed": stage.job["seed"], "step": stage.receipt()["step"],
            "phase": phase, "role": role, "units": units, "score": score,
            "checkpoint_sha256": stage.checkpoint_sha, **fields}


def publish(worker, status, render=False):
    operations = worker.state["operations"]
    timing = {name: {"attempts": len(op["attempts"]), "status": op.get("status"),
                    "observed_wall_seconds": sum(times) if (times := [a["wall_seconds"] for a in op["attempts"]
                                                                      if "wall_seconds" in a]) else None}
              for name, op in operations.items()}
    report = {**worker.public, "status": status, "updated_at_utc": utc(), "operations": timing}
    report["waiting_and_audit"] = {key: worker.state.get(key) for key in
                                   ("started_at_utc", "handoff_observed_at_utc", "queue_drained_at_utc",
                                    "exploration_audit_wall_seconds")}
    try:
        encoded(report)
    except ValueError:
        if "reason" in report:
            report["reason"] = "details_available_in_local_closeout_state"
        encoded(report)
    out = worker.args.output / "report"
    out.mkdir(exist_ok=True)
    path = out / "closeout.json"
    atomic_json(path, report)
    fields = ("job", "phase", "role", "training_seed", "step", "units", "score", "offline_rank",
              "rank_pool", "checkpoint_sha256", "receipt_sha256")

    def export_csv(handle):
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["rows"])

    write_temporary(out / "closeout.csv", export_csv)
    if render and report["rows"]:
        subprocess.run([str(HERE / ".plot-env/bin/python"), "-B", str(Path(__file__)), "--render-report", str(path)],
                       env={**worker.environment, "MPLCONFIGDIR": str(HERE / ".plot-cache")}, check=True, timeout=45)


def run_closeout(worker, plan, ready, state, panel):
    directory = worker.args.plan.parent
    out = worker.args.output
    started = monotonic()
    stages, rejected = audit_exploration(directory, plan, panel, state, worker.check_clock)
    pair, reason = choose_pair(ready, stages)
    worker.state["exploration_audit_wall_seconds"] = monotonic() - started
    worker.record("exploration_audited", rejected_evidence=rejected)
    worker.public.update(plan_sha256=ready["plan_sha256"], probe_sha256=plan["probe_source_sha256"],
                         handoff_at_utc=ready["ready_at_utc"], deadline_utc=ready["deadline_utc"],
                         committed_jobs=len(ready["committed_job_ids"]),
                         completed_jobs=sum(state["jobs"].get(name, {}).get("status") == "complete"
                                            for name in ready["committed_job_ids"]),
                         audited_exploration_checkpoints=len(stages), rejected_evidence_jobs=sorted(rejected),
                         deepest_two_seed_shared_step=ready.get("deepest_two_seed_shared_step"))
    if pair is None:
        worker.public["rows"] = [public_row(stage, "exploration", 144, stage.score, receipt_sha256=stage.score_sha)
                                 for stage in stages.values()]
        worker.public["reason"] = reason
        return "exploration_only"

    candidate, reference = pair.values()
    worker.public.update(selected_method=ready["selected_method"], selected_seed=ready["pair"]["seed"],
                         selected_step=ready["pair"]["step"],
                         exploration_delta_z=paired_difference(reference, candidate))
    folders = {role: out / role for role in ROLES}
    locks = {"candidate": out / "selection-lock.json", "reference": out / "reference-lock.json"}
    comparisons = {role: out / f"{role}-confirmation.json" for role in ROLES}
    for role, stage in pair.items():
        worker.public["rows"].append(public_row(stage, "exploration", 144, stage.score, role,
                                                receipt_sha256=stage.score_sha))
        other = reference if role == "candidate" else candidate
        command = [TRAIN_PYTHON, "-B", LOCK, locks[role],
                   "--candidate-scores", directory / "runs" / stage.job["id"] / "panel/scores-exploration.json",
                   "--candidate-checkpoint", stage.checkpoint,
                   "--reference-scores", directory / "runs" / other.job["id"] / "panel/scores-exploration.json",
                   "--reference-checkpoint", other.checkpoint]
        worker.call(f"lock_{role}", [command], lambda: locked_result(locks[role], stage, other, plan), 120)

    confirmed = {}
    lock_paths = list(locks.values())
    for role, stage in pair.items():
        missing = stage_exploration_features(directory, folders[role], stage, panel)
        if missing:
            commands = embedding_commands(stage, folders[role], VALIDATION_GROUPS, missing)
            worker.call(f"restore_validation_gpu_{role}", commands,
                        lambda: not stage_exploration_features(directory, folders[role], stage, panel), 900, gpu=True)
        path = folders[role] / "scores-confirmation.json"
        command = [CV_PYTHON, "-B", PROBE, "score", folders[role], "--phase", "confirmation"]
        score = worker.call(f"confirm_{role}", [command],
                            lambda: confirmation_result(path, stage, panel, plan, lock_paths), 1800)
        confirmed[role] = score
        worker.public["rows"].append(public_row(stage, "confirmation", 336, score["validation_z"], role,
                                                receipt_sha256=sha(path)))
        publish(worker, "confirmation_in_progress")

    for role, left in confirmed.items():
        other = "reference" if role == "candidate" else "candidate"
        command = [CV_PYTHON, "-B", PROBE, "compare", folders[role] / "scores-confirmation.json",
                   folders[other] / "scores-confirmation.json", comparisons[role]]
        comparison = worker.call(f"compare_{role}", [command], lambda: paired_confirmation(
            comparisons[role], left, confirmed[other], lock_paths, panel, plan), 120)
        if role == "candidate":
            worker.public["confirmation_delta_z"] = comparison["paired_difference"]["validation_z"]
            worker.public["confirmation_seed_wins"] = comparison["paired_seed_wins"]
    publish(worker, "confirmed")

    official_panel = load_official_panel()
    bundles = {}
    for role, stage in pair.items():
        pending = set(official_panel["datasets"]) - set(panel["datasets"])
        commands = embedding_commands(stage, folders[role], EXTRACTION_GROUPS, pending, official=True)
        bundles[role] = worker.call(f"official_gpu_{role}", commands,
                                    lambda: feature_bundle(folders[role], stage, official_panel), 1800, gpu=True)

    bundle = out / "feature-bundle.json"
    if bundle.is_file():
        require(load_json(bundle) == bundles, "Previously locked official features have changed.")
    else:
        require(not worker.args.release.is_file(), "The GPU release has no feature-bundle receipt.")
        atomic_json(bundle, bundles)
    release = release_gpus(worker, ready, pair, locks, comparisons, bundle)
    worker.public["gpu_released_at_utc"] = release["released_at_utc"]
    worker.public["selection_sha256"] = release["selection_sha256"]
    publish(worker, "official_tests_in_progress")

    for role, stage in pair.items():
        command = [CV_PYTHON, "-B", OFFICIAL, folders[role], "--selected", comparisons[role],
                   "--selection-lock", locks[role], "--workers", str(worker.args.official_workers)]
        result = worker.call(f"official_cpu_{role}", [command], lambda: official_result(
            folders[role], stage, locks[role], comparisons[role], official_panel), 10800)
        worker.public["rows"].append(public_row(stage, "official_test", 790, result["score"], role,
                                                offline_rank=result["offline_inserted_rank"], rank_pool=77,
                                                receipt_sha256=sha(folders[role] / "official-test-summary.json")))
        publish(worker, "official_tests_in_progress")
    official = [row["score"] for row in worker.public["rows"] if row["phase"] == "official_test"]
    worker.public["official_test_delta_z"] = official[0] - official[1]
    return "complete"


def await_handoff(worker):
    args = worker.args
    while True:
        worker.check_clock()
        plan, digest, ready, signal_digest = read_handoff(args)
        if ready is None:
            worker.record("waiting_for_signal")
            worker.wait()
            continue
        for key, value in (("plan_sha256", digest), ("signal_sha256", signal_digest)):
            require(worker.state.get(key, value) == value, "The previously observed planner handoff changed.")
        worker.state.setdefault("handoff_observed_at_utc", utc())
        worker.state.update(plan_sha256=digest, signal_sha256=signal_digest)
        released = args.release.is_file()
        state, outstanding = queue_evidence(args.state, ready, released)
        if state is None:
            worker.record("draining_committed_queue", outstanding_jobs=outstanding)
        elif not released and ready.get("pair") is not None and not gpu_idle():
            worker.record("waiting_for_idle_gpus", outstanding_jobs=[])
        else:
            snapshot = args.output / "committed-plan.json"
            if not snapshot.is_file():
                original = args.plan.read_text()
                require(hashlib.sha256(original.encode()).hexdigest() == digest,
                        "The original frozen queue changed before snapshotting.")
                write_temporary(snapshot, lambda handle: handle.write(original))
            require(sha(snapshot) == digest, "The frozen queue snapshot was modified.")
            worker.state.setdefault("queue_drained_at_utc", utc())
            worker.record("queue_drained", outstanding_jobs=[])
            return plan, ready, state
        worker.wait()


def render_report(path):
    from plot_performance import plt

    data = load_json(path)
    rows = data["rows"]
    groups = defaultdict(list)
    for row in rows:
        groups[row["phase"]].append(row)
    if not groups:
        return
    phases = [(phase, label) for phase, label in (("exploration", "Exploration validation z"),
              ("confirmation", "Confirmation validation z"), ("official_test", "Official test score"))
              if phase in groups]
    fig, axes = plt.subplots(1, len(phases), squeeze=False, figsize=(4.6 * len(phases), 3.8))
    for ax, (phase, label) in zip(axes[0], phases, strict=True):
        points = groups[phase]
        if all(row["role"] is not None for row in points):
            labels = ["Candidate" if row["role"] == "candidate" else "Matched B0" for row in points]
            positions = list(range(len(points)))
            for position, row in zip(positions, points, strict=True):
                color = "#06766e" if row["role"] == "candidate" else "#304561"
                ax.scatter(position, row["score"], color=color, zorder=3)
                if phase == "official_test":
                    ax.annotate(f'{row["offline_rank"]}/77', (position, row["score"]), xytext=(0, 8),
                                textcoords="offset points", ha="center", fontsize=9)
            ax.set_xticks(positions, labels)
            ax.set_xlim(-.4, max(.4, len(points) - .6))
        else:
            for row in points:
                ax.scatter(row["step"], row["score"], s=18, alpha=.55, color="#304561")
            ax.set_xlabel("Optimizer steps")
        ax.margins(y=.35)
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#dce4ed", linewidth=.7)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    output = path.with_suffix(".svg")
    write_temporary(output, lambda handle: fig.savefig(handle, format="svg", metadata={"Date": None}))
    plt.close(fig)


def dry_run(args):
    plan, digest, ready, signal_digest = read_handoff(args)
    panel = validate_sources(plan)
    response = {"status": "waiting_for_signal", "deadline_utc": plan["deadline_utc"],
                "committed_jobs": len(plan["jobs"]), "plan_sha256": digest,
                "validation_datasets": len(panel["datasets"]), "additional_official_datasets": 9}
    if ready is not None:
        state, outstanding = queue_evidence(args.state, ready, args.release.is_file())
        response.update(status="waiting_for_queue", signal_sha256=signal_digest, outstanding_jobs=outstanding)
        if state is not None:
            stages, rejected = audit_exploration(args.plan.parent, plan, panel, state)
            pair, reason = choose_pair(ready, stages)
            response.update(status="eligible" if pair else "exploration_only", reason=reason,
                            rejected_evidence_jobs=sorted(rejected),
                            pair={role: stage.receipt() for role, stage in pair.items()} if pair else None)
    print(json.dumps(response, indent=2, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, default=PRETRAINING / "trials.json")
    parser.add_argument("--state", type=Path)
    parser.add_argument("--signal", type=Path)
    parser.add_argument("--release", type=Path)
    parser.add_argument("--output", type=Path, default=HERE / "finalization")
    parser.add_argument("--official-workers", type=int, default=20)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--render-report", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.render_report:
        render_report(args.render_report)
        return
    args.plan = args.plan.resolve()
    args.state = args.state or args.plan.with_suffix(".state.json")
    args.release = args.release or args.plan.parent / "gpu-released-for-replication.json"
    args.output = args.output.resolve()
    if args.official_workers < 1:
        parser.error("--official-workers must be positive")
    if args.dry_run:
        dry_run(args)
        return

    deadline = timestamp(load_json(args.plan)["deadline_utc"])
    (args.output / "logs").mkdir(parents=True, exist_ok=True)
    with (args.output / "finalizer.lock").open("a") as lock:
        while True:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time() >= deadline:
                    return
                sleep(min(POLL_SECONDS, max(0, deadline - time())))
        worker = Closeout(args, lock.fileno(), deadline)
        if worker.state.get("status") in TERMINAL_CLOSEOUT:
            return

        def stopping(_number, _stack):
            worker.stopping = True

        signal.signal(signal.SIGTERM, stopping)
        signal.signal(signal.SIGINT, stopping)
        try:
            plan, ready, state = await_handoff(worker)
            panel = validate_sources(plan)
            terminal = run_closeout(worker, plan, ready, state, panel)
        except CloseoutInterrupted:
            worker.record("paused")
            return
        except CloseoutTimeout as error:
            terminal = "deadline_reached"
            worker.public["reason"] = "research_deadline_reached"
            worker.record("stopping_at_deadline", error=str(error))
        except (OSError, ValueError, KeyError, RuntimeError, subprocess.SubprocessError) as error:
            last = worker.state.get("status", "unknown")
            terminal = "validation_incomplete" if last.startswith(("confirm_", "compare_")) else "failed"
            worker.public["reason"] = last
            worker.record("recording_failure", failed_operation=last, error=str(error))
        publish(worker, terminal, render=True)
        worker.record(terminal)
        print(json.dumps({"status": terminal, "output": str(args.output / "report")}), flush=True)


if __name__ == "__main__":
    main()

