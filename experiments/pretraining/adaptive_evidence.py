"""Verify the exploration evidence eligible for Orthrus adaptive scheduling."""

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
import json
import math
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[2]
PANEL = HERE / "evaluation" / "panel.json"
PROBE = HERE / "evaluation" / "validation_probe.py"
METHOD_ENTRY = {"B0": "train.py", "A": "differentiable_gather.py",
                "B": "single_logsumexp.py", "D": "sync_projector_bn.py", "E": "padding_rebatch.py",
                "F": "joint_lse_stop.py", "G": "momentum_queue_g.py"}
METHOD_LOSS = {
    "B0": "upstream_dcl", "A": "dcl_differentiable_gather",
    "B": "dcl_differentiable_gather_single_logsumexp", "D": "upstream_dcl", "E": "upstream_dcl",
    "F": "dcl_stop_key_single_logsumexp", "G": "momentum_queue_dcl",
}
METHOD_STEM = {"B0": "baseline", "A": "gather", "B": "joint-lse", "D": "syncbn", "E": "padding",
               "F": "joint-lse-stop", "G": "momentum-queue"}
F_LOSS = {"type": METHOD_LOSS["F"], "temperature": 0.1, "ortho_weight": 0.8}
F_PROTOCOL_SHA = "4ebabb44c3937a3efc2f50938fecc01df96ce71bc2b36b688fdbc8efae6c1b64"
FURTHER_ENTRY = {"B0": "further_train.py", "A": "further_train_a.py", "B": "further_train_b.py"}
FURTHER_SEED = 20261213
PARENT20K_SHA = "d191b0c1b05c0d860da83a6a1c9b631188d08196a45c72180ffaf7b58fa9f5e3"
PARENT20K_ENCODER = "7f92b8e627cf66554b23ac9c859ef474cd9dbcebb510fb06e8201ac4870269ff"
PARENT20K_HEAD = "34f3a01030910d8c2ac0f49b61b444424887a7b6ec87a64a1c81c97327a8c265"
PAIRING_FIELDS = ("group", "task", "split", "data_sha256", "split_sha256", "n_train", "n_validation",
                  "reference_validation_mean", "reference_validation_std", "reference_validation_models")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_bytes())


def json_receipt(path):
    raw = path.read_bytes()
    return json.loads(raw), sha256(raw).hexdigest()


def file_token(path):
    info = path.stat()
    return info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@lru_cache(maxsize=512)
def _file_sha(path, token):
    with path.open("rb") as handle:
        digest = sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    require(file_token(path) == token, f"File changed while hashing: {path}")
    return digest.hexdigest()


def file_sha(path):
    return _file_sha(path, file_token(path))


def is_sha(text):
    return isinstance(text, str) and len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@lru_cache(maxsize=256)
def _checkpoint_receipt(path, token):
    import torch

    torch.set_num_threads(1)
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    encoder = sha256()
    parameters = [(name.removeprefix("model."), parameter) for name, parameter in ckpt["state_dict"].items()
                  if name.startswith("model.")]
    require(bool(parameters), f"No encoder in {path}")
    for name, tensor in parameters:
        encoder.update(name.encode() + b"\0")
        encoder.update(tensor.detach().contiguous().numpy().tobytes())
    require(file_token(path) == token, f"Checkpoint changed while reading: {path}")
    proof = {
        "step": ckpt["global_step"], "progress_step": ckpt["progress"]["step"],
        "scheduler_step": ckpt["scheduler"]["last_epoch"], "encoder_sha256": encoder.hexdigest(),
        "metadata": ckpt["metadata"], "optimizer_entries": len(ckpt["optimizer"]["state"]),
        "rank_rng_count": len(ckpt["rng"]), "progress": ckpt["progress"],
    }
    if ckpt["metadata"].get("phase") == "scratch_padding_rebatch":
        from padding_window import complete_source

        expected = complete_source(ckpt["source_windows"], ckpt["global_step"])
        chains = ckpt["rank_batch_chain_sha256"]
        require(expected == ckpt["progress"]["complete_source"] and len(chains) == 2 and all(map(is_sha, chains))
                and chains == ckpt["progress"]["rank_batch_chain_sha256"],
                f"Invalid E window or rank-source evidence in {path}.")
        proof["complete_source"] = expected
        proof["rank_batch_chain_sha256"] = chains
    if ckpt["metadata"].get("method") == "G":
        from g_evidence import g_checkpoint

        proof["g"] = g_checkpoint(ckpt, proof["encoder_sha256"])
    require(file_token(path) == token, f"Checkpoint changed while auditing: {path}")
    return proof


def checkpoint_receipt(path):
    return _checkpoint_receipt(path, file_token(path))


def stage_id(method, seed, step):
    stem = f"{METHOD_STEM[method]}-scratch-s{seed}-v1"
    return stem if step == 900 else f"{stem}-to-{step}"


def restore_step(job, plan):
    return job.get("target_steps", plan["match_step"])


def make_job(method, seed, step):
    job = {"id": stage_id(method, seed, step), "entry": METHOD_ENTRY[method], "seed": seed}
    if step > 900:
        before = 19_800 if step == 20_000 else step - 900
        job.update(parent=stage_id(method, seed, before), parent_step=before, target_steps=step)
    return job


def validate_replication_suffix(original, plan, method):
    """Verify frozen-plan identity and the canonical shape of every appended pair."""
    prefix = original["jobs"]
    require(plan["jobs"][:len(prefix)] == prefix
            and {key: value for key, value in plan.items() if key != "jobs"}
            == {key: value for key, value in original.items() if key != "jobs"},
            "Post-lock replication changed the frozen prefix or plan settings.")
    suffix = plan["jobs"][len(prefix):]
    if not suffix:
        return suffix
    require(method in METHOD_ENTRY and method != "B0" and original["match_step"] == 900,
            "Post-lock replication requires a locked method and the registered first stage.")
    grid = range(900, 19_801, 900)
    seen = {job["id"]: job for job in prefix}
    require(len(seen) == len(prefix), "The frozen plan repeats a job ID.")
    decisions = {job.get("adaptive_decision_sha256") for job in prefix}
    previous_seed = 1
    for decision, entries in groupby(suffix, key=lambda job: job.get("adaptive_decision_sha256")):
        require(is_sha(decision) and decision not in decisions, "Invalid or repeated post-lock decision SHA.")
        decisions.add(decision)
        group = list(entries)
        seed, step = group[0].get("seed"), restore_step(group[0], original)
        require(type(seed) is int and previous_seed <= seed <= 2 and type(step) is int
                and (step in grid or step == 20_000) and (seed != 1 or step >= 3600),
                "Post-lock replication uses an invalid seed, order or optimizer step.")
        previous_seed = seed
        if seed == 2 and step == 900 and not any(stage_id(arm, 2, 900) in seen for arm in ("B0", method)):
            require(all(stage_id(arm, prior_seed, 20_000) in seen
                        for arm in ("B0", method) for prior_seed in (0, 1)),
                    "A fresh seed 2 requires both primary 20k pair definitions.")
        expected = []
        for arm in ("B0", method):
            expected_job = make_job(arm, seed, step)
            existing = seen.get(expected_job["id"])
            if existing is None:
                expected.append(expected_job)
            else:
                require(all(existing.get(key) == value for key, value in expected_job.items()),
                        "The reused replication arm differs from the fixed stage.")
            if step > 900:
                before = make_job(arm, seed, expected_job["parent_step"])
                parent = seen.get(before["id"], {})
                require(all(parent.get(key) == value for key, value in before.items()),
                        "Post-lock replication skipped or changed a paired parent.")
        require(len(group) == len(expected) and [job["id"] for job in group] == [job["id"] for job in expected],
                "Append exactly the missing arms of one pair, with B0 first.")
        for job, definition in zip(group, expected, strict=True):
            required = {**definition, "post_lock_replication": True, "adaptive_decision_sha256": decision}
            if step > 900:
                parent_sha = job.get("post_lock_parent_checkpoint_sha256")
                require(is_sha(parent_sha), "Post-lock continuation has no valid parent checkpoint SHA.")
                required["post_lock_parent_checkpoint_sha256"] = parent_sha
            require(job == required and job["post_lock_replication"] is True
                    and type(job["seed"]) is int and (step == 900 or type(job["parent_step"]) is int),
                    "The post-lock job is not the exact canonical replication definition.")
            seen[job["id"]] = job
    return suffix

def aggregate(rows):
    datasets = defaultdict(list)
    for (dataset, _, seed), row in rows.items():
        datasets[seed, row["group"], dataset].append(row["z"])
    groups = defaultdict(list)
    for (seed, source, _), values in datasets.items():
        groups[seed, source].append(fmean(values))
    seeds = defaultdict(list)
    for (seed, _), values in groups.items():
        seeds[seed].append(fmean(values))
    return fmean(fmean(values) for values in seeds.values())


def audited_score(plan, panel, score, checkpoint_sha):
    seeds = panel["exploration_seeds"]
    require(score["complete"] is True and score["phase"] == "exploration" and score["cut"] == "validation",
            "Score is not a complete exploration validation receipt.")
    require(score["panel_sha256"] == plan["panel_sha256"] and score["probe_source_sha256"] == plan["probe_source_sha256"],
            "Panel or probe identity differs from the plan.")
    require(score["checkpoint_sha256"] == checkpoint_sha and score["seeds"] == seeds and not score["datasets_without_features"],
            "Score has the wrong checkpoint, split seeds, or feature coverage.")
    expected = {(dataset, target, seed) for dataset, spec in panel["datasets"].items()
                for target in spec["targets"] for seed in seeds}
    rows = {(row["dataset"], row["target"], row["seed"]): row for row in score["results"]}
    require(set(rows) == expected and len(score["results"]) == len(rows) == 144
            and score["successful_jobs"] == score["expected_jobs"] == plan["evaluation_jobs"] == 144,
            "Expected 144 distinct exploration results.")
    for key, row in rows.items():
        spec = panel["datasets"][key[0]]
        require(all(row[field] == spec[field] for field in ("task", "group", "split", "data_sha256"))
                and row["checkpoint_sha256"] == checkpoint_sha and row["cut"] == "validation"
                and row["phase"] == score["phase"] and row["probe"] == score["probe"]
                and row["panel_sha256"] == score["panel_sha256"] and row["probe_source_sha256"] == score["probe_source_sha256"]
                and is_sha(row["split_sha256"]) and is_sha(row["feature_sha256"])
                and row["n_train"] > 0 and row["n_validation"] > 0 and row["unevaluable"] is None,
                f"Result identity or coverage differs for {key}.")
        raw, mean, std, z = (row[field] for field in ("score", "reference_validation_mean", "reference_validation_std", "z"))
        require(all(map(finite, (raw, mean, std, z))) and std > 0, f"Nonfinite validation values for {key}.")
        standard = math.atanh(raw) if spec["task"] == "regression" else raw
        require(abs((standard - mean) / std - z) <= 1e-10, f"Standardized validation score differs for {key}.")
    value = aggregate(rows)
    require(finite(score["validation_z"]) and abs(score["validation_z"] - value) <= 1e-10,
            "Run validation aggregate differs from the fixed weighting rule.")
    return value, rows


@dataclass
class Stage:
    job: dict
    manifest: dict
    rows: dict
    score: float
    score_sha: str
    checkpoint: Path
    checkpoint_sha: str
    encoder_sha: str
    stage_seconds: float | None
    pairs: int
    nucleotides: int
    ortho_pairs: int | None = None
    padded_nt: int | None = None
    train_seconds: float | None = None
    matched: bool = True
    actual_step: int | None = None

    def receipt(self):
        return {
            "job": self.job["id"], "seed": self.job["seed"], "step": self.actual_step or self.job.get("target_steps", 900),
            "validation_z": self.score, "score_sha256": self.score_sha, "checkpoint": str(self.checkpoint),
            "checkpoint_sha256": self.checkpoint_sha, "encoder_sha256": self.encoder_sha,
            "step_wall_seconds": self.stage_seconds, "pairs_in_stage": self.pairs,
            "nucleotides_in_stage": self.nucleotides,
        }


def audit_stage(directory, plan, panel, job, state, previous, *, allow_nonmatching=False):
    method = next((name for name, entry in METHOD_ENTRY.items() if entry == job.get("entry")), None)
    if "e_walltime_protocol_sha256" in job:
        from e_walltime import history, protocol_pin

        require(method == "E" and any(job["id"] in row["jobs"] for row in history(plan)),
                "E wall-time stage is missing its frozen appointment.")
        protocol_pin(directory)
    require(method is not None and state.get("status") == "complete" and state.get("definition") == job,
            "Stage is not an accepted scratch training result.")
    stage = directory / "runs" / job["id"]
    summary = read_json(stage / "summary.json")
    manifest = read_json(stage / "run.json")
    panel_input = read_json(stage / "panel-input.json")
    smoke = read_json(stage / "panel" / "smoke" / "smoke.json")
    score_path = stage / "panel" / "scores-exploration.json"
    score, score_sha = json_receipt(score_path)
    matched = panel_input["match_step_available"] is True
    expected_step = restore_step(job, plan) if matched else summary["step"]
    require(matched or allow_nonmatching, "Selection did not evaluate the exact checkpoint for this job.")
    checkpoint = Path(panel_input["checkpoint"]).resolve()
    allowed = {stage.resolve() / f"step-{expected_step:05d}.ckpt", stage.resolve() / "final.ckpt"}
    require(checkpoint in allowed and panel_input["step"] == expected_step
            and (matched or checkpoint.name == "final.ckpt")
            and Path(state["score_path"]).resolve() == score_path.resolve(),
            "Selection did not evaluate the exact checkpoint for this job.")
    if checkpoint.name == "final.ckpt":
        require(summary["step"] == expected_step, "The final checkpoint cannot substitute a mismatched step.")
    checkpoint_sha = file_sha(checkpoint)
    receipt = checkpoint_receipt(checkpoint)
    require(checkpoint_sha == score["checkpoint_sha256"] == panel_input["checkpoint_sha256"] == smoke["checkpoint_sha256"]
            and receipt["step"] == receipt["progress_step"] == receipt["scheduler_step"] == expected_step
            and smoke["step"] == expected_step and smoke["complete"] is True and smoke["cut"] == "validation"
            and receipt["encoder_sha256"] == smoke["encoder_sha256"]
            and smoke["panel_sha256"] == panel_input["panel_sha256"] == plan["panel_sha256"]
            and panel_input["probe_source_sha256"] == plan["probe_source_sha256"],
            "Checkpoint, optimizer step, encoder, or validation inputs do not agree.")
    require(receipt["optimizer_entries"] > 0 and receipt["rank_rng_count"] == 2
            and summary["status"] == "finished" and summary["encoder"]["changed_elements"] > 0
            and summary["per_rank_final_encoder_sha256"] == [summary["encoder"]["sha256"]] * 2
            and summary["initial_encoder_sha256"] == manifest["initial_encoder_sha256"]
            and all(manifest[key] == value for key, value in receipt["metadata"].items()),
            "Model, run manifest, or distributed training evidence is incomplete.")
    require(manifest["initialization"] == {"type": "from_scratch", "seed": job["seed"]}
            and manifest["world_size"] == 2 and manifest["loss"]["type"] == METHOD_LOSS[method]
            and manifest["target_steps"] == job.get("target_steps", plan["target_steps"])
            and manifest["data"]["algorithm"] == "pair-stream-v1"
            and manifest["scheduler"]["warmup_steps"] == 2000 and manifest["scheduler"]["cosine_steps"] == 18_000,
            "Run seed, objective, batch stream, or scheduler differs from its paired protocol.")
    if method == "F":
        require(manifest["loss"] == F_LOSS, "F uses a different registered objective or weighting.")
    if method == "G":
        from g_evidence import audit_g_stage, verify_g_admission

        verify_g_admission(directory, plan, previous[stage_id("B0", 0, 900)])
        parent = previous.get(job.get("parent"))
        audit_g_stage(directory, stage, job, manifest, summary, receipt, parent)
    require((manifest.get("projection_normalization", {}).get("type") == "SyncBatchNorm") == (method == "D"),
            "Projection normalization is inconsistent with the named method.")
    progress = receipt["progress"]
    if method == "E":
        from padding_window import LAYOUT

        require(manifest.get("phase") == "scratch_padding_rebatch" and manifest.get("batch_reordering") == LAYOUT,
                "E did not run with the fixed nine-batch layout.")
        if matched:
            source = receipt["complete_source"]
            require((source["pairs"], source["effective_nt"], source["ortho"])
                    == (progress["pairs"], progress["nt"], progress["ortho"]),
                    "E matched-stage counters differ from the canonical B0 source windows.")
    else:
        require("batch_reordering" not in manifest, "A control unexpectedly used reordered batches.")
    seconds, train_seconds = progress.get("elapsed_seconds"), progress.get("train_seconds")
    if job.get("parent"):
        parent = previous.get(job["parent"])
        lineage = manifest["continuation"]
        observed = summary["continuation"]
        require(parent is not None and parent.job["entry"] == job["entry"] and parent.job["seed"] == job["seed"]
                and restore_step(parent.job, plan) == job["parent_step"] == lineage["start_step"] == observed["start_step"]
                and Path(lineage["parent_checkpoint"]).resolve() == parent.checkpoint
                and lineage["parent_checkpoint_sha256"] == observed["parent_checkpoint_sha256"] == parent.checkpoint_sha
                and lineage["parent_encoder_sha256"] == observed["loaded_encoder_sha256"] == parent.encoder_sha
                and observed["updated_steps"] == expected_step - job["parent_step"],
                "The exact paired parent lineage is unavailable or inconsistent.")
        if job.get("post_lock_replication") is True:
            require(lineage["parent_checkpoint_sha256"] == job["post_lock_parent_checkpoint_sha256"],
                    "Post-lock continuation did not load the checkpoint recorded at admission.")
        pairs, nt, ortho = (observed[key] for key in ("pairs", "nt", "ortho"))
        if method == "G":
            pairs, nt, ortho = (progress[key] - lineage["parent_progress"][key] for key in ("pairs", "nt", "ortho"))
        parent_padded = lineage["parent_progress"].get("padded_nt")
        padded = progress["padded_nt"] - parent_padded if parent_padded is not None else None
    else:
        pairs, nt, ortho = progress["pairs"], progress["nt"], progress["ortho"]
        padded = progress.get("padded_nt")
    require((seconds is None or finite(seconds) and seconds > 0) and pairs > 0 and nt > 0,
            "Invalid checkpoint training counters.")
    value, rows = audited_score(plan, panel, score, checkpoint_sha)
    return Stage(job, manifest, rows, value, score_sha, checkpoint, checkpoint_sha, receipt["encoder_sha256"],
                 seconds, pairs, nt, ortho, padded, train_seconds, matched, expected_step)


def paired_difference(baseline, candidate):
    require(baseline.job["seed"] == candidate.job["seed"]
            and baseline.receipt()["step"] == candidate.receipt()["step"]
            and baseline.manifest["initial_encoder_sha256"] == candidate.manifest["initial_encoder_sha256"],
            "Pair differs in seed, exact optimizer step, or initial encoder.")
    for field in ("index_manifest_sha256", "model", "projector", "optimizer", "data", "precision", "world_size"):
        require(baseline.manifest[field] == candidate.manifest[field], f"Paired run {field} differs.")
    require(all(candidate.manifest["scheduler"].get(field) == value
                for field, value in baseline.manifest["scheduler"].items()), "Paired scheduler differs.")
    require(baseline.rows.keys() == candidate.rows.keys(), "Paired result units differ.")
    for key in baseline.rows:
        require(all(baseline.rows[key][field] == candidate.rows[key][field] for field in PAIRING_FIELDS),
                f"Paired data or split differs for {key}.")
    if candidate.job.get("entry") in (METHOD_ENTRY["E"], METHOD_ENTRY["F"], METHOD_ENTRY["G"]):
        require((baseline.pairs, baseline.nucleotides, baseline.ortho_pairs)
                == (candidate.pairs, candidate.nucleotides, candidate.ortho_pairs),
                "Candidate and B0 matched steps contain different original pair totals.")
    return candidate.score - baseline.score


def factorial_differences(stages):
    """Describe the two DCL factors at exact matched steps on the fixed validation scale."""
    report = {}
    for step in (900, 1800, 2700):
        seeds = {}
        for seed in (0, 1):
            baseline = stages.get(stage_id("B0", seed, step))
            if baseline is None:
                continue
            deltas = {"B0": 0.0}
            hashes = {"B0": baseline.score_sha}
            for method in ("A", "B", "F"):
                candidate = stages.get(stage_id(method, seed, step))
                if candidate is None:
                    continue
                try:
                    deltas[method] = paired_difference(baseline, candidate)
                except (KeyError, ValueError):
                    continue
                hashes[method] = candidate.score_sha
            effects = {f"{first}_minus_{second}": deltas[first] - deltas[second]
                       for first, second in (("F", "B0"), ("B", "A"), ("A", "B0"), ("B", "F"))
                       if first in deltas and second in deltas}
            if {"B_minus_A", "F_minus_B0"} <= effects.keys():
                effects["interaction"] = effects["B_minus_A"] - effects["F_minus_B0"]
            seeds[str(seed)] = {"score_sha256": hashes, "effects": effects}
        across = {}
        if set(seeds) == {"0", "1"}:
            left, right = seeds["0"]["effects"], seeds["1"]["effects"]
            for name in sorted(left.keys() & right.keys()):
                values = [left[name], right[name]]
                across[name] = {"mean": fmean(values), "range": [min(values), max(values)]}
        report[str(step)] = {"training_seeds": seeds, "two_seed_effects": across}
    return report


def validate_f_cpu(directory):
    proof, digest = json_receipt(directory / "diagnostics" / "F-cpu.json")
    runtimes = {"joint_lse_stop.py", "single_logsumexp.py", "differentiable_gather.py", "train.py",
                "check_gather.py", "check_joint_lse_stop.py", "sync_projector_bn.py"}
    sources = {f"autoresearch/pretraining/{name}" for name in runtimes} | {"Orthrus/orthrus/losses.py"}
    require(proof["status"] == "passed" and proof["loss"] == F_LOSS
            and proof["protocol_sha256"] == file_sha(directory / "F-protocol.md") == F_PROTOCOL_SHA,
            "F does not have a passing receipt for its fixed objective and protocol.")
    require(set(proof["source_sha256"]) == sources and
            all(file_sha(directory.parents[1] / path) == proof["source_sha256"][path] for path in sources),
            "F CPU receipt does not bind all current objective and test sources.")
    distributed = proof["distributed"]
    require(distributed["backend"] == "gloo" and distributed["ranks"] == [0, 1]
            and [case["local_pair_counts"] for case in distributed["cases"]] == [[9, 39], [39, 39]],
            "F requires two ranks with both registered pair layouts.")
    factors = {"B0": (False, True), "A": (False, False), "B": (True, False), "F": (True, True)}
    for case in distributed["cases"]:
        cells = case["cells"]
        require(set(cells) == factors.keys(), "F CPU receipt lacks all four factorial cells.")
        for method, (joint, stopped) in factors.items():
            cell = cells[method]
            require(cell["joint_negative_partition"] is joint and cell["stopped_keys"] is stopped
                    and all(finite(cell[key]) for key in ("loss", "oracle_loss", "max_abs_grad_error"))
                    and abs(cell["loss"] - cell["oracle_loss"]) <= 1e-12
                    and 0 <= cell["max_abs_grad_error"] <= 1e-12,
                    f"{method} disagrees with the independent FP64 reference.")
        require(abs(cells["F"]["loss"] - cells["B"]["loss"]) == case["F_minus_B_loss_abs"] <= 1e-12
                and finite(case["F_minus_B_gradient_max_abs"]) and case["F_minus_B_gradient_max_abs"] > 1e-6,
                "F and B must agree in forward value and differ in parameter gradient.")
    initializers = proof["actual_initializer"]
    require(set(initializers) == {"0", "1"}, "F lacks one of the preregistered initializers.")
    manifests = {}
    for seed in (0, 1):
        manifest, manifest_sha = json_receipt(directory / "runs" / stage_id("B0", seed, 900) / "run.json")
        init = initializers[str(seed)]
        original, updated = init["initial_encoder_sha256"], init["encoder_embedding_cpu_updated_sha256"]
        norm = init["encoder_embedding_cpu_grad_l2"]
        require(manifest_sha == init["reference_manifest_sha256"]
                and manifest["initialization"] == {"type": "from_scratch", "seed": seed}
                and manifest["initial_encoder_sha256"] == original
                and all(is_sha(item) for item in (original, updated, init["initial_head_state_sha256"]))
                and original != updated and finite(norm) and norm > 0
                and init["all_encoder_parameters_trainable"] is True and init["all_encoder_parameters_in_optimizer"] is True
                and init["warmup_steps"] == manifest["scheduler"]["warmup_steps"] == 2000
                and init["cosine_steps"] == manifest["scheduler"]["cosine_steps"] == 18_000
                and init["pair_stream"] == manifest["data"]["algorithm"] == "pair-stream-v1",
                f"F lacks a matching actual trainable encoder initializer for seed {seed}.")
        manifests[str(seed)] = manifest_sha
    return {"cpu_receipt_sha256": digest, "protocol_sha256": F_PROTOCOL_SHA,
            "b0_manifest_sha256": manifests, "source_sha256": proof["source_sha256"]}


def validate_d_diagnostic(directory, baseline):
    folder = directory / "official-baseline" / "diagnostics" / "D"
    launch, launch_sha = json_receipt(folder / "launch-status.json")
    reports = {"launch_sha256": launch_sha, "baseline": baseline.receipt()}
    require(launch["status"] == "passed" and launch["checkpoint_sha256"] == baseline.checkpoint_sha
            and launch["encoder_sha256"] == baseline.encoder_sha
            and launch["diagnostic_sha256"] == file_sha(directory / "check_sync_projector_bn.py")
            and launch["syncbn_source_sha256"] == file_sha(directory / METHOD_ENTRY["D"]),
            "D diagnostics do not bind the current source and verified B0@900.")
    require(set(launch["modes"]) == {"fp32", "bf16"}, "Two D diagnostic precisions are required.")
    expected = {(source, sizes) for source in ("random", "real_encoder") for sizes in ((9, 39), (39, 39))}
    for precision in ("fp32", "bf16"):
        mode = launch["modes"][precision]
        payload, digest = json_receipt(folder / f"{precision}.json")
        cases = payload["cases"]
        require(mode["status"] == "passed" and mode.get("exit_code", 0) == 0 and mode["sha256"] == digest
                and payload["status"] == "passed" and payload["central_reference_precision"] == "fp64"
                and len(cases) == 4 and {(case["input"], tuple(case["sizes"])) for case in cases} == expected,
                "Incomplete D numerical diagnostic.")
        for case in cases:
            require(case["status"] == "passed" and case["precision"] == precision
                    and len(case["ranks"]) == 2 and {row["rank"] for row in case["ranks"]} == {0, 1},
                    "D diagnostic rank or precision differs.")
            first, second = case["ranks"]
            require(first["updated_parameter_sha256"] == second["updated_parameter_sha256"],
                    "D diagnostic updated replicas differ.")
            for row in case["ranks"]:
                hashes = row["updated_parameter_sha256"]
                require(all(is_sha(hashes[field]) for field in ("head", "probe_encoder"))
                        and hashes["probe_encoder"] != row["initial_probe_encoder_sha256"]
                        and row["strict_syncbn_state_restore"] is True
                        and all(field in row["fp64_reference"] for field in (
                            "loss_error", "leaf_gradient_error", "probe_encoder_gradient_error",
                            "aggregate_parameter_gradient_error", "running_stat_max_abs_error")),
                        "D diagnostic lacks an updated encoder, FP64 comparison, or strict restore.")
                if case["input"] == "real_encoder":
                    require(row["input_encoder_sha256"] == baseline.encoder_sha
                            and row["real_pair_counts"]["pairs"] == case["sizes"][row["rank"]],
                            "D diagnostic real inputs used the wrong parent or batch size.")
        reports[f"{precision}_sha256"] = digest
    return reports


def validate_further_receipt(directory):
    path = directory / "diagnostics" / "further-cpu.json"
    data, digest = json_receipt(path)
    require(data["status"] == "passed" and data["parent_checkpoint_sha256"] == PARENT20K_SHA
            and file_sha(directory.parents[2] / "outputs/orthrus-step-20000.ckpt") == PARENT20K_SHA
            and data["new_training_seed"] == FURTHER_SEED and data["optimizer_initial_entries"] == 0,
            "Further-training CPU receipt has the wrong parent, seed, or fresh optimizer state.")
    expected_sources = {*FURTHER_ENTRY.values(), "check_further_train.py"}
    require(set(data["source_sha256"]) == expected_sources and
            all(file_sha(directory / name) == digest for name, digest in data["source_sha256"].items()),
            "Further-training CPU receipt does not match its current source.")
    ranks = data["ranks"]
    require(len(ranks) == 2 and {rank["rank"] for rank in ranks} == {0, 1}, "Expected two Gloo ranks.")
    require(ranks[0]["state"] == ranks[1]["state"] and is_sha(ranks[0]["state"]["head_parameters"])
            and ranks[0]["rng"] != ranks[1]["rng"], "Further-training head or rank RNG evidence differs.")
    for rank in ranks:
        require(rank["verified_variants"] == ["b0", "a", "b"] and rank["state"]["encoder"] == PARENT20K_ENCODER
                and rank["state"]["head_state"] == PARENT20K_HEAD and len(rank["batches"]) == 2
                and all(is_sha(row["sha256"]) and 0 <= row["ortho"] <= row["pairs"] for row in rank["batches"]),
                "Further-training control lacks the proven model, head, or paired batches.")
        expected = (9, 39) if rank["rank"] == 0 else (39, 39)
        require(tuple(row["pairs"] for row in rank["batches"]) == expected
                and rank["lr"]["0"] == [1e-5, 1e-5] and rank["lr"]["100"] == [1e-4, 1e-4]
                and rank["lr"]["1000"] == [0.0, 0.0], "Further-training batch layout or learning rate differs.")
    return {"receipt_sha256": digest, "parent_checkpoint_sha256": PARENT20K_SHA,
            "initial_encoder_sha256": PARENT20K_ENCODER, "initial_head_state_sha256": PARENT20K_HEAD}


def validate_e_preflight(directory, baseline):
    folder = directory / "diagnostics" / "E-preflight"
    gpu, gpu_sha = json_receipt(folder / "receipt.json")
    cpu, cpu_sha = json_receipt(directory / "diagnostics" / "E-cpu.json")
    core = {"train.py", "padding_window.py", "padding_rebatch.py", "check_padding_rebatch.py"}
    sources = core | {"e_gpu_gate.py", "e_gpu_gate_worker.py"}
    require(cpu["status"] == gpu["status"] == "passed" and cpu_sha == gpu["cpu_receipt_sha256"]
            and cpu["tested_training_seeds"] == [0, 1] and cpu["tested_optimizer_boundaries"] == [900, 19_800, 20_000]
            and cpu["separate_directory_continuation"] == {"start_step": 18, "end_step": 36, "passed": True},
            "E lacks successful CPU and physical GPU preflight evidence.")
    require(set(gpu["source_hashes"]) == sources and set(cpu["source_hashes"]) == core
            and all(file_sha(directory / name) == gpu["source_hashes"][name] for name in sources)
            and all(cpu["source_hashes"][name] == gpu["source_hashes"][name] for name in core)
            and gpu["index_manifest_sha256"] == cpu["index_manifest_sha256"] == baseline.manifest["index_manifest_sha256"],
            "E preflight did not use the current audited entry, CPU proof, and B0 data.")
    results = gpu["results"]
    require(set(results) == {"B0", "E", "resumed_E"}, "Missing an E gate arm.")
    for arm, result in results.items():
        require(result["exit_code"] == 0 and finite(result["encoder_grad_l2"]) and result["encoder_grad_l2"] > 0
                and result["changed_encoder_elements"] > 0
                and result["initial_encoder_sha256"] == baseline.manifest["initial_encoder_sha256"]
                and is_sha(result["final_encoder_sha256"]) and result["final_encoder_sha256"] != result["initial_encoder_sha256"]
                and {row["rank"] for row in result["per_rank_resources"]} == {0, 1}
                and len(result["per_rank_resources"]) == 2
                and all(row["peak_reserved_bytes"] >= row["peak_allocated_bytes"] > 0 and row["rank_peak_rss_kib"] > 0
                        for row in result["per_rank_resources"])
                and result["process"]["peak_sampled_process_tree_rss_bytes"] > 0,
                f"Invalid encoder update, replicas, or resource receipt for {arm}.")
        kind = "B0" if arm == "B0" else "E"
        for row, step in zip(result["block_counts"], (18, 36), strict=True):
            require(all(row[field] == cpu["real_preflight"]["blocks"][str(step)][kind][field]
                        for field in ("pairs", "nt", "ortho", "padded_nt")), f"E gate pair counts changed in {arm}.")
        checkpoint = folder / arm / "final.ckpt"
        require(file_sha(checkpoint) == result["final_checkpoint_sha256"], f"{arm} final preflight checkpoint changed.")
        proof = checkpoint_receipt(checkpoint)
        require(proof["step"] == proof["scheduler_step"] == 36 and proof["rank_rng_count"] == 2
                and proof["encoder_sha256"] == result["final_encoder_sha256"], f"{arm} final weight hash or cursor differs.")
        if kind == "E":
            require(result["rank_batch_chain_sha256"] == proof["rank_batch_chain_sha256"]
                    == cpu["real_preflight"]["blocks"]["36"]["rank_batch_chain_sha256"]
                    and proof["complete_source"] == cpu["real_preflight"]["cumulative"],
                    f"{arm} did not preserve canonical masked batches or their recovered order.")
    require(results["E"]["warm_checkpoint_sha256"] == results["resumed_E"]["warm_checkpoint_sha256"],
            "The recovery arm did not start from the staged actual E warm checkpoint.")
    throughput = {}
    for arm in ("B0", "E"):
        result = results[arm]
        steps = result["slower_rank_step_seconds"]
        require(len(steps) == 18 and all(finite(time) and time > 0 for time in steps),
                "The gate did not time one full common synchronized block.")
        duration = math.fsum(steps)
        speed = result["block_counts"][1]["nt"] / duration
        require(math.isclose(duration, result["measured_train_seconds"], rel_tol=1e-10)
                and math.isclose(speed, result["measured_nt_per_second"], rel_tol=1e-10),
                "E gate throughput does not use all recorded timed optimizer steps.")
        throughput[arm] = speed
    require(throughput["E"] > throughput["B0"], "E did not exceed B0's measured effective positions per second.")
    return {"gpu_receipt_sha256": gpu_sha, "cpu_receipt_sha256": cpu_sha, "baseline": baseline.receipt(),
            "measured_nt_per_second": throughput, "speedup": throughput["E"] / throughput["B0"]}
