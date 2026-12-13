"""CPU checks for E's objective, canonical batches and resumed windows."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from adaptive_evidence import HERE, file_sha
from continue_from import prepare
from padding_rebatch import initialize, validate_recovery
from padding_window import (
    BLOCK_STEPS, STREAM_END, CanonicalWindows, batch_slot, bucket_batches, complete_source, extend_rank_chain,
    initial_rank_chain, rebatch_loader, record_digest, window_key,
)
from sync_projector_bn import b0_model
from train import WORK, PairStream, collate_fn, write_json

INDEX = WORK / "repro/public-corpus/pair-index.sqlite3"


def compare_batch(left, right):
    assert len(left) == len(right)
    for a, b in zip(left[:3], right[:3], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def objective_checks():
    archived = json.loads((HERE / "runs/baseline-scratch-s0-v1/run.json").read_text())
    for seed in (0, 1):
        candidate, metadata, _ = initialize(SimpleNamespace(index=INDEX, seed=seed, steps=1000, seconds=1800))
        torch.manual_seed(seed)
        baseline, _ = b0_model()
        left = baseline.state_dict()
        right = candidate.state_dict()
        assert left.keys() == right.keys() and all(torch.equal(value, right[name]) for name, value in left.items())
        for key in ("model", "projector", "loss", "optimizer", "scheduler", "data"):
            assert metadata[key] == archived[key]
        assert metadata["batch_reordering"]["window_batches"] == 9
        assert metadata["batch_reordering"]["short_bucket_cross_rank"] is True
        assert metadata["batch_reordering"]["changed"]
        if seed == 0:
            assert metadata["initial_encoder_sha256"] == archived["initial_encoder_sha256"]
        for size in (9, 39):
            a = torch.randn(size, 128, dtype=torch.float64)
            b = torch.randn(size, 128, dtype=torch.float64)
            pair_types = torch.arange(size) % 2 + 1
            views_b0 = [view.clone().requires_grad_() for view in (a, b)]
            views_e = [view.clone().requires_grad_() for view in (a, b)]
            loss_b0, _ = baseline.c_loss_fn(*views_b0, pair_types)
            loss_e, _ = candidate.c_loss_fn(*views_e, pair_types)
            loss_b0.backward()
            loss_e.backward()
            torch.testing.assert_close(loss_b0, loss_e, atol=0, rtol=0)
            for expected, actual in zip(views_b0, views_e, strict=True):
                torch.testing.assert_close(expected.grad, actual.grad, atol=0, rtol=0)
    print("B0 and E initialization, head, schedule, stop-key loss and same-input gradients match.", flush=True)


def source_vs_b0(facts, seed):
    raw = CanonicalWindows(INDEX, facts, seed, 0)
    original = [PairStream(INDEX, facts, seed, rank) for rank in (0, 1)]
    for step in (0, 1, 18, 19, 898, 899, 900, 901, 19_798, 19_799, 19_800, 19_801, 19_998, 19_999):
        for rank in (0, 1):
            bucket, index = batch_slot(step, rank)
            source = raw.source_batch(bucket, index)
            actual = collate_fn([row[2] for row in source])
            expected = original[rank]["train", step]
            compare_batch((*actual, {}), expected)
    for bucket, windows in (("long", (0, 441, 450, 9891, 9900, 9999)),
                            ("short", (0, 1341, 1350, 29691, 29700, 29997))):
        for start in windows:
            grouped, receipt = raw.window(bucket, start)
            placed = [item for batch in grouped for item in batch]
            coherent = sorted(placed, key=lambda item: item[:2])
            independent = [item for offset in range(start, start + receipt["batches"])
                           for item in raw.source_batch(bucket, offset)]
            assert receipt["source_sha256"] == record_digest(coherent) == record_digest(independent)
            assert Counter(row[:2] for row in placed) == Counter(row[:2] for row in independent)
            if not receipt["compacted"]:
                assert record_digest(placed) == receipt["source_sha256"]
    return original


def resume_checks(facts, seed):
    for a, b, stop in ((882, 889, 903), (19_800, 19_807, 19_821), (19_980, 19_987, STREAM_END)):
        for rank in (0, 1):
            uninterrupted = list(rebatch_loader(INDEX, facts, seed, rank, a, stop, 0))
            resumed = list(rebatch_loader(INDEX, facts, seed, rank, b, stop, 0))
            assert len(uninterrupted) - (b - a) == len(resumed)
            for expected, actual in zip(uninterrupted[b-a:], resumed, strict=True):
                compare_batch(expected, actual)
                assert expected[3] == actual[3]

    full = bucket_batches(STREAM_END)
    preceding = bucket_batches(19_800)
    assert {bucket: full[bucket] - preceding[bucket] for bucket in full} == {"long": 100, "short": 300}
    for rank in (0, 1):
        tail = list(rebatch_loader(INDEX, facts, seed, rank, 19_998, STREAM_END, 0))
        baseline = PairStream(INDEX, facts, seed, rank)
        for step, actual in enumerate(tail, 19_998):
            compare_batch(baseline["train", step], actual)
            assert not actual[3]["window"]["compacted"]
        if seed == 0:
            sequential = list(rebatch_loader(INDEX, facts, seed, rank, 889, 903, 0))
            worker = list(rebatch_loader(INDEX, facts, seed, rank, 889, 903, 1))
            for expected, actual in zip(sequential, worker, strict=True):
                compare_batch(expected, actual)
                assert expected[3] == actual[3]
    print(f"Seed {seed}: all tested B0 rows match, E replay across 900 and 19,800 is exact, and 20k tail is B0 order.", flush=True)


def preflight_pairs(facts):
    source = [PairStream(INDEX, facts, 0, rank) for rank in (0, 1)]
    canonical = CanonicalWindows(INDEX, facts, 0, 0)
    totals = {}
    callbacks = {}
    chains = [initial_rank_chain(0, rank) for rank in (0, 1)]
    b0_hashes = [[], []]
    for step in (BLOCK_STEPS, 2 * BLOCK_STEPS):
        previous = step - BLOCK_STEPS
        receipts = {}
        sums = {"pairs": 0, "nt": 0, "ortho": 0, "padded_nt": 0}
        actual = {**sums}
        ids = []
        for rank in (0, 1):
            candidate = rebatch_loader(INDEX, facts, 0, rank, previous, step, 0)
            for t, (feat, _, _, batch) in enumerate(candidate, previous):
                features, _, _, reference = source[rank]["train", t]
                bucket, source_index = batch_slot(t, rank)
                raw = canonical.source_batch(bucket, source_index)
                compare_batch((*collate_fn([item[2] for item in raw]), {}), source[rank]["train", t])
                b0_hashes[rank].append(record_digest(raw))
                for field in ("pairs", "nt", "ortho"):
                    sums[field] += reference[field]
                    actual[field] += batch[field]
                sums["padded_nt"] += features.shape[0] * features.shape[-1]
                actual["padded_nt"] += feat.shape[0] * feat.shape[-1]
                ids.append({"rank": rank, "data_step": t, "sha256": batch["batch_sha256"]})
                chains[rank] = extend_rank_chain(chains[rank], batch["batch_sha256"])
                key = window_key(batch["window"])
                assert receipts.get(key, batch["window"]) == batch["window"]
                receipts[key] = batch["window"]
        assert all(sums[field] == actual[field] for field in ("pairs", "nt", "ortho"))
        complete = complete_source(receipts, step)
        assert complete["windows"] == 4
        assert complete["pairs"] == sums["pairs"] and complete["effective_nt"] == sums["nt"]
        totals[str(step)] = {"from": previous, "until": step, "B0": sums, "E": actual,
                             "canonical_source": complete, "window_digests": receipts,
                             "rank_batch_chain_sha256": list(chains)}
        callbacks[str(step)] = [row for row in ids if row["data_step"] >= previous + 7]

    windows = {key: row for chunk in totals.values() for key, row in chunk["window_digests"].items()}
    return {"blocks": totals, "cumulative": complete_source(windows, 2 * BLOCK_STEPS),
            "B0_rank_batch_sha256": b0_hashes,
            "replayed_suffix_data_sha256": hashlib.sha256(json.dumps(callbacks, sort_keys=True).encode()).hexdigest()}


def continuation_checks(facts, preflight):
    first = preflight["blocks"]["18"]
    model, metadata, _ = initialize(SimpleNamespace(index=INDEX, seed=0, steps=18, seconds=240))
    metadata["corpus_audit"] = facts["corpus_audit"]
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    parameters = [next(model.model.parameters()), next(model.contrastive_projection_head.parameters())]
    for _ in range(18):
        for parameter in parameters:
            parameter.grad = torch.ones_like(parameter)
        optimizer.step()
        scheduler.step()
    progress = {**{name: 42.0 for name in ("elapsed_seconds", "train_seconds", "startup_seconds",
                                               "checkpoint_seconds", "data_seconds")},
                **first["E"], "step": 18, "complete_source": first["canonical_source"],
                "rank_batch_chain_sha256": first["rank_batch_chain_sha256"]}
    states = [{"torch": torch.Generator().manual_seed(rank).get_state()} for rank in (0, 1)]
    parent = {"global_step": 18, "metadata": metadata, "progress": progress, "state_dict": model.state_dict(),
              "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(), "rng": states,
              "source_windows": first["window_digests"], "rank_batch_chain_sha256": first["rank_batch_chain_sha256"],
              "encoder": None}
    with TemporaryDirectory() as temporary:
        folder = Path(temporary)
        source, child = folder / "parent", folder / "child"
        source.mkdir()
        checkpoint = source / "step-00018.ckpt"
        torch.save(parent, checkpoint)
        write_json(source / "run.json", metadata)
        write_json(source / "summary.json", {"status": "finished", "step": 18})
        lineage = prepare(checkpoint, child, 18, 36, 240, 0)
        restored = torch.load(child / "latest.ckpt", map_location="cpu", weights_only=False)
        new_model, new_metadata, _ = initialize(SimpleNamespace(index=INDEX, seed=0, steps=36, seconds=240))
        new_metadata["corpus_audit"] = facts["corpus_audit"]
        manifest = json.loads((child / "run.json").read_text())
        validate_recovery(manifest, restored, new_metadata, 36)
        new_model.load_state_dict(restored["state_dict"], strict=True)
        new_config = new_model.configure_optimizers()
        new_optimizer = new_config["optimizer"]
        new_scheduler = new_config["lr_scheduler"]["scheduler"]
        new_optimizer.load_state_dict(restored["optimizer"])
        new_scheduler.load_state_dict(restored["scheduler"])
        assert all(torch.equal(new_model.state_dict()[key], value) for key, value in model.state_dict().items())
        assert new_scheduler.state_dict() == scheduler.state_dict()
        assert torch.equal(new_optimizer.state_dict()["state"][0]["exp_avg"], optimizer.state_dict()["state"][0]["exp_avg"])
        assert all(torch.equal(a["torch"], b["torch"]) for a, b in zip(restored["rng"], parent["rng"], strict=True))
        assert restored["progress"]["elapsed_seconds"] == 0 and restored["progress"]["nt"] == first["E"]["nt"]
        assert restored["source_windows"] == parent["source_windows"] and file_sha(checkpoint) == lineage["parent_checkpoint_sha256"]
        expected = preflight["blocks"]["36"]["rank_batch_chain_sha256"]
        for rank, chain in enumerate(restored["rank_batch_chain_sha256"]):
            for _, _, _, counts in rebatch_loader(INDEX, facts, 0, rank, restored["global_step"], 36, 0):
                chain = extend_rank_chain(chain, counts["batch_sha256"])
            assert chain == expected[rank]
    print("A separate E continuation directory starts at parent step 18 and matches uninterrupted masked chains at 36.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.out is not None and args.out.exists():
        parser.error("Use a fresh CPU receipt path.")
    torch.set_num_threads(1)
    facts = json.loads(INDEX.with_suffix(".json").read_text())
    objective_checks()
    for seed in (0, 1):
        source_vs_b0(facts, seed)
        resume_checks(facts, seed)
    preflight = preflight_pairs(facts)
    continuation_checks(facts, preflight)
    result = {
        "status": "passed", "world_size_for_layout": 2, "tested_training_seeds": [0, 1],
        "source_hashes": {name: file_sha(HERE / name) for name in
                          ("train.py", "padding_window.py", "padding_rebatch.py", Path(__file__).name)},
        "index_manifest_sha256": file_sha(INDEX.with_suffix(".json")),
        "tested_optimizer_boundaries": [900, 19_800, STREAM_END],
        "real_preflight": preflight, "separate_directory_continuation": {"start_step": 18, "end_step": 36, "passed": True},
    }
    assert not torch.cuda.is_initialized()
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, result)
    print(json.dumps({"status": "passed", "tested_optimizer_boundaries": result["tested_optimizer_boundaries"]}), flush=True)


if __name__ == "__main__":
    main()
