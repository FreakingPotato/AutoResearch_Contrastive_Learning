"""CPU checks of BE objective, 900-step masked input blocks and recovery."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
import random
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from audit_padding_v1 import inspect_block, streams_for
import be_composition as be
from check_gather import central
from check_padding_rebatch import INDEX, compare_batch, resume_checks
from continue_from import prepare
from embed_encoder import load_encoder
from padding_rebatch import initialize as initialize_e
from padding_window import (
    BLOCK_STEPS, complete_source, extend_rank_chain, initial_rank_chain, window_key,
)
from single_logsumexp import SingleLogSumExpDCL
from sync_projector_bn import b0_model
from train import WORK, atomic_checkpoint, parameter_digest, write_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BOUNDARY = 900
TOLERANCE = 1e-12


def model_args(seed, steps=BOUNDARY):
    return SimpleNamespace(index=INDEX, seed=seed, steps=steps, seconds=240)


def exact(actual, expected):
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def optimizer_match(actual, expected):
    loaded = actual.state_dict()
    original = expected.state_dict()
    assert loaded["param_groups"] == original["param_groups"]
    exact(loaded["state"], original["state"])


def objective_check(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=60))
    try:
        b0, _ = b0_model()
        e, _, _ = initialize_e(model_args(0))
        candidate, _, _ = be.initialize(model_args(0))
        objectives = {
            "B0": b0.c_loss_fn,
            "B": SingleLogSumExpDCL(ortho_weight=0.8),
            "E": e.c_loss_fn,
            "BE": candidate.c_loss_fn,
        }
        del b0, e, candidate
        torch.manual_seed(1000)
        model = DistributedDataParallel(nn.Linear(12, 8, bias=False).double())
        receipts = []
        for sizes in ((9, 39), (39, 39), (9, 39)):
            views = torch.randn(2, sum(sizes), 12, dtype=torch.float64)
            types = torch.arange(sum(sizes)) % 2 + 1
            local_views = views.split(sizes, dim=1)[rank]
            local_types = types.split(sizes)[rank]
            diagnostics = {}
            outputs = {}
            for name, objective in objectives.items():
                joint = name in ("B", "BE")
                model.zero_grad(set_to_none=True)
                encoded = model(local_views)
                encoded.retain_grad()
                value, metrics = objective(*encoded.unbind(0), pairing_types=local_types)
                value.backward()
                actual = value.detach().clone()
                dist.all_reduce(actual)
                actual /= 2

                weight = model.module.weight.detach().clone().requires_grad_()
                all_encoded = F.linear(views, weight)
                expected = central(all_encoded, sizes, types, stop_keys=not joint, joint=joint)
                expected_weight, expected_views = torch.autograd.grad(expected, (weight, all_encoded))
                # Rank-local losses are unscaled until DDP averages parameter gradients.
                expected_local = expected_views.split(sizes, dim=1)[rank] * 2
                for left, right in ((actual, expected), (model.module.weight.grad, expected_weight),
                                    (encoded.grad, expected_local)):
                    torch.testing.assert_close(left, right, atol=TOLERANCE, rtol=TOLERANCE)
                if joint:
                    no_keys, = torch.autograd.grad(
                        central(F.linear(views, weight), sizes, types, stop_keys=True, joint=True), weight,
                    )
                    assert not torch.allclose(expected_weight, no_keys)
                    pair_average, = torch.autograd.grad(
                        central(F.linear(views, weight), sizes, types, stop_keys=False, joint=True,
                                rank_mean=False), weight,
                    )
                    assert torch.allclose(expected_weight, pair_average) == (sizes[0] == sizes[1])
                    positive = -F.cosine_similarity(*encoded.detach().unbind(0)) / objective.temperature
                    positive *= objective.pairing_weights[local_types]
                    # The centralized reference is a rank mean, so aggregate the measured
                    # positive and negative terms with the same weighting.
                    terms = torch.tensor([positive.mean().item(), metrics["positive_loss"],
                                          metrics["negative_loss"]], dtype=torch.float64)
                    dist.all_reduce(terms)
                    terms /= 2
                    negative = expected.detach() - terms[0]
                    torch.testing.assert_close(terms[1], terms[0], atol=TOLERANCE, rtol=TOLERANCE)
                    torch.testing.assert_close(terms[2], negative, atol=TOLERANCE, rtol=TOLERANCE)
                diagnostics[name] = {
                    "rank_mean_loss": actual.item(),
                    "ddp_gradient_max_error": (model.module.weight.grad - expected_weight).abs().max().item(),
                    "local_view_gradient_max_error": (encoded.grad - expected_local).abs().max().item(),
                    "negative_rank_mean": terms[2].item() if joint else None,
                }
                outputs[name] = (value.detach(), metrics, model.module.weight.grad.clone(), encoded.grad.clone())
            for reference, rebatch in (("B0", "E"), ("B", "BE")):
                loss, metrics, grad, view_grad = outputs[rebatch]
                expected_loss, expected_metrics, expected_grad, expected_view_grad = outputs[reference]
                assert metrics == expected_metrics
                exact(loss, expected_loss)
                exact(grad, expected_grad)
                exact(view_grad, expected_view_grad)
            gathered = [None, None]
            dist.all_gather_object(gathered, diagnostics)
            receipts.append({"rank_batch_sizes": sizes, "by_rank": gathered})
        assert not torch.cuda.is_initialized()
        if rank == 0:
            write_json(output, {"backend": "gloo", "seed": 1000, "dtype": "float64", "steps": receipts})
    finally:
        dist.destroy_process_group()


def data_check(facts, seed):
    sources = streams_for(INDEX, facts, seed)
    emitted = [be.rebatch_loader(INDEX, facts, seed, rank, 0, BOUNDARY, 0) for rank in (0, 1)]
    resumed = [be.rebatch_loader(INDEX, facts, seed, rank, 889, BOUNDARY, 0) for rank in (0, 1)]
    chains = [initial_rank_chain(seed, rank) for rank in (0, 1)]
    resumed_chains = None
    windows = {}
    totals = dict(pairs=0, nt=0, ortho=0, padded_nt=0)
    first_block = None
    for begin in range(0, BOUNDARY, BLOCK_STEPS):
        audit, expected_batches = inspect_block(sources, begin // BLOCK_STEPS)
        expected_windows = {
            f"{ref['bucket']}:{ref['window_start_batch']}": ref for ref in audit["windows"]
        }
        for step in range(begin, begin + BLOCK_STEPS):
            if step == 889:
                resumed_chains = list(chains)
            for rank, iterator in enumerate(emitted):
                batch = next(iterator)
                counts = batch[3]
                assert counts["batch_sha256"] == expected_batches[step, rank]
                chains[rank] = extend_rank_chain(chains[rank], counts["batch_sha256"])
                window = counts["window"]
                key = window_key(window)
                expected = expected_windows[key]
                assert (window["source_sha256"], window["pair_count"], window["effective_nt"], window["ortho"]) == (
                    expected["canonical_masked_pairs_sha256"], expected["pairs"],
                    expected["true_nt"], expected["ortho_pairs"],
                )
                assert windows.setdefault(key, window) == window
                for field in totals:
                    totals[field] += counts[field]
                if step >= 889:
                    replay = next(resumed[rank])
                    compare_batch(batch, replay)
                    assert counts == replay[3]
                    resumed_chains[rank] = extend_rank_chain(resumed_chains[rank], replay[3]["batch_sha256"])
        if begin == 0:
            first_block = {"source_windows": dict(windows), "rank_batch_chain_sha256": list(chains),
                           "progress": dict(totals, step=BLOCK_STEPS, complete_source=complete_source(windows, BLOCK_STEPS),
                                            rank_batch_chain_sha256=list(chains))}
    assert all(next(loader, None) is None for loader in (*emitted, *resumed))
    source = complete_source(windows, BOUNDARY)
    assert source["windows"] == len(windows) == 200
    assert source["pairs"] == totals["pairs"] == 56_700
    assert source["effective_nt"] == totals["nt"] and source["ortho"] == totals["ortho"]
    assert chains == resumed_chains
    print(f"Seed {seed}: compared {source['pairs']} pairs in 200 windows and 22 resumed rank batches.", flush=True)
    return {"source": source, "counts": totals, "rank_batch_chain_sha256": chains,
            "resume": {"from": 889, "until": BOUNDARY, "rank_batches": 22}}, first_block


def cpu_rng_state():
    return {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}


def restore_cpu_rng(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def fixture_update(model, optimizer, scheduler):
    optimizer.zero_grad(set_to_none=True)
    encoded = [model.contrastive_projection_head(torch.randn(9, 512)) for _ in range(2)]
    loss, _ = model.c_loss_fn(*encoded, pairing_types=torch.arange(9) % 2 + 1)
    loss.backward()
    # Mamba is CUDA-backed. Provide deterministic fixture gradients to exercise
    # every encoder AdamW slot while the actual projector and loss run on CPU.
    gradient = 0.01 + 0.01 * (random.random() + np.random.random() + torch.rand(()).item())
    for parameter in model.model.parameters():
        parameter.grad = torch.full_like(parameter, gradient)
    torch.nn.utils.clip_grad_norm_(model.parameters(), model.opt_config["clipnorm"], error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()


def setup(seed, steps, facts):
    model, metadata, original = be.initialize(model_args(seed, steps))
    metadata["corpus_audit"] = facts["corpus_audit"]
    config = model.configure_optimizers()
    return model, metadata, original, config["optimizer"], config["lr_scheduler"]["scheduler"]


def state_check(facts, first_block, directory):
    model, metadata, original, optimizer, scheduler = setup(0, BLOCK_STEPS, facts)
    e, e_metadata, e_original = initialize_e(model_args(0, BLOCK_STEPS))
    e_metadata["corpus_audit"] = facts["corpus_audit"]
    archive = WORK / "autoresearch/pretraining/runs/joint-lse-scratch-s0-v1/run.json"
    b_metadata = json.loads(archive.read_text())
    for field in ("model", "projector", "optimizer", "scheduler", "data", "initial_encoder_sha256", "loss"):
        assert metadata[field] == b_metadata[field]
    assert {key for key in metadata if metadata[key] != e_metadata[key]} == {"entry", "phase", "variant", "loss"}
    assert original == e_original
    exact(model.state_dict(), e.state_dict())
    trainable = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert trainable == {id(p) for p in model.parameters() if p.requires_grad}
    assert len(trainable) == len(list(model.parameters())) == 79
    assert type(optimizer) is torch.optim.AdamW
    del e
    for _ in range(BLOCK_STEPS):
        fixture_update(model, optimizer, scheduler)

    rng = [cpu_rng_state()]
    random.random(), np.random.random(), torch.rand(())
    rng.append(cpu_rng_state())
    parent = directory / "parent"
    parent.mkdir()
    checkpoint = parent / "step-00018.ckpt"
    encoder = parameter_digest(dict(model.model.named_parameters()))
    assert encoder["sha256"] != original["encoder"]
    assert len(optimizer.state) == 79
    progress = {**first_block["progress"], **dict.fromkeys(("elapsed_seconds", "train_seconds", "startup_seconds",
                                                          "checkpoint_seconds", "data_seconds"), 0.0)}
    atomic_checkpoint(checkpoint, {
        **first_block, "progress": progress, "global_step": BLOCK_STEPS, "metadata": metadata,
        "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "rng": rng, "encoder": encoder,
    })
    write_json(parent / "run.json", metadata)
    write_json(parent / "summary.json", {"status": "finished", "step": BLOCK_STEPS})
    loaded_encoder, loader_receipt = load_encoder(checkpoint, trusted_run=True)
    exact(loaded_encoder.state_dict(), model.model.state_dict())
    assert loader_receipt["encoder_sha256"] == encoder["sha256"]
    del loaded_encoder

    config_end = 2 * BLOCK_STEPS
    child = directory / "child"
    lineage = prepare(checkpoint, child, BLOCK_STEPS, config_end, 240, 0)
    restored = torch.load(child / "latest.ckpt", map_location="cpu", weights_only=False)
    manifest = json.loads((child / "run.json").read_text())
    copy, copy_metadata, _, copy_opt, copy_scheduler = setup(0, config_end, facts)
    be.validate_recovery(manifest, restored, copy_metadata, config_end)
    wrong_e = dict(e_metadata, target_steps=config_end)
    wrong_seed = dict(copy_metadata, initialization={"type": "from_scratch", "seed": 1})
    for invalid_metadata in (wrong_e, wrong_seed):
        try:
            be.validate_recovery(manifest, restored, invalid_metadata, config_end)
        except ValueError:
            pass
        else:
            raise AssertionError("Recovery accepted a different objective or seed.")
    copy.load_state_dict(restored["state_dict"], strict=True)
    copy_opt.load_state_dict(restored["optimizer"])
    copy_scheduler.load_state_dict(restored["scheduler"])
    exact(copy.state_dict(), model.state_dict())
    optimizer_match(copy_opt, optimizer)
    assert copy_scheduler.state_dict() == scheduler.state_dict()
    bns = [layer for layer in copy.contrastive_projection_head.modules() if type(layer) is nn.BatchNorm1d]
    assert len(bns) == 2 and all(layer.num_batches_tracked.item() == 2 * BLOCK_STEPS for layer in bns)
    for expected_rng, actual_rng in zip(rng, restored["rng"], strict=True):
        restore_cpu_rng(expected_rng)
        expected = (random.random(), np.random.random(), torch.rand(5))
        restore_cpu_rng(actual_rng)
        exact((random.random(), np.random.random(), torch.rand(5)), expected)
    restore_cpu_rng(rng[0])
    fixture_update(model, optimizer, scheduler)
    restore_cpu_rng(restored["rng"][0])
    fixture_update(copy, copy_opt, copy_scheduler)
    exact(copy.state_dict(), model.state_dict())
    optimizer_match(copy_opt, optimizer)
    assert copy_scheduler.state_dict() == scheduler.state_dict()
    return {"parent_fixture_step": BLOCK_STEPS, "identical_next_fixture_step": scheduler.last_epoch,
            "optimizer_entries": len(copy_opt.state), "local_batchnorm_layers": len(bns),
            "restored_rng_streams_per_rank": ["python", "numpy", "torch_cpu"], "rng_rank_entries": len(rng),
            "architecture_loader": loader_receipt,
            "encoder_checkpoint_sha256_matches_lineage": loader_receipt["checkpoint_sha256"] == lineage["parent_checkpoint_sha256"],
            "wrong_e_metadata_and_seed_rejected": True}


def verify_pins():
    pinned = {}
    for line in (HERE / "source-pins.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        actual = sha256((ROOT / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned source changed: {name}")
        pinned[name] = actual
    return pinned


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().parent != HERE or args.out.exists():
        parser.error("Choose a fresh receipt path in the isolated staging directory.")
    torch.set_num_threads(1)
    sources = verify_pins()
    facts = json.loads(INDEX.with_suffix(".json").read_text())
    with TemporaryDirectory(dir=HERE) as temp:
        directory = Path(temp)
        loss_receipt = directory / "gloo.json"
        torch.multiprocessing.spawn(objective_check,
                                    args=((directory / "gloo").as_uri(), loss_receipt), nprocs=2)
        print("Two-rank Gloo checks passed for all four variants.", flush=True)
        result = {"scope": "isolated CPU preparation", "pinned_sources": sources, "status": "passed",
                  "objective": json.loads(loss_receipt.read_text()), "data_by_seed": {}}
        for seed in (0, 1):
            evidence, first_block = data_check(facts, seed)
            result["data_by_seed"][str(seed)] = evidence
            if seed == 0:
                result["checkpoint"] = state_check(facts, first_block, directory)
                print("Complete CPU checkpoint schema and exact next fixture update passed.", flush=True)
            resume_checks(facts, seed)
        assert not torch.cuda.is_initialized()
        assert sources == verify_pins()
        result["gpu_initialized"] = False
        result["training_or_admission_evidence"] = False
        write_json(args.out, result)


if __name__ == "__main__":
    main()
