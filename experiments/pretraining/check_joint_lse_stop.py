"""Check the four DCL cells and the F entry's actual encoder initialization on CPU."""

import argparse
from datetime import timedelta
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import pytorch_lightning as pl
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from adaptive_evidence import file_sha
from check_gather import central
from differentiable_gather import DifferentiableGatherDCL
from joint_lse_stop import FJointStop, LOSS_CONFIG, make_loss
from single_logsumexp import SingleLogSumExpDCL
from sync_projector_bn import b0_model
from train import PAIR_BATCH_SIZES, WORK, parameter_digest, write_json
from orthrus.losses import DCLLoss

HERE = Path(__file__).resolve().parent
FACTORS = {
    "B0": (DCLLoss, True, False), "A": (DifferentiableGatherDCL, False, False),
    "F": (FJointStop, True, True), "B": (SingleLogSumExpDCL, False, True),
}
SOURCES = (
    HERE / "joint_lse_stop.py", HERE / "single_logsumexp.py", HERE / "differentiable_gather.py",
    HERE / "train.py", HERE / "check_gather.py", Path(__file__), WORK / "Orthrus/orthrus/losses.py",
    HERE / "sync_projector_bn.py",
)


def run_cells(rank, rendezvous, receipt_path):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        generator = torch.Generator().manual_seed(1000)
        torch.manual_seed(1000)
        shared = DistributedDataParallel(torch.nn.Linear(12, 8, bias=False).double())
        report = []
        for sizes in ((9, 39), (39, 39)):
            views = torch.randn(2, sum(sizes), 12, dtype=torch.float64, generator=generator)
            types = torch.arange(sum(sizes)) % 3
            local = views.split(sizes, dim=1)[rank]
            local_types = types.split(sizes)[rank]
            scores, gradients, evidence = {}, {}, {}
            for method, (objective, stop, joint) in FACTORS.items():
                loss_fn = make_loss() if method == "F" else objective(temperature=0.1, ortho_weight=0.8)
                shared.zero_grad(set_to_none=True)
                projected = shared(local)
                loss, _ = loss_fn(*projected.unbind(0), pairing_types=local_types)
                loss.backward()
                mean = loss.detach().clone()
                dist.all_reduce(mean)
                mean /= len(sizes)
                weight = shared.module.weight.detach().clone().requires_grad_()
                expected = central(F.linear(views, weight), sizes, types, stop_keys=stop, joint=joint)
                gradient, = torch.autograd.grad(expected, weight)
                actual_gradient = shared.module.weight.grad.detach().clone()
                torch.testing.assert_close(mean, expected, atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(actual_gradient, gradient, atol=1e-12, rtol=1e-12)
                assert torch.count_nonzero(actual_gradient) > 0
                scores[method], gradients[method] = mean, actual_gradient
                evidence[method] = {
                    "loss": mean.item(), "oracle_loss": expected.item(),
                    "max_abs_grad_error": (actual_gradient - gradient).abs().max().item(),
                    "joint_negative_partition": joint, "stopped_keys": stop,
                }
            joint_loss_difference = (scores["F"] - scores["B"]).abs().item()
            joint_gradient_difference = (gradients["F"] - gradients["B"]).abs().max().item()
            torch.testing.assert_close(scores["F"], scores["B"], atol=1e-12, rtol=1e-12)
            assert joint_gradient_difference > 1e-6
            weight = shared.module.weight.detach().clone().requires_grad_()
            per_pair, = torch.autograd.grad(central(F.linear(views, weight), sizes, types, True, True, False), weight)
            assert torch.allclose(per_pair, gradients["F"], atol=1e-12, rtol=1e-12) == (sizes[0] == sizes[1])
            report.append({"local_pair_counts": sizes, "cells": evidence,
                           "F_minus_B_loss_abs": joint_loss_difference,
                           "F_minus_B_gradient_max_abs": joint_gradient_difference})
        gathered = [None, None]
        dist.all_gather_object(gathered, report)
        if rank == 0:
            for left, right in zip(*gathered, strict=True):
                assert left["local_pair_counts"] == right["local_pair_counts"]
                assert left["cells"] == right["cells"]
            write_json(receipt_path, {"ranks": [0, 1], "backend": "gloo", "cases": report})
    finally:
        dist.destroy_process_group()


def model_receipts():
    results = {}
    assert FJointStop.forward is DCLLoss.forward and FJointStop._loss is SingleLogSumExpDCL._loss
    assert LOSS_CONFIG["temperature"] == 0.1 and LOSS_CONFIG["ortho_weight"] == 0.8
    for seed in (0, 1):
        pl.seed_everything(seed)
        b0, reference_projector = b0_model()
        pl.seed_everything(seed)
        f, projector = b0_model()
        draws = torch.get_rng_state()
        f.c_loss_fn = make_loss()
        assert torch.equal(torch.get_rng_state(), draws)
        baseline, candidate = b0.state_dict(), f.state_dict()
        assert tuple(baseline) == tuple(candidate)
        assert all(torch.equal(tensor, candidate[name]) for name, tensor in baseline.items())
        assert torch.equal(f.c_loss_fn.pairing_weights, torch.tensor([1.0, 1.0, 0.8]))

        actual_path = HERE / "runs" / f"baseline-scratch-s{seed}-v1" / "run.json"
        actual = json.loads(actual_path.read_text())
        assert actual["initialization"] == {"type": "from_scratch", "seed": seed}
        assert actual["model"] == f.model_config and actual["projector"] == projector == reference_projector
        assert actual["data"] == {"algorithm": "pair-stream-v1", "batch_sizes": PAIR_BATCH_SIZES,
                                  "rank_0": "alternating long then short", "rank_1": "short"}
        assert all(actual["optimizer"][key] == value for key, value in f.opt_config.items())
        assert actual["scheduler"]["warmup_steps"] == f.opt_config["warmup_steps"] == 2000
        assert actual["scheduler"]["cosine_steps"] == f.train_config["number_steps"] - 2000 == 18_000
        original = parameter_digest(dict(f.model.named_parameters()))["sha256"]
        assert original == actual["initial_encoder_sha256"]
        head = parameter_digest(f.contrastive_projection_head.state_dict())["sha256"]
        assert head == parameter_digest(b0.contrastive_projection_head.state_dict())["sha256"]

        config = f.configure_optimizers()
        optimizer = config["optimizer"]
        assert not optimizer.state and config["lr_scheduler"]["scheduler"].last_epoch == 0
        encoder = tuple(f.model.parameters())
        group = next(group for group in optimizer.param_groups if group["name"] == "model")
        assert tuple(map(id, group["params"])) == tuple(map(id, encoder)) and all(p.requires_grad for p in encoder)
        assert all(group["lr"] == 0.0001 for group in optimizer.param_groups)
        encoder_embedding = f.model.embedding
        inputs = torch.randn(2, 9, encoder_embedding.in_features)
        projected = [f.contrastive_projection_head(encoder_embedding(view)) for view in inputs]
        value, _ = f.c_loss_fn(*projected, pairing_types=torch.arange(9) % 3)
        value.backward()
        norm = encoder_embedding.weight.grad.norm().item()
        assert norm > 0
        optimizer.step()
        updated = parameter_digest(dict(f.model.named_parameters()))["sha256"]
        assert updated != original
        results[str(seed)] = {
            "reference_manifest_sha256": file_sha(actual_path),
            "initial_encoder_sha256": original, "initial_head_state_sha256": head,
            "all_encoder_parameters_trainable": True, "all_encoder_parameters_in_optimizer": True,
            "encoder_embedding_cpu_grad_l2": norm, "encoder_embedding_cpu_updated_sha256": updated,
            "warmup_steps": 2000, "cosine_steps": 18_000, "pair_stream": actual["data"]["algorithm"],
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh receipt path.")
    torch.set_num_threads(1)
    sources = {str(path.resolve().relative_to(WORK)): file_sha(path) for path in SOURCES}
    with TemporaryDirectory() as directory:
        rendezvous = (Path(directory) / "rendezvous").as_uri()
        receipts = Path(directory) / "gloo.json"
        torch.multiprocessing.spawn(run_cells, args=(rendezvous, receipts), nprocs=2)
        distributed = json.loads(receipts.read_text())
    initialized = model_receipts()
    assert sources == {str(path.resolve().relative_to(WORK)): file_sha(path) for path in SOURCES}
    assert not torch.cuda.is_initialized()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    data = {"status": "passed", "protocol_sha256": file_sha(HERE / "F-protocol.md"), "source_sha256": sources,
            "loss": LOSS_CONFIG, "distributed": distributed, "actual_initializer": initialized}
    write_json(args.out, data)
    print(json.dumps(data), flush=True)


if __name__ == "__main__":
    main()
