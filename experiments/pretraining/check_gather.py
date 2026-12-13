"""CPU-only DDP audit against a centralized reference on synthetic projections."""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import tempfile
from pathlib import Path

import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from differentiable_gather import DCLLoss, DifferentiableGatherDCL
from single_logsumexp import SingleLogSumExpDCL


def central(views, sizes, types, stop_keys, joint=False, rank_mean=True):
    first, second = F.normalize(views, dim=-1).unbind(0)
    mask = torch.eye(len(first), dtype=torch.bool)
    weights = torch.tensor([1.0, 1.0, 0.8], dtype=torch.float32)[types]

    def direction(query, other):
        key = query.detach() if stop_keys else query
        other_key = other.detach() if stop_keys else other
        same = (query @ key.T) / 0.1
        cross = (query @ other_key.T) / 0.1
        same_lse = same[~mask].reshape(len(first), -1).logsumexp(1)
        cross_lse = cross[~mask].reshape(len(first), -1).logsumexp(1)
        # Use logaddexp instead of concatenating padded logits as the implementation does.
        negative = torch.logaddexp(same_lse, cross_lse) if joint else same_lse + cross_lse
        row = -weights * cross.diagonal() + negative
        if rank_mean:
            return torch.stack([part.mean() for part in row.split(sizes)]).mean()
        return row.mean()

    return (direction(first, second) + direction(second, first)) / 2


def check(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous)
    try:
        torch.manual_seed(1000)
        model = DistributedDataParallel(torch.nn.Linear(12, 8, bias=False).double())
        for sizes in [(9, 39), (39, 39)]:
            views = torch.randn(2, sum(sizes), 12, dtype=torch.float64)
            types = torch.arange(sum(sizes)) % 2 + 1
            worker_views = views.split(sizes, dim=1)[rank]
            worker_types = types.split(sizes)[rank]
            for objective in [DCLLoss, DifferentiableGatherDCL, SingleLogSumExpDCL]:
                joint = objective is SingleLogSumExpDCL
                model.zero_grad(set_to_none=True)
                encoded = model(worker_views)
                value, _ = objective(ortho_weight=0.8)(*encoded.unbind(0), pairing_types=worker_types)
                value.backward()
                actual = value.detach().clone()
                dist.all_reduce(actual)
                actual /= 2

                weight = model.module.weight.detach().clone().requires_grad_()
                all_views = F.linear(views, weight)
                reference = central(all_views, sizes, types, stop_keys=objective is DCLLoss, joint=joint)
                gradient, = torch.autograd.grad(reference, weight)
                error = (gradient - model.module.weight.grad).abs().max().item()
                torch.testing.assert_close(actual, reference, atol=1e-12, rtol=1e-12)
                torch.testing.assert_close(model.module.weight.grad, gradient, atol=1e-12, rtol=1e-12)

                full, = torch.autograd.grad(central(F.linear(views, weight), sizes, types, False, joint), weight)
                per_pair, = torch.autograd.grad(
                    central(F.linear(views, weight), sizes, types, False, joint, rank_mean=False), weight
                )
                assert torch.allclose(gradient, full) == (objective is not DCLLoss)
                assert torch.allclose(full, per_pair) == (sizes[0] == sizes[1])
                if rank == 0:
                    print(f"{sizes} {objective.__name__} loss={actual.item():.10f} max_grad_error={error:.3g}")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        torch.multiprocessing.spawn(check, args=((Path(directory) / "gloo").as_uri(),), nprocs=2)
