"""Check the staged H reduction with FP64 projected pairs and two CPU ranks."""

import argparse
from datetime import timedelta
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch import distributed as dist, nn
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from check_gather import central
import differentiable_gather
from global_query_mean import GlobalQueryMeanDCL
import single_logsumexp
from single_logsumexp import SingleLogSumExpDCL
from train import write_json


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PARTITIONS = ((9, 39), (39, 9), (24, 24), (39, 39))
SEED = 6817
TOLERANCE = 1e-12


def close(actual, expected, tolerance=TOLERANCE):
    assert torch.isfinite(actual).all() and torch.isfinite(expected).all()
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)


def cpu_guard_check():
    invalid = torch.empty(2, 8, device="meta")
    try:
        GlobalQueryMeanDCL(ortho_weight=0.8)(invalid, invalid)
    except ValueError as error:
        assert "CPU projections only" in str(error)
    else:
        raise AssertionError("H accepted inputs outside its CPU staging scope.")


def check_partition(rank, model, inputs, types, sizes, objective, global_mean):
    local = inputs.split(sizes, dim=1)[rank]
    local_types = types.split(sizes)[rank]
    model.zero_grad(set_to_none=True)
    encoded = model(local)
    encoded.retain_grad()
    with (patch.object(differentiable_gather, "gather_batch_sizes",
                       wraps=differentiable_gather.gather_batch_sizes) as forward_sizes,
          patch.object(single_logsumexp, "gather_batch_sizes",
                       wraps=single_logsumexp.gather_batch_sizes) as direction_sizes):
        value, metrics = objective(*encoded.unbind(0), pairing_types=local_types)
        assert (forward_sizes.call_count, direction_sizes.call_count) == (1, 2)
    value.backward()
    rank_average = value.detach().clone()
    dist.all_reduce(rank_average)
    rank_average /= 2

    weight = model.module.weight.detach().clone().requires_grad_()
    all_encoded = F.linear(inputs, weight)
    expected = central(all_encoded, sizes, types, stop_keys=False, joint=True, rank_mean=not global_mean)
    expected_parameter, expected_views = torch.autograd.grad(expected, (weight, all_encoded))
    expected_local = expected_views.split(sizes, dim=1)[rank]
    actual_parameter = model.module.weight.grad.detach().clone()
    actual_local = encoded.grad.detach() / 2
    close(rank_average, expected)
    close(actual_parameter, expected_parameter)
    close(actual_local, expected_local)

    assert metrics["mean_loss"] == value.item()
    if global_mean:
        assert metrics["global_pair_count"] == sum(sizes)
        assert metrics["ddp_loss_scale"] == 2 * sizes[rank] / sum(sizes)
    evidence = {
        "rank_average_loss": rank_average.item(),
        "backward_scalar": value.item(),
        "unscaled_local_mean_loss": metrics.get("unscaled_local_mean_loss", value.item()),
        "ddp_loss_scale": metrics.get("ddp_loss_scale", 1.0),
        "positive_local_mean": metrics["positive_loss"],
        "negative_local_mean": metrics["negative_loss"],
        "central_loss_max_error": (rank_average - expected).abs().item(),
        "ddp_parameter_gradient_max_error": (actual_parameter - expected_parameter).abs().max().item(),
        "local_view_gradient_divided_by_two_max_error": (actual_local - expected_local).abs().max().item(),
        "size_collectives": {"paired_gather": forward_sizes.call_count, "loss_directions": direction_sizes.call_count},
    }
    return rank_average, actual_parameter, actual_local, metrics, evidence


def distributed_check(rank, rendezvous, output):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=rendezvous,
                            timeout=timedelta(seconds=60))
    try:
        torch.manual_seed(SEED)
        model = DistributedDataParallel(nn.Linear(12, 8, bias=False).double())
        fixed_inputs = {count: torch.randn(2, count, 12, dtype=torch.float64) for count in (48, 78)}
        b = SingleLogSumExpDCL(temperature=0.1, ortho_weight=0.8)
        h = GlobalQueryMeanDCL(temperature=0.1, ortho_weight=0.8)
        assert torch.equal(b.pairing_weights, h.pairing_weights)
        layouts = []
        fixed_h = None

        for sizes in PARTITIONS:
            count = sum(sizes)
            inputs = fixed_inputs[count]
            types = (torch.arange(count) % 5 < 2).long() + 1
            b_loss, b_param, b_local, b_metrics, b_receipt = check_partition(rank, model, inputs, types, sizes, b, False)
            h_loss, h_param, h_local, h_metrics, h_receipt = check_partition(rank, model, inputs, types, sizes, h, True)
            assert h_metrics["unscaled_local_mean_loss"] == b_metrics["mean_loss"]
            assert h_receipt["backward_scalar"] == b_receipt["backward_scalar"] * h_receipt["ddp_loss_scale"]
            for name in b_metrics.keys() - {"mean_loss"}:
                assert b_metrics[name] == h_metrics[name]

            if sizes[0] == sizes[1]:
                for actual, expected in ((h_loss, b_loss), (h_param, b_param), (h_local, b_local)):
                    close(actual, expected, tolerance=0)
            else:
                assert not torch.allclose(h_param, b_param, atol=TOLERANCE, rtol=TOLERANCE)

            gathered = [None, None]
            dist.all_gather_object(gathered, {"audit": {"B": b_receipt, "H": h_receipt}, "view_gradient": h_local})
            ordered_h = torch.cat([entry["view_gradient"] for entry in gathered], dim=1)
            if count == 48:
                comparison = (h_loss, h_param, ordered_h)
                if fixed_h is None:
                    fixed_h = comparison
                for actual, expected in zip(comparison, fixed_h, strict=True):
                    close(actual, expected)
            layouts.append({"rank_pair_counts": sizes, "global_ortholog_pairs": (types == 2).sum().item(),
                            "by_rank": [entry["audit"] for entry in gathered]})

        assert not torch.cuda.is_initialized()
        if rank == 0:
            write_json(output, {"backend": "gloo", "dtype": "float64", "torch_version": str(torch.__version__),
                                "seed": SEED, "atol": TOLERANCE, "rtol": TOLERANCE, "layouts": layouts,
                                "h_agrees_across_all_three_fixed_48_pair_partitions": True,
                                "equal_size_h_and_b_bitwise_equal": True,
                                "cpu_guard_checked": True, "cuda_initialized": False})
    finally:
        dist.destroy_process_group()


def verify_pins():
    verified = {}
    for line in (HERE / "source-pins.sha256").read_text().splitlines():
        expected, name = line.split(maxsplit=1)
        if sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Pinned source changed: {name}")
        verified[name] = expected
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().parent != HERE or args.out.exists():
        parser.error("Choose a fresh receipt path in the isolated staging directory.")
    torch.set_num_threads(1)
    result = {"scope": "isolated CPU reference", "status": "failed"}
    try:
        result["pinned_sources"] = verify_pins()
        cpu_guard_check()
        with TemporaryDirectory(dir=HERE) as temporary:
            folder = Path(temporary)
            child_receipt = folder / "gloo.json"
            torch.multiprocessing.spawn(distributed_check,
                                        args=((folder / "rendezvous").as_uri(), child_receipt), nprocs=2)
            result["objective"] = json.loads(child_receipt.read_text())
        assert result["pinned_sources"] == verify_pins()
    except Exception as error:
        result["failure"] = str(error)
        write_json(args.out, result)
        raise
    result["status"] = "passed"
    write_json(args.out, result)
    print("H CPU reference passed on 9/39, 39/9, 24/24 and 39/39 rank partitions.", flush=True)


if __name__ == "__main__":
    main()
