"""CPU checks for G over two Gloo ranks and the registered pair index."""

import argparse
from collections import Counter, deque
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import random
from struct import pack
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import distributed as dist, nn
from torch import multiprocessing as mp
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from momentum_queue_g import (
    CAPACITY, DIRECTION_DOMAIN, HERE, INDEX_SHA, SHUFFLE_DOMAIN, WIDTH, WORK, ContrastiveLearningModel,
    GPairStream, GroupedPairs, KeyQueue, PairStream, atomic_checkpoint, config, directions, file_sha,
    forward_step, get_rng, joint_dcl, online_export, parameter_digest, replica_hashes, restore, set_rng,
    shuffle_order, shuffled_keys, snapshot, source_hashes, split_views, sync_bn, tensor_digest, training_step,
    update_teacher, write_json,
)
from train_public_corpus import connect

CPU = torch.device("cpu")
STEPS = 84


class EncoderFixture(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(6, 512)
        self.tied = self.linear
        self.calls = 0

    def representation(self, features, lengths):
        self.calls += 1
        hidden = self.linear(features.transpose(1, 2))
        mask = torch.arange(features.shape[-1])[None, :] < lengths[:, None]
        return (hidden * mask[:, :, None]).sum(1) / lengths[:, None]


class TrainingFixture(nn.Module):
    configure_optimizers = ContrastiveLearningModel.configure_optimizers
    forward = ContrastiveLearningModel.forward
    use_dual_heads = False

    def __init__(self):
        super().__init__()
        self.model = EncoderFixture()
        self.contrastive_projection_head = nn.Sequential(
            nn.Linear(512, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, WIDTH),
        )
        self.opt_config = config("optimizer", "underweight_ortho_0.8")
        self.opt_config["warmup_steps"] = 2000
        self.train_config = {"number_steps": 20_000}


def fixtures(dtype=torch.float32):
    torch.manual_seed(30)
    model = TrainingFixture().to(dtype=dtype)
    ddp = DistributedDataParallel(model, broadcast_buffers=False)
    teacher = deepcopy(model).requires_grad_(False)
    configured = model.configure_optimizers()
    return ddp, teacher, KeyQueue(CPU), configured["optimizer"], configured["lr_scheduler"]["scheduler"]


def fixed_batch(rank, step, dtype=torch.float64):
    rows = 9 if rank == 0 and step % 2 == 0 else 39
    rng = torch.Generator().manual_seed(30000 + 2 * step + rank)
    features = torch.randn(2 * rows, 6, 13, dtype=dtype, generator=rng)
    lengths = torch.randint(3, 14, (2 * rows,), generator=rng)
    types = torch.arange(rows) % 3
    gids = (torch.arange(rows) + 4 * rank + step) % 21
    return features, lengths, types, gids, directions(271, step, rank, rows)


def centralized(ddp, teacher, step, queue):
    batches = [fixed_batch(rank, step) for rank in (0, 1)]
    pools, query_values, labels, groups = [], [], [], []
    online, key_model = deepcopy(ddp.module), deepcopy(teacher)
    online_bn0 = None

    def pool(model, features, lengths):
        assert model.model.linear is model.model.tied
        rows = []
        for feature, length in zip(features, lengths):
            # Each row is cropped before the linear layers. This checks the fixture's masked pooling.
            rows.append(F.linear(feature[:, :length].T, model.model.linear.weight,
                                 model.model.linear.bias).mean(0))
        return torch.stack(rows)

    for features, lengths, types, gids, swap in batches:
        rows = len(gids)
        query_indices = [index + (rows if flipped else 0) for index, flipped in enumerate(swap)]
        key_indices = [index + (0 if flipped else rows) for index, flipped in enumerate(swap)]
        assert set(query_indices).isdisjoint(key_indices)
        split_f, split_l = split_views(features, lengths, swap)
        torch.testing.assert_close(split_f[0], features[query_indices])
        torch.testing.assert_close(split_f[1], features[key_indices])
        torch.testing.assert_close(split_l[0], lengths[query_indices])
        torch.testing.assert_close(split_l[1], lengths[key_indices])
        pools.append(pool(key_model, features[key_indices], lengths[key_indices]))
        query_values.append(online.contrastive_projection_head(pool(online, features[query_indices],
                                                                    lengths[query_indices])))
        if online_bn0 is None:
            online_bn0 = deepcopy(dict(online.contrastive_projection_head.named_buffers()))
        labels.append(types.tolist())
        groups.append(gids.tolist())

    def normalize(values):
        return values / values.square().sum(-1, keepdim=True).sqrt()

    sizes = [len(values) for values in labels]
    pools = torch.cat(pools)
    permutation = shuffle_order(271, step, len(pools)).tolist()
    boundaries = [0, sizes[0], len(pools)]
    projected = []
    key_bn0 = None
    for rank in (0, 1):
        positions = permutation[boundaries[rank]:boundaries[rank + 1]]
        projected.extend(normalize(key_model.contrastive_projection_head(pools[positions])).unbind())
        if rank == 0:
            key_bn0 = deepcopy(dict(key_model.contrastive_projection_head.named_buffers()))
    ordered = torch.empty_like(torch.stack(projected))
    for position, original in enumerate(permutation):
        ordered[original] = projected[position]
    current_gids = groups[0] + groups[1]
    cached, cached_gids = queue.valid()
    candidate_gids = current_gids + cached_gids.tolist()
    candidate_keys = torch.cat((ordered, cached.double()))
    local_losses, local_counts = [], []
    for rank, query_matrix in enumerate(query_values):
        counts, terms = [], []
        for index, query in enumerate(normalize(query_matrix)):
            ordinal = boundaries[rank] + index
            keep = [column for column, gid in enumerate(candidate_gids) if gid != current_gids[ordinal]]
            counts.append(len(keep))
            negatives = (candidate_keys[keep] * query).sum(1) * 10.0
            maximum = negatives.max()
            lse = maximum + (negatives - maximum).exp().sum().log()
            weight = 0.8 if labels[rank][index] == 2 else 1.0
            terms.append(lse - weight * (query * ordered[ordinal]).sum() * 10.0)
        local_losses.append(torch.stack(terms).mean())
        local_counts.append(torch.tensor(counts))
    (sum(local_losses) / 2).backward()
    return ordered, torch.tensor(current_gids), local_losses, local_counts, online, online_bn0, key_bn0


def gradient_checks(rank):
    records = []
    for step in (0, 1):
        for entries in (0, 23, CAPACITY):
            ddp, teacher, queue, _, _ = fixtures(torch.float64)
            if entries:
                generator = torch.Generator().manual_seed(70 + entries)
                keys = F.normalize(torch.randn(entries, WIDTH, generator=generator), dim=1)
                queue.append(keys, torch.arange(entries) % 37)
            keys, gids, loss_ref, counts, ref, online_bn, teacher_bn = centralized(ddp, teacher, step, queue)
            loss, negatives, current, current_gids, permutation = forward_step(
                ddp, teacher, queue, *fixed_batch(rank, step), 271, step, rank, projection_dtype=torch.float64,
            )
            assert not current.requires_grad and all(p.grad is None for p in teacher.parameters())
            assert ddp.module.model.calls == 1 and teacher.model.calls == 1
            assert torch.equal(current_gids, gids) and torch.equal(negatives, counts[rank])
            assert torch.equal(permutation.sort().values, torch.arange(len(gids)))
            torch.testing.assert_close(keys, current, atol=1e-14, rtol=1e-12)
            torch.testing.assert_close(loss_ref[rank], loss, atol=1e-12, rtol=1e-12)
            loss.backward()
            assert all(p.grad is None for p in teacher.parameters())
            gradients = {name: torch.max((parameter.grad - dict(ref.named_parameters())[name].grad).abs()).item()
                         for name, parameter in ddp.module.named_parameters()}
            assert max(gradients.values()) < 1e-11
            assert all(parameter.grad.norm() > 0 for parameter in ddp.module.model.parameters())
            sync_bn(ddp.module, teacher)
            torch.testing.assert_close(dict(ddp.module.contrastive_projection_head.named_buffers()), online_bn,
                                       atol=1e-14, rtol=1e-12)
            torch.testing.assert_close(dict(teacher.contrastive_projection_head.named_buffers()), teacher_bn,
                                       atol=1e-14, rtol=1e-12)

            teacher_before = {name: p.detach().clone() for name, p in teacher.named_parameters()}
            bn_before = deepcopy(dict(teacher.contrastive_projection_head.named_buffers()))
            online = dict(ddp.module.named_parameters())
            with torch.no_grad():
                for parameter in online.values():
                    parameter.add_(0.125)
            update_teacher(ddp.module, teacher)
            for name, value in teacher.named_parameters():
                torch.testing.assert_close(value, 0.99 * teacher_before[name] + 0.01 * online[name],
                                           atol=1e-15, rtol=1e-14)
            assert_tree(dict(teacher.contrastive_projection_head.named_buffers()), bn_before)
            records.append({
                "step": step, "rank": rank, "local_rows": len(negatives), "historical_keys": entries,
                "loss_abs_error": abs((loss_ref[rank] - loss).item()),
                "teacher_keys_max_abs_error": (keys - current).abs().max().item(),
                "gradient_max_abs_error": max(gradients.values()),
                "effective_negatives": [int(negatives.min()), int(negatives.max())],
            })

    q = torch.randn(2, WIDTH, dtype=torch.float64, requires_grad=True)
    current = torch.randn(4, WIDTH, dtype=torch.float64, requires_grad=True)
    history = torch.randn(2, WIDTH, dtype=torch.float64, requires_grad=True)
    group = torch.arange(4)
    local = group[2 * rank:2 * rank + 2]
    types = torch.zeros(2, dtype=torch.int64)
    loss, _ = joint_dcl(q, current, history, local, group, torch.tensor([1, 2]), 2 * rank, types)
    loss.backward()
    assert q.grad is not None and current.grad is None and history.grad is None
    failures = {}
    for label, local, all_gids, query in (
        ("no valid negative", torch.zeros_like(local), torch.zeros_like(group), q),
        ("missing or misaligned gid", torch.full_like(local, -1) if rank == 1 else local, group, q),
        ("nonfinite loss or keys", local, group, q if rank == 0 else q * torch.nan),
    ):
        try:
            joint_dcl(query, current, history[:0], local, all_gids, group[:0], 2 * rank, types)
        except ValueError as exc:
            assert label in str(exc), str(exc)
            failures[label] = True
        else:
            raise AssertionError(f"Unexpected successful loss: {label}")
    return records, failures


def assert_tree(left, right):
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    elif isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_tree(left[key], right[key])
    elif isinstance(left, (tuple, list)):
        assert len(left) == len(right)
        for a, b in zip(left, right):
            assert_tree(a, b)
    else:
        assert left == right


def verify_ring():
    queue = KeyQueue(CPU)
    expected = deque(maxlen=CAPACITY)
    writes = 0
    for step in range(200):
        rows = 48 if step % 2 == 0 else 78
        values = torch.arange(writes, writes + rows)
        keys = values.float()[:, None].expand(-1, WIDTH)
        queue.append(keys, values)
        expected.extend(values.tolist())
        values, gids = queue.valid()
        order = (torch.arange(queue.length) + (queue.pointer if queue.length == CAPACITY else 0)) % CAPACITY
        assert gids[order].tolist() == list(expected) and values[order, 0].int().tolist() == list(expected)
        writes += rows
    restored = KeyQueue(CPU)
    restored.load_state_dict(queue.state_dict())
    assert restored.digest() == queue.digest()
    return {"steps": 200, "writes": writes, "length": queue.length, "pointer": queue.pointer}


def restore_check(rank, directory, sources):
    def setup():
        result = fixtures()
        random.seed(170 + rank)
        np.random.seed(200 + rank)
        torch.manual_seed(2900 + rank)
        return result

    metadata = {"initialization": {"seed": 271}, "target_steps": STEPS, "wall_seconds": 240, "sources": sources}
    initial = {"step": 0, "pairs": 0, "data_digest": []}

    def train_steps(ddp, teacher, queue, optimizer, scheduler, progress, stop, save_at=None):
        for step in range(progress["step"], stop):
            f, lengths, types, gids, swap = fixed_batch(rank, step, torch.float32)
            f = f + 0.0001 * (random.random() + np.random.random() + torch.rand(()))
            teacher_before = ({name: p.detach().clone() for name, p in teacher.named_parameters()}
                              if step in (0, 63, 65) else None)
            old_pointer = queue.pointer
            if teacher_before is not None:
                (_, key), (_, key_len) = split_views(f, lengths, swap)
                reference_keys, reference_gids, _, _ = shuffled_keys(
                    deepcopy(teacher), key, key_len, gids, 271, step, rank,
                )
            loss, negatives, permutation, gradient, _ = training_step(
                ddp, teacher, queue, optimizer, scheduler, (f, lengths, types, gids, swap), 271, step, rank,
            )
            del loss, negatives
            rows = 48 if step % 2 == 0 else 78
            progress.update(step=step + 1, pairs=progress["pairs"] + rows)
            progress["data_digest"].append((tensor_digest(f, lengths, types, gids, swap),
                                            tensor_digest(permutation), queue.pointer, queue.total))
            assert gradient > 0 and all(p.grad is None for p in teacher.parameters())
            assert queue.pointer == (old_pointer + rows) % CAPACITY
            if step in (64, 65):
                assert (queue.length, queue.pointer, queue.total) == ((4080, 4080, 4080) if step == 64
                                                                    else (4096, 62, 4158))
            if teacher_before is not None:
                written = (torch.arange(rows) + old_pointer) % CAPACITY
                assert_tree(queue.keys[written], F.normalize(reference_keys, dim=1))
                assert_tree(queue.gids[written], reference_gids)
                online = dict(ddp.module.named_parameters())
                for name, target in teacher.named_parameters():
                    expected = 0.99 * teacher_before[name] + 0.01 * online[name]
                    torch.testing.assert_close(target, expected, atol=3e-8, rtol=2e-7)
            if step + 1 == save_at:
                digests = [None, None]
                dist.all_gather_object(digests, progress["data_digest"])
                saved = {**progress, "data_digest": digests}
                payload = snapshot(ddp.module, teacher, queue, optimizer, scheduler, saved, metadata, CPU)
                if rank == 0:
                    atomic_checkpoint(directory / "step-64.ckpt", payload)
                dist.barrier()

    first = setup()
    first_progress = deepcopy(initial)
    train_steps(*first, first_progress, STEPS, save_at=64)
    direct_rng = get_rng(CPU)
    direct_hashes = replica_hashes(first[0].module, first[1], first[2])
    resumed = setup()
    payload = torch.load(directory / "step-64.ckpt", map_location="cpu", weights_only=False)
    ddp, teacher, queue, optimizer, scheduler = resumed
    resumed_progress = restore(payload, ddp.module, teacher, queue, optimizer, scheduler, metadata, branch=True)
    resumed_progress["data_digest"] = resumed_progress["data_digest"][rank]
    set_rng(payload["rng"][rank], CPU)
    assert_tree(get_rng(CPU), payload["rng"][rank])
    assert payload["data_cursor"]["next_step"] == 64
    assert resumed_progress["step"] == 64 and queue.total == 4032
    for saved, current in zip(
        ("state_dict", "teacher", "queue", "optimizer", "scheduler"),
        (ddp.module, teacher, queue, optimizer, scheduler),
    ):
        assert_tree(payload[saved], current.state_dict())
    assert resumed_progress["data_digest"] == first_progress["data_digest"][:64]
    actual_orig = {name.removeprefix("model."): value for name, value in payload["state_dict"].items()
                   if name.startswith("model.")}
    train_steps(*resumed, resumed_progress, STEPS)
    for source, target in zip(first, resumed):
        a = source.module if isinstance(source, DistributedDataParallel) else source
        b = target.module if isinstance(target, DistributedDataParallel) else target
        assert_tree(a.state_dict(), b.state_dict())
    assert_tree(direct_rng, get_rng(CPU))
    assert resumed_progress["data_digest"] == first_progress["data_digest"]
    resumed_hashes = replica_hashes(ddp.module, teacher, queue)
    assert resumed_hashes == direct_hashes
    params = dict(ddp.module.model.named_parameters())
    delta = parameter_digest(params, actual_orig)
    assert delta["changed_elements"] > 0
    return {"start_step": 64, "end_step": STEPS, "bitwise_equal_cpu": True, "replicas": resumed_hashes,
            "checkpoint_sha256": file_sha(directory / "step-64.ckpt"), "queue_total": queue.total,
            "queue_length": queue.length, "queue_pointer": queue.pointer, "encoder_delta_from_step_64": delta}


def cpu_worker(rank, directory, sources):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=(directory / "gloo").as_uri(), rank=rank, world_size=2)
    try:
        cases, failures = gradient_checks(rank)
        result = {"gradient_cases": cases, "rejected": failures, "restore": restore_check(rank, directory, sources)}
        write_json(directory / f"rank-{rank}.json", result)
    finally:
        dist.destroy_process_group()


class IndexOnlyPairs(GroupedPairs):
    def __getitem__(self, offset):
        self.setup_worker()
        self.ordinals.append(offset)
        self.gids.append(self.lookup_gid(offset))
        values = np.zeros((6, 1), dtype=np.uint8)
        return {"base_seq": values, "pair_seq": values, "base_len": 1, "pair_len": 1, "pairing_type": "splice"}


def independent_ordinals(facts, seed, step, rank, orders):
    if rank == 0 and step % 2 == 0:
        bucket, width, batch = "long", 9, step // 2
    else:
        bucket, width, batch = "short", 39, 3 * (step // 2) + (0 if step % 2 == 0 else rank + 1)
    if bucket not in orders:
        generator = torch.Generator().manual_seed(seed + 10_000 + int(bucket == "short"))
        orders[bucket] = torch.randperm(facts["buckets"][bucket]["anchors"], generator=generator)
    return bucket, orders[bucket][batch * width:(batch + 1) * width].tolist()


def index_checks(index):
    facts = json.loads(index.with_suffix(".json").read_text())
    assert file_sha(index.with_suffix(".json")) == INDEX_SHA
    summary = {}
    with closing(connect(index)) as db:
        for seed in (0, 1):
            original = [PairStream(index, facts, seed, rank) for rank in (0, 1)]
            candidate = [GPairStream(index, facts, seed, rank, trace_inputs=True) for rank in (0, 1)]
            real_data = sha256()
            direction_by_type = [[0, 0] for _ in range(3)]
            for step in (0, 1):
                for rank in (0, 1):
                    old = original[rank]["train", step]
                    previous_numpy = np.random.get_state()
                    features, lengths, types, counts, _, swap, trace = candidate[rank]["train", step]
                    assert_tree(old, (features, lengths, types, counts))
                    assert_tree(previous_numpy, np.random.get_state())
                    assert tensor_digest(*old[:3]) == trace["v1_data_sha256"]
                    real_data.update(bytes.fromhex(trace["v1_data_sha256"]))
                    for kind, choice in zip(types.tolist(), swap.tolist()):
                        direction_by_type[kind][choice] += 1
            for stream in candidate:
                stream.datasets = {bucket: IndexOnlyPairs(index, bucket, len(dataset))
                                   for bucket, dataset in stream.datasets.items()}
                stream.trace_inputs = False
            queue = deque(maxlen=CAPACITY)
            orders = {}
            matched_queries = removed_positions = pairs = reverse = 0
            anchors_hash, gid_hash, directions_hash, shuffle_hash = (sha256() for _ in range(4))
            for step in range(STEPS):
                current = []
                for rank, stream in enumerate(candidate):
                    bucket, ordinals = independent_ordinals(facts, seed, step, rank, orders)
                    for dataset in stream.datasets.values():
                        dataset.ordinals = []
                    *_, gids, swap, _ = stream["train", step]
                    assert stream.datasets[bucket].ordinals == ordinals
                    expected = [
                        db.execute("SELECT gid FROM native WHERE nid=?",
                                   db.execute("SELECT nid FROM anchor WHERE bucket=? AND ordinal=?",
                                              (bucket, ordinal)).fetchone()).fetchone()[0]
                        for ordinal in ordinals
                    ]
                    assert gids.tolist() == expected
                    expected_swap = [
                        int.from_bytes(sha256(DIRECTION_DOMAIN + pack("<QQQQ", seed, step, rank, row)).digest(),
                                       "big") % 2
                        for row in range(len(ordinals))
                    ]
                    assert swap.tolist() == expected_swap
                    anchors_hash.update(np.asarray(ordinals, dtype="<i8").tobytes())
                    gid_hash.update(np.asarray(expected, dtype="<i8").tobytes())
                    directions_hash.update(bytes(expected_swap))
                    current.extend(expected)
                    reverse += sum(expected_swap)
                rng_before = torch.get_rng_state()
                permutation = shuffle_order(seed, step, len(current))
                digest = sha256(SHUFFLE_DOMAIN + pack("<QQ", seed, step)).digest()
                expected_perm = torch.randperm(len(current), generator=torch.Generator().manual_seed(
                    int.from_bytes(digest[:8], "little")))
                assert torch.equal(permutation, expected_perm)
                assert torch.equal(rng_before, torch.get_rng_state())
                shuffle_hash.update(np.asarray(permutation.tolist(), dtype="<i8").tobytes())
                multiplicities = Counter([*queue, *current])
                removed = [multiplicities[gid] - 1 for gid in current]
                pairs += len(current)
                matched_queries += sum(count > 0 for count in removed)
                removed_positions += sum(removed)
                queue.extend(current)
            assert pairs == 5292
            assert (matched_queries, removed_positions) == ((518, 623) if seed == 0 else (544, 631))
            summary[str(seed)] = {
                "steps_index_only": STEPS, "pairs": pairs, "matched_queries": matched_queries,
                "extra_negative_positions_removed": removed_positions, "reverse_directions": reverse,
                "anchor_ordinals_sha256": anchors_hash.hexdigest(), "gid_sha256": gid_hash.hexdigest(),
                "directions_sha256": directions_hash.hexdigest(), "shuffle_sha256": shuffle_hash.hexdigest(),
                "real_masked_steps": [0, 1], "v1_data_sha256": real_data.hexdigest(),
                "real_directions_by_type": direction_by_type,
            }
    return summary


def export_check(directory):
    torch.manual_seed(0)
    model_cfg = config("model", "mamba_deep")
    projector_cfg = config("projector", "default_512")
    optimizer_cfg = config("optimizer", "underweight_ortho_0.8")
    optimizer_cfg["warmup_steps"] = 2000
    train_cfg = config("train", "a100_ssm_512_6_deep_only_cl_ablation")
    model = ContrastiveLearningModel(model_cfg, projector_cfg, optimizer_cfg, train_cfg)
    teacher = deepcopy(model).requires_grad_(False)
    assert_tree(model.state_dict(), teacher.state_dict())
    optimizer = model.configure_optimizers()["optimizer"]
    encoder_parameters = dict(model.model.named_parameters())
    trainable = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert trainable == {id(p) for p in model.parameters()}
    assert not trainable.intersection(id(p) for p in teacher.parameters())
    assert all(p.requires_grad for p in encoder_parameters.values())
    assert sum(p.numel() for p in encoder_parameters.values()) == 10_179_072
    digest = parameter_digest(encoder_parameters)
    export = online_export(model, 0, digest)
    assert all(name.startswith("model.") for name in export["state_dict"])
    path = directory / "encoder.pt"
    atomic_checkpoint(path, export)
    import sys

    sys.path.insert(0, str(HERE / "evaluation"))
    from embed_encoder import load_encoder

    restored, info = load_encoder(path)
    assert info["encoder_sha256"] == digest["sha256"]
    assert_tree(model.model.state_dict(), restored.state_dict())
    return {"online_key_count": len(export["state_dict"]), "optimizer_parameter_tensors": len(trainable),
            "initial_state_tensors": len(model.state_dict()), "loader_info": info}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=WORK / "repro/public-corpus/pair-index.sqlite3")
    args = parser.parse_args()
    torch.set_num_threads(1)
    sources = source_hashes()
    with TemporaryDirectory(prefix="orthrus-g-cpu-") as folder:
        directory = Path(folder)
        mp.spawn(cpu_worker, args=(directory, sources), nprocs=2, join=True)
        result = {
            "status": "passed", "backend": "cpu-gloo", "torch_version": str(torch.__version__),
            "sources": {**sources, Path(__file__).name: file_sha(Path(__file__))},
            "ranks": [json.loads((directory / f"rank-{rank}.json").read_text()) for rank in (0, 1)],
            "queue_multiple_wraps": verify_ring(), "online_export": export_check(directory),
            "index_manifest_sha256": INDEX_SHA, "registered_index": index_checks(args.index),
        }
        args.out.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.out, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
