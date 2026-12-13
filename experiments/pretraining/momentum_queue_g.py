"""Independent Orthrus G trial using a momentum teacher and a FIFO of keys."""

import argparse
from copy import deepcopy
from datetime import timedelta
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import resource
import signal
from struct import pack
from time import monotonic

import numpy as np
import torch
from torch import distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel

from train import (
    PAIR_BATCH_SIZES, WORK, WORLD_SIZE, ContrastiveLearningModel, IndexedPairs, PairStream,
    atomic_checkpoint, audit, config, index_registry, loader, parameter_digest,
    pl, timestamp, write_json,
)

HERE = Path(__file__).resolve().parent
PROTOCOL_SHA = "28b8e73dafc10268f3c7b1063aca2c9e200aa1255639f27440b8abf453f121cf"
INDEX_SHA = "d2f91e33f84822f6a35ec2a4d4a2321d52919bb43c14f6873279a337fb8ed783"
MOMENTUM = 0.99
CAPACITY = 4096
WIDTH = 128
TEMPERATURE = 0.1
DIRECTION_DOMAIN = b"orthrus-g-direction-v1\x00"
SHUFFLE_DOMAIN = b"orthrus-g-shuffle-v1\x00"


def file_sha(path):
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_hashes():
    manifest = HERE / "baseline-sources.sha256"
    hashes = {}
    for record in manifest.read_text().splitlines():
        expected, path = record.split()
        if file_sha(WORK / path) != expected:
            raise RuntimeError(f"Frozen B0 source changed: {path}")
        hashes[path] = expected
    if file_sha(HERE / "G-protocol.md") != PROTOCOL_SHA:
        raise RuntimeError("The registered G protocol has changed")
    return {**hashes, "baseline-sources.sha256": file_sha(manifest), "G-protocol.md": PROTOCOL_SHA,
            Path(__file__).name: file_sha(Path(__file__))}


def directions(seed, step, rank, rows):
    return torch.tensor([
        bool(sha256(DIRECTION_DOMAIN + pack("<QQQQ", seed, step, rank, row)).digest()[-1] & 1)
        for row in range(rows)
    ])


def shuffle_order(seed, step, rows):
    digest = sha256(SHUFFLE_DOMAIN + pack("<QQ", seed, step)).digest()
    generator = torch.Generator().manual_seed(int.from_bytes(digest[:8], "little"))
    return torch.randperm(rows, generator=generator)


class GroupedPairs(IndexedPairs):
    def lookup_gid(self, offset):
        row = self.index.execute(
            "SELECT n.gid FROM anchor a JOIN native n ON n.nid=a.nid WHERE a.bucket=? AND a.ordinal=?",
            (self.bucket, offset),
        ).fetchone()
        if row is None or not isinstance(row[0], int) or row[0] < 0:
            raise ValueError(f"Missing or invalid gid for {self.bucket} anchor {offset}")
        return row[0]

    def __getitem__(self, offset):
        self.setup_worker()
        gid = self.lookup_gid(offset)
        pair = super().__getitem__(offset)
        self.gids.append(gid)
        return pair


class GPairStream(PairStream):
    def __init__(self, index, facts, seed, rank, trace_inputs=False):
        super().__init__(index, facts, seed, rank)
        self.datasets = {bucket: GroupedPairs(index, bucket, len(dataset))
                         for bucket, dataset in self.datasets.items()}
        self.trace_inputs = trace_inputs

    def __getitem__(self, key):
        for dataset in self.datasets.values():
            dataset.gids = []
        features, lengths, types, counts = super().__getitem__(key)
        gids = torch.tensor([gid for dataset in self.datasets.values() for gid in dataset.gids],
                            dtype=torch.int64)
        if gids.shape != types.shape:
            raise RuntimeError("Expected exactly one gid per pair")
        swap = directions(self.seed, key[1], self.rank, len(gids))
        trace = {"gid_sha256": tensor_digest(gids), "direction_sha256": tensor_digest(swap)}
        if self.trace_inputs:
            trace["v1_data_sha256"] = tensor_digest(features, lengths, types)
        return features, lengths, types, counts, gids, swap, trace


def tensor_digest(*tensors):
    digest = sha256()
    for tensor in tensors:
        value = tensor.detach().cpu().contiguous()
        digest.update(str((value.shape, value.dtype)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def split_views(features, lengths, swap):
    rows = swap.numel()
    original = torch.arange(rows, device=features.device)
    flipped = swap.to(dtype=torch.int64) * rows
    order = torch.cat((original + flipped, original + rows - flipped))
    return features.index_select(0, order).chunk(2), lengths.index_select(0, order).chunk(2)


def gather_rows(value, sizes):
    padded = value.new_zeros((max(sizes), *value.shape[1:]))
    padded[:len(value)].copy_(value)
    gathered = [torch.empty_like(padded) for _ in sizes]
    dist.all_gather(gathered, padded)
    return torch.cat([item[:size] for item, size in zip(gathered, sizes)])


@torch.no_grad()
def shuffled_keys(teacher, features, lengths, gids, seed, step, rank):
    count = torch.tensor([len(gids)], device=gids.device)
    counts = [torch.empty_like(count) for _ in range(WORLD_SIZE)]
    dist.all_gather(counts, count)
    sizes = torch.cat(counts).tolist()
    offset = sum(sizes[:rank])
    pooled = teacher.model.representation(features, lengths)
    all_pooled = gather_rows(pooled, sizes)
    permutation_cpu = shuffle_order(seed, step, sum(sizes))
    permutation = permutation_cpu.to(gids.device)
    shuffled = all_pooled.index_select(0, permutation[offset:offset + sizes[rank]])
    projected = teacher.contrastive_projection_head(shuffled)
    ordered = gather_rows(projected, sizes).index_select(0, permutation.argsort())
    return ordered, gather_rows(gids, sizes), offset, permutation_cpu


class KeyQueue:
    def __init__(self, device):
        self.keys = torch.zeros(CAPACITY, WIDTH, dtype=torch.float32, device=device)
        self.gids = torch.full((CAPACITY,), -1, dtype=torch.int64, device=device)
        self.length = self.pointer = self.total = 0

    def valid(self):
        return self.keys[:self.length], self.gids[:self.length]

    @torch.no_grad()
    def append(self, keys, gids):
        rows = len(gids)
        if keys.shape != (rows, WIDTH) or rows > CAPACITY or keys.dtype != self.keys.dtype:
            raise ValueError("Unexpected teacher key batch for the FIFO")
        first = min(rows, CAPACITY - self.pointer)
        end = self.pointer + first
        self.keys[self.pointer:end].copy_(keys[:first])
        self.gids[self.pointer:end].copy_(gids[:first])
        self.keys[:rows - first].copy_(keys[first:])
        self.gids[:rows - first].copy_(gids[first:])
        self.total += rows
        self.length = min(CAPACITY, self.total)
        self.pointer = self.total % CAPACITY

    def state_dict(self):
        return dict(keys=self.keys, gids=self.gids, length=self.length, pointer=self.pointer, total=self.total)

    def load_state_dict(self, state):
        total, length, pointer = (state[key] for key in ("total", "length", "pointer"))
        keys, gids = state["keys"], state["gids"]
        if (
            any(type(value) is not int for value in (total, length, pointer)) or total < 0
            or length != min(CAPACITY, total) or pointer != total % CAPACITY
            or keys.dtype != self.keys.dtype or gids.dtype != self.gids.dtype
            or keys.shape != self.keys.shape or gids.shape != self.gids.shape
            or not torch.isfinite(keys).all() or not (gids[:length] >= 0).all()
            or not (gids[length:] == -1).all()
        ):
            raise ValueError("Invalid saved G FIFO state")
        self.keys.copy_(keys)
        self.gids.copy_(gids)
        self.total, self.length, self.pointer = total, length, pointer

    def digest(self):
        return tensor_digest(self.keys, self.gids, torch.tensor([self.length, self.pointer, self.total]))


def joint_dcl(queries, current, history, local_gids, current_gids, history_gids, offset, types):
    """DCL on normalized projections, keeping gradients only on local queries."""
    keys = torch.cat((current.detach(), history.detach()))
    key_gids = torch.cat((current_gids, history_gids))
    positions = offset + torch.arange(len(local_gids), device=local_gids.device)
    similarities = queries @ keys.T / TEMPERATURE
    positive = similarities.gather(1, positions[:, None]).squeeze(1)
    allowed = local_gids[:, None] != key_gids[None, :]
    allowed.scatter_(1, positions[:, None], False)
    negative_counts = allowed.sum(1)
    negatives = similarities.masked_fill(~allowed, -torch.inf)
    weights = torch.where(types == 2, positive.new_tensor(0.8), positive.new_tensor(1.0))
    loss = (-weights * positive + negatives.logsumexp(dim=1)).mean()
    failure = torch.stack((
        (local_gids < 0).any() | (key_gids < 0).any() | (local_gids != current_gids[positions]).any(),
        (negative_counts == 0).any(),
        ~torch.isfinite(loss) | ~torch.isfinite(keys).all(),
    )).to(torch.int32)
    dist.all_reduce(failure, op=dist.ReduceOp.MAX)
    if any(failed := failure.tolist()):
        reasons = ("missing or misaligned gid", "no valid negative", "nonfinite loss or keys")
        raise ValueError(", ".join(reason for reason, error in zip(reasons, failed) if error))
    return loss, negative_counts


@torch.no_grad()
def update_teacher(online, teacher):
    source = dict(online.named_parameters())
    target = dict(teacher.named_parameters())
    if source.keys() != target.keys():
        raise ValueError("Online and teacher parameter names differ")
    names = [name for name, parameter in source.items() if parameter.is_floating_point()]
    parameters = [target[name] for name in names]
    torch._foreach_mul_(parameters, MOMENTUM)
    torch._foreach_add_(parameters, [source[name] for name in names], alpha=1 - MOMENTUM)


@torch.no_grad()
def sync_bn(*models):
    for model in models:
        for module in model.contrastive_projection_head.modules():
            if isinstance(module, torch.nn.BatchNorm1d):
                dist.broadcast(module.running_mean, src=0)
                dist.broadcast(module.running_var, src=0)
                dist.broadcast(module.num_batches_tracked, src=0)


def forward_step(ddp, teacher, queue, features, lengths, types, gids, swap, seed, step, rank,
                 projection_dtype=torch.float32):
    (query, key), (query_len, key_len) = split_views(features, lengths, swap)
    projected, current_gids, offset, permutation = shuffled_keys(
        teacher, key, key_len, gids, seed, step, rank,
    )
    queries = ddp(query, query_len)["global"]
    # Disable autocast for both normalization and the matrix product.
    with torch.autocast(device_type=queries.device.type, enabled=False):
        queries = F.normalize(queries.to(projection_dtype), dim=1)
        current = F.normalize(projected.to(projection_dtype), dim=1)
        history, history_gids = queue.valid()
        loss, negatives = joint_dcl(
            queries, current, history.to(projection_dtype), gids, current_gids, history_gids, offset, types,
        )
    return loss, negatives, current, current_gids, permutation


def training_step(ddp, teacher, queue, optimizer, scheduler, batch, seed, step, rank,
                  autocast=False, clipnorm=5.0, report_grad=True):
    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=batch[0].device.type, dtype=torch.bfloat16, enabled=autocast):
        loss, negatives, current, gids, permutation = forward_step(
            ddp, teacher, queue, *batch, seed, step, rank,
        )
    loss.backward()
    encoder_grad = None
    if report_grad:
        gradients = [parameter.grad.detach().norm() for parameter in ddp.module.model.parameters()
                     if parameter.grad is not None]
        encoder_grad = torch.stack(gradients).norm().item() if gradients else 0.0
        if not math.isfinite(encoder_grad) or not encoder_grad > 0:
            raise RuntimeError(f"Invalid online encoder gradient at step {step + 1}: {encoder_grad}")
    full_grad = torch.nn.utils.clip_grad_norm_(ddp.parameters(), clipnorm, error_if_nonfinite=True)
    optimizer.step()
    scheduler.step()
    update_teacher(ddp.module, teacher)
    queue.append(current, gids)
    sync_bn(ddp.module, teacher)
    return loss.detach(), negatives, permutation, encoder_grad, full_grad


def get_rng(device):
    return {
        "python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
    }


def set_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["cuda"], device)


def snapshot(model, teacher, queue, optimizer, scheduler, progress, metadata, device, encoder=None):
    per_rank_rng = [None] * WORLD_SIZE
    dist.all_gather_object(per_rank_rng, get_rng(device))
    step = progress["step"]
    return {
        "state_dict": model.state_dict(), "teacher": teacher.state_dict(), "queue": queue.state_dict(),
        "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
        "progress": progress.copy(), "metadata": metadata, "rng": per_rank_rng,
        "global_step": step, "data_cursor": {"algorithm": "pair-stream-v1", "next_step": step,
                                             "seed": metadata["initialization"]["seed"]},
        "encoder": encoder,
    }


def restore(payload, model, teacher, queue, optimizer, scheduler, metadata, branch=False):
    current = payload["metadata"].copy()
    if branch:
        for key in ("target_steps", "wall_seconds"):
            current[key] = metadata[key]
    if current != metadata:
        raise ValueError("Checkpoint metadata or sources differ from this G run")
    step = payload["global_step"]
    expected_pairs = (step // 2) * 126 + (step % 2) * 48
    progress = payload["progress"].copy()
    if (
        type(step) is not int or not 0 <= step <= metadata["target_steps"]
        or (branch and step == metadata["target_steps"])
        or not step == progress["step"] == payload["scheduler"]["last_epoch"]
        or payload["data_cursor"] != {"algorithm": "pair-stream-v1", "next_step": step,
                                      "seed": metadata["initialization"]["seed"]}
        or len(payload["rng"]) != WORLD_SIZE
        or not expected_pairs == payload["queue"]["total"] == progress["pairs"]
    ):
        raise ValueError("Checkpoint step, data cursor, optimizer schedule or FIFO count differs")
    model.load_state_dict(payload["state_dict"], strict=True)
    teacher.load_state_dict(payload["teacher"], strict=True)
    optimizer.load_state_dict(payload["optimizer"])
    scheduler.load_state_dict(payload["scheduler"])
    queue.load_state_dict(payload["queue"])
    for module in (model, teacher):
        for name, counter in module.named_buffers():
            if name.endswith("num_batches_tracked") and counter.item() != step:
                raise ValueError("Projector BatchNorm counter and checkpoint step differ")
    parameters = [param for group in optimizer.param_groups for param in group["params"]]
    states = optimizer.state
    if step and (len(states) != len(parameters) or any(states[p]["step"].item() != step for p in parameters)):
        raise ValueError("AdamW state and checkpoint step differ")
    if not step and states:
        raise ValueError("Initial G checkpoint has nonempty AdamW state")
    if branch:
        for name in ("elapsed_seconds", "startup_seconds", "train_seconds", "data_seconds", "checkpoint_seconds"):
            progress[name] = 0.0
    return progress


def online_export(model, step, encoder):
    return {"state_dict": {"model." + name: value for name, value in model.model.state_dict().items()},
            "global_step": step, "encoder": encoder}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=WORK / "repro/public-corpus/pair-index.sqlite3")
    parser.add_argument("--out", type=Path, required=True)
    restore_source = parser.add_mutually_exclusive_group()
    restore_source.add_argument("--resume", action="store_true")
    restore_source.add_argument("--parent", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--snapshot-step", type=int, action="append", default=[])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--trace-inputs", action="store_true")
    args = parser.parse_args()
    if (not 0 < args.steps <= 20_000 or not 0 <= args.seed < 2**31
        or not math.isfinite(args.seconds) or args.seconds <= 10
        or min(args.save_every, args.workers) < 1
        or any(not 0 <= step <= args.steps for step in args.snapshot_step)):
        parser.error("Invalid step, seed, wall limit, snapshot step, checkpoint interval or worker count")
    return args


def replica_hashes(model, teacher, queue):
    local = {
        "encoder": parameter_digest(dict(model.model.named_parameters()))["sha256"],
        "online": parameter_digest(dict(model.state_dict()))["sha256"],
        "teacher": parameter_digest(dict(teacher.state_dict()))["sha256"],
        "queue": queue.digest(),
    }
    replicas = [None] * WORLD_SIZE
    dist.all_gather_object(replicas, local)
    if any(replica != local for replica in replicas):
        raise RuntimeError(f"G rank replicas diverged: {replicas}")
    return replicas


def main():
    launched = monotonic()
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != WORLD_SIZE:
        raise RuntimeError("Launch with torchrun --standalone --nproc-per-node=2")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        train(args, rank, device, launched)
    finally:
        dist.destroy_process_group()


def train(args, rank, device, launched):
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        run_lock = (args.out / ".training.lock").open("a")
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dist.barrier()
    manifest = args.out / "run.json"
    if args.resume != manifest.is_file() or (args.out / "final.ckpt").exists():
        raise RuntimeError("Choose a new G output directory or resume an unfinished G run")

    prepared = args.index.with_suffix(".json").read_bytes()
    facts = json.loads(prepared)
    if sha256(prepared).hexdigest() != INDEX_SHA or facts["smoke_only"]:
        raise RuntimeError("The pair index does not match the registered G corpus")
    if rank == 0:
        live, planned = audit(Path(facts["corpus_root"]))
        if not live["complete"] or any(
            live[key] != facts["corpus_audit"][key] for key in ("plan_sha256", "shard_receipts_sha256")
        ) or index_registry(args.index) != planned:
            raise RuntimeError("The pair index does not match the audited full corpus")

    pl.seed_everything(args.seed)
    model_cfg = config("model", "mamba_deep")
    projector_cfg = config("projector", "default_512")
    train_cfg = config("train", "a100_ssm_512_6_deep_only_cl_ablation")
    train_cfg["split_by_length"] = False
    optimizer_cfg = config("optimizer", "underweight_ortho_0.8")
    optimizer_cfg["warmup_steps"] = 2000
    model = ContrastiveLearningModel(model_cfg, projector_cfg, optimizer_cfg, train_cfg)
    origin = {name: param.detach().clone() for name, param in model.model.named_parameters()}
    initial = parameter_digest(dict(model.model.named_parameters()))
    metadata = {
        "method": "G", "index": str(args.index.resolve()), "index_manifest_sha256": INDEX_SHA,
        "corpus_audit": facts["corpus_audit"], "scope": "Natural reference isoforms and TOGA ortholog projections",
        "initialization": {"type": "from_scratch", "seed": args.seed},
        "initial_encoder_sha256": initial["sha256"], "sources": source_hashes(),
        "model": model_cfg, "projector": projector_cfg,
        "optimizer": {"type": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, **optimizer_cfg},
        "scheduler": {"type": "SequentialLR", "linear_start_factor": 0.1,
                      "warmup_steps": 2000, "cosine_steps": train_cfg["number_steps"] - 2000},
        "loss": {"type": "momentum_queue_dcl", "temperature": TEMPERATURE, "ortho_weight": 0.8,
                 "momentum": MOMENTUM, "queue_capacity": CAPACITY, "rank_reduction": "equal_local_means"},
        "data": {"algorithm": "pair-stream-v1", "batch_sizes": PAIR_BATCH_SIZES,
                 "rank_0": "alternating long then short", "rank_1": "short"},
        "g": {"loss_and_queue_dtype": "float32",
                 "direction_domain": DIRECTION_DOMAIN.hex(), "shuffle_domain": SHUFFLE_DOMAIN.hex()},
        "world_size": WORLD_SIZE, "precision": "bf16 autocast",
        "torch_version": str(torch.__version__), "target_steps": args.steps, "wall_seconds": args.seconds,
    }
    if args.resume:
        old = json.loads(manifest.read_text())
        if any(old.get(key) != value for key, value in metadata.items()):
            raise ValueError("Resume settings differ from the G run manifest")

    model.to(device)
    ddp = DistributedDataParallel(model, device_ids=[rank], broadcast_buffers=False)
    teacher = deepcopy(model).requires_grad_(False)
    queue = KeyQueue(device)
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    state = dict(
        step=0, elapsed_seconds=0.0, startup_seconds=0.0, checkpoint_seconds=0.0,
        train_seconds=0.0, data_seconds=0.0, pairs=0, nt=0, ortho=0, directions=[[0, 0] for _ in range(3)],
    )
    parent = None
    source = args.parent if args.parent is not None else args.out / "latest.ckpt"
    resumed = args.resume or args.parent is not None
    if resumed:
        payload = torch.load(source, map_location="cpu", weights_only=False)
        state = restore(payload, model, teacher, queue, optimizer, scheduler, metadata, args.parent is not None)
        saved_rng = payload["rng"][rank]
        if args.parent is not None:
            parent = {"checkpoint": str(source.resolve()), "sha256": file_sha(source), "step": state["step"]}
        del payload

    stream = GPairStream(args.index, facts, args.seed, rank, trace_inputs=args.trace_inputs)
    batches = loader(stream, "train", state["step"], args.steps, args.workers, rank, args.seed)
    if resumed:
        set_rng(saved_rng, device)
    base_elapsed = state["elapsed_seconds"]
    start_step = state["step"]
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def log(record):
        if rank == 0:
            record = {**record, "time_utc": timestamp(), "pid": os.getpid()}
            print(json.dumps(record, allow_nan=False), flush=True)
            write_json(args.out / "heartbeat.json", record)
            with (args.out / "metrics.jsonl").open("a") as output:
                print(json.dumps(record, allow_nan=False), file=output)

    def save(name, encoder=None):
        started = monotonic()
        state["elapsed_seconds"] = base_elapsed + started - launched
        payload = snapshot(model, teacher, queue, optimizer, scheduler, state, metadata, device, encoder)
        if rank == 0:
            atomic_checkpoint(args.out / name, payload)
        dist.barrier()
        state["checkpoint_seconds"] += monotonic() - started

    replicas = replica_hashes(model, teacher, queue)
    loaded = replicas[rank]["encoder"]
    if rank == 0 and not args.resume:
        write_json(manifest, {**metadata, "created_at": timestamp(), "pid": os.getpid(), "parent": parent})
    state["startup_seconds"] += monotonic() - launched
    log({"status": "starting", "step": start_step, "initial_encoder_sha256": initial["sha256"],
         "loaded_encoder_sha256": loaded, "replicas": replicas, "startup_seconds": state["startup_seconds"]})
    if not args.resume:
        save("latest.ckpt")
    if start_step in args.snapshot_step and not (args.out / f"step-{start_step:05d}.ckpt").exists():
        save(f"step-{start_step:05d}.ckpt")

    stop_reason = "target_steps"
    last_encoder_grad = None
    while state["step"] < args.steps:
        started = monotonic()
        step = state["step"] + 1
        try:
            features, lengths, types, counts, gids, swap, trace = next(batches)
            data_seconds = monotonic() - started
            direction_counts = torch.bincount(types * 2 + swap, minlength=6).tolist()
            batch = tuple(value.to(device, non_blocking=True) for value in (features, lengths, types, gids, swap))
            report = step <= 3 or step % 20 == 0 or step == args.steps
            loss, negatives, shuffle, gradient, full_grad = training_step(
                ddp, teacher, queue, optimizer, scheduler, batch, args.seed, step - 1, rank,
                autocast=True, report_grad=report, clipnorm=optimizer_cfg["clipnorm"],
            )
            if gradient is not None:
                last_encoder_grad = gradient
            local = torch.tensor([loss.item(), counts["pairs"], counts["nt"], counts["ortho"], *direction_counts],
                                 device=device, dtype=torch.float64)
            dist.all_reduce(local)
            total_loss, pairs, nt, ortho, *global_directions = local.tolist()
            rank_stats = {"seconds": monotonic() - started, "data_seconds": data_seconds,
                          "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                          "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20,
                          "host_max_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
                          "trace": trace, "negative_counts": negatives.tolist()}
            stats = [None] * WORLD_SIZE
            dist.all_gather_object(stats, rank_stats)
        except Exception as exc:
            log({"status": "failed", "step": step, "error": str(exc)})
            raise
        state.update(step=step, pairs=state["pairs"] + int(pairs), nt=state["nt"] + int(nt),
                     ortho=state["ortho"] + int(ortho))
        state["train_seconds"] += max(item["seconds"] for item in stats)
        state["data_seconds"] += max(item["data_seconds"] for item in stats)
        for kind, totals in enumerate(state["directions"]):
            for side in (0, 1):
                totals[side] += int(global_directions[2 * kind + side])
        log({"status": "training", **state, "elapsed_seconds": base_elapsed + monotonic() - launched,
             "loss_mean_ranks": total_loss / WORLD_SIZE, "encoder_grad_l2": last_encoder_grad,
             "full_grad_l2": full_grad.item(), "lr": scheduler.get_last_lr(), "rank_steps": stats,
             "shuffle_sha256": tensor_digest(shuffle), "queue_length": queue.length,
             "queue_pointer": queue.pointer, "queue_total": queue.total})
        if step in args.snapshot_step:
            save(f"step-{step:05d}.ckpt")
        if step % args.save_every == 0:
            save("latest.ckpt")
        reason = 2 if interrupted else int(base_elapsed + monotonic() - launched >= args.seconds - 8)
        stop = torch.tensor(reason, device=device)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item():
            stop_reason = "interrupted" if stop.item() == 2 else "time_budget"
            break

    del batches
    parameters = dict(model.model.named_parameters())
    encoder = parameter_digest(parameters, origin)
    replicas = replica_hashes(model, teacher, queue)
    if state["step"] and not encoder["changed_elements"]:
        raise RuntimeError("The online encoder did not change")
    checkpoint = "latest.ckpt" if stop_reason == "interrupted" else "final.ckpt"
    save(checkpoint, encoder)
    summary = {
        "status": "interrupted" if stop_reason == "interrupted" else "finished",
        "stop_reason": stop_reason, "attempt_start_step": start_step, **state,
        "elapsed_seconds": base_elapsed + monotonic() - launched, "initial_encoder_sha256": initial["sha256"],
        "last_logged_encoder_grad_l2": last_encoder_grad, "encoder": encoder,
        "per_rank_final_encoder_sha256": [replica["encoder"] for replica in replicas], "replicas": replicas,
        "checkpoint": checkpoint, "queue_length": queue.length, "queue_pointer": queue.pointer,
        "queue_total": queue.total,
    }
    log(summary)
    if rank == 0:
        if checkpoint == "final.ckpt":
            atomic_checkpoint(args.out / "encoder.pt", online_export(model, state["step"], encoder))
        write_json(args.out / "summary.json", summary)
    dist.barrier()


if __name__ == "__main__":
    main()
