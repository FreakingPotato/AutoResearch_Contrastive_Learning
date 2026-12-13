"""Run a time-bounded, resumable Orthrus encoder pretraining trial on two GPUs."""

import argparse
from datetime import timedelta
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import sys
from time import monotonic

import numpy as np
import pytorch_lightning as pl
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Dataset

WORK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(WORK / "repro"))
from train_public_corpus import ContrastiveLearningModel, IndexedPairs, audit, collate_fn
from train_public_corpus import config, index_registry, timestamp, write_json

PAIR_BATCH_SIZES = {"long": 9, "short": 39, "val": 20}
WORLD_SIZE = 2


class PairStream(Dataset):
    def __init__(self, index, facts, seed, rank):
        self.seed = seed
        self.rank = rank
        self.datasets = {
            bucket: IndexedPairs(index, bucket, facts["buckets"][bucket]["anchors"])
            for bucket in PAIR_BATCH_SIZES
        }
        self.orders = {}

    def __getitem__(self, key):
        split, step = key
        bucket = split
        if split == "train":
            bucket = "long" if self.rank == 0 and step % 2 == 0 else "short"
        size = PAIR_BATCH_SIZES[bucket]
        ds = self.datasets[bucket]
        if bucket == "val":
            batch_index = step * WORLD_SIZE + self.rank
        elif bucket == "long":
            batch_index = step // 2
        else:
            batch_index = (step * 3 + 1) // 2 + self.rank - 1
        epoch, offset = divmod(batch_index, len(ds) // size)
        bucket_id = tuple(PAIR_BATCH_SIZES).index(bucket)
        if (bucket, epoch) not in self.orders:
            generator = torch.Generator().manual_seed(self.seed + 10_000 * (epoch + 1) + bucket_id)
            self.orders[bucket, epoch] = torch.randperm(len(ds), generator=generator)
        ordinals = self.orders[bucket, epoch][offset * size : (offset + 1) * size].tolist()
        # Each batch has its own peer and mask RNG, independent of worker prefetch.
        np.random.seed(np.random.SeedSequence([self.seed, bucket_id, batch_index]).generate_state(4))
        features, lengths, types = collate_fn([ds[item] for item in ordinals])
        counts = {"pairs": size, "nt": int(lengths.sum()), "ortho": int((types == 2).sum())}
        return features, lengths, types, counts


class TrainingModel(ContrastiveLearningModel):
    def forward(self, features, lengths, pair_types):
        batch = pair_types.size(0)
        return self.c_loss_fn(
            super().forward(features[:batch], lengths[:batch])["global"],
            super().forward(features[batch:], lengths[batch:])["global"],
            pairing_types=pair_types,
        )


def parameter_digest(parameters, origin=None):
    digest = hashlib.sha256()
    changed = 0
    delta_sq = base_sq = 0.0
    for name, param in parameters.items():
        value = param.detach().cpu().contiguous()
        digest.update(name.encode() + b"\0")
        digest.update(value.numpy().tobytes())
        if origin is not None:
            base = origin[name]
            delta = (value - base).double()
            changed += int(torch.count_nonzero(delta))
            delta_sq += delta.square().sum().item()
            base_sq += base.double().square().sum().item()
    return {
        "sha256": digest.hexdigest(),
        "changed_elements": changed,
        "delta_l2": math.sqrt(delta_sq),
        "relative_delta_l2": math.sqrt(delta_sq / base_sq) if base_sq else None,
    }


def rng_state(device):
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state(device),
    }


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)


def atomic_checkpoint(path, state):
    temporary = path.with_suffix(".ckpt.part")
    with temporary.open("wb") as handle:
        torch.save(state, handle)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(path)


def loader(ds, split, start, stop, workers, rank, seed):
    keys = [(split, step) for step in range(start, stop)]
    return iter(DataLoader(
        ds,
        batch_size=None,
        sampler=keys,
        num_workers=workers,
        pin_memory=True,
        multiprocessing_context="spawn",
        generator=torch.Generator().manual_seed(seed + rank),
    ))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=WORK / "repro/public-corpus/pair-index.sqlite3")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seconds", type=float, default=1800)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--val-batches", type=int, default=0)
    args = parser.parse_args()
    if min(args.steps, args.save_every, args.workers) < 1 or args.seconds <= 10:
        parser.error("Choose positive steps, workers and save interval, and over 10 seconds.")
    if not 0 <= args.seed < 2**31 or args.val_batches < 0:
        parser.error("Choose a 31-bit nonnegative seed and a nonnegative validation batch count.")
    return args


def main(loss_factory=None, loss_config=None):
    launched = monotonic()
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", 0)) != WORLD_SIZE:
        raise RuntimeError("Launch with torchrun --standalone --nproc-per-node=2.")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        run_lock = (args.out / ".training.lock").open("a")
        fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    dist.barrier()
    manifest_path = args.out / "run.json"
    if args.resume != manifest_path.is_file():
        raise RuntimeError("Choose a new output directory or use --resume on an existing trial.")
    if (args.out / "final.ckpt").is_file():
        raise RuntimeError("A trial with a final checkpoint has already completed.")

    pl.seed_everything(args.seed)
    prepared = args.index.with_suffix(".json").read_bytes()
    facts = json.loads(prepared)
    model_cfg = config("model", "mamba_deep")
    projection_cfg = config("projector", "default_512")
    train_cfg = config("train", "a100_ssm_512_6_deep_only_cl_ablation")
    train_cfg["split_by_length"] = False
    optimizer_cfg = config("optimizer", "underweight_ortho_0.8")
    optimizer_cfg["warmup_steps"] = 2000
    metadata = {
        "index": str(args.index.resolve()),
        "index_manifest_sha256": hashlib.sha256(prepared).hexdigest(),
        "corpus_audit": facts.get("corpus_audit"),
        "scope": "Natural reference isoforms and TOGA ortholog projections",
        "initialization": {"type": "from_scratch", "seed": args.seed},
        "model": model_cfg,
        "projector": projection_cfg,
        "optimizer": {"type": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, **optimizer_cfg},
        "scheduler": {"type": "SequentialLR", "linear_start_factor": 0.1,
                      "warmup_steps": 2000, "cosine_steps": train_cfg["number_steps"] - 2000},
        "loss": loss_config or {"type": "upstream_dcl", "temperature": 0.1, "ortho_weight": 0.8},
        "data": {"algorithm": "pair-stream-v1", "batch_sizes": PAIR_BATCH_SIZES,
                 "rank_0": "alternating long then short", "rank_1": "short"},
        "world_size": WORLD_SIZE,
        "precision": "bf16 autocast",
        "torch_version": str(torch.__version__),
        "target_steps": args.steps,
        "wall_seconds": args.seconds,
        "val_batches_per_rank": args.val_batches,
    }
    if rank == 0:
        live, planned = audit(Path(facts["corpus_root"]))
        if facts["smoke_only"] or not live["complete"] or any(
            live[key] != facts["corpus_audit"][key]
            for key in ("plan_sha256", "shard_receipts_sha256")
        ) or index_registry(args.index) != planned:
            raise RuntimeError("The pair index does not match the audited full corpus.")
    model = TrainingModel(model_cfg, projection_cfg, optimizer_cfg, train_cfg)
    if loss_factory:
        model.c_loss_fn = loss_factory()
    parameters = dict(model.model.named_parameters())
    origin = {name: param.detach().clone() for name, param in parameters.items()}
    initial = parameter_digest(parameters)
    metadata["initial_encoder_sha256"] = initial["sha256"]
    if args.resume:
        old = json.loads(manifest_path.read_text())
        if any(old[key] != value for key, value in metadata.items()):
            raise RuntimeError("Resume settings differ from the run manifest.")

    model.to(device)
    ddp = DistributedDataParallel(model, device_ids=[rank])
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    state = dict(
        step=0, elapsed_seconds=0.0, train_seconds=0.0, startup_seconds=0.0,
        checkpoint_seconds=0.0, data_seconds=0.0, pairs=0, nt=0, ortho=0,
    )
    resumed = None
    if args.resume:
        resumed = torch.load(args.out / "latest.ckpt", map_location="cpu")
        if resumed["metadata"] != metadata:
            raise RuntimeError("The latest checkpoint belongs to a different trial.")
        model.load_state_dict(resumed["state_dict"])
        optimizer.load_state_dict(resumed["optimizer"])
        scheduler.load_state_dict(resumed["scheduler"])
        state.update(resumed["progress"])
    stream = PairStream(args.index, facts, args.seed, rank)
    batches = loader(stream, "train", state["step"], args.steps, args.workers, rank, args.seed)
    if resumed is not None:
        restore_rng(resumed["rng"][rank], device)
    elapsed_before = state["elapsed_seconds"]
    record_start = state["step"]
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def log(record):
        if rank == 0:
            record.update(time_utc=timestamp(), pid=os.getpid())
            print(json.dumps(record), flush=True)
            write_json(args.out / "heartbeat.json", record)
            with (args.out / "metrics.jsonl").open("a") as output:
                print(json.dumps(record), file=output)

    def save(name, encoder=None):
        started = monotonic()
        per_rank_rng = [None] * WORLD_SIZE
        dist.all_gather_object(per_rank_rng, rng_state(device))
        state["elapsed_seconds"] = elapsed_before + monotonic() - launched
        if rank == 0:
            atomic_checkpoint(args.out / name, {
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "rng": per_rank_rng,
                "progress": state,
                "metadata": metadata,
                "encoder": encoder,
                "global_step": state["step"],
            })
        dist.barrier()
        state["checkpoint_seconds"] += monotonic() - started

    if rank == 0 and not args.resume:
        write_json(manifest_path, {**metadata, "created_at": timestamp(), "pid": os.getpid()})
    initial_hashes = [None] * WORLD_SIZE
    dist.all_gather_object(initial_hashes, parameter_digest(parameters)["sha256"])
    if len(set(initial_hashes)) != 1:
        raise RuntimeError("Encoder replicas differ at startup.")
    state["startup_seconds"] += monotonic() - launched
    log({"status": "starting", "step": state["step"], "startup_seconds": state["startup_seconds"],
         "initial_encoder_sha256": initial["sha256"], "loaded_encoder_sha256": initial_hashes[0]})
    if not args.resume:
        save("latest.ckpt")
    last_encoder_grad = resumed.get("encoder_grad_l2") if resumed else None
    stop_reason = "target_steps"

    while state["step"] < args.steps:
        started = monotonic()
        features, lengths, pair_types, counts = next(batches)
        local_data_seconds = monotonic() - started
        features = features.to(device, non_blocking=True)
        lengths = lengths.to(device, non_blocking=True)
        pair_types = pair_types.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = ddp(features, lengths, pair_types)
        loss.backward()
        step = state["step"] + 1
        report = step <= 3 or step % 20 == 0 or step == args.steps
        if report:
            individual = [p.grad.detach().norm() for p in parameters.values() if p.grad is not None]
            last_encoder_grad = torch.stack(individual).norm().item()
            if not math.isfinite(last_encoder_grad) or last_encoder_grad <= 0:
                raise RuntimeError(f"Encoder gradient norm at step {step}: {last_encoder_grad}")
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), optimizer_cfg["clipnorm"], error_if_nonfinite=True,
        )
        optimizer.step()
        scheduler.step()
        packet = torch.tensor(
            [loss.detach().item(), counts["pairs"], counts["nt"], counts["ortho"]],
            device=device,
            dtype=torch.float64,
        )
        dist.all_reduce(packet)
        total_loss, pairs, nt, ortho = packet.tolist()
        if not math.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite contrastive loss at step {step}.")
        state.update(step=step, pairs=state["pairs"] + int(pairs), nt=state["nt"] + int(nt),
                     ortho=state["ortho"] + int(ortho))
        state["train_seconds"] += monotonic() - started
        state["data_seconds"] += local_data_seconds
        if report:
            log({"status": "training", **state, "elapsed_seconds": elapsed_before + monotonic() - launched,
                 "loss_mean_ranks": total_loss / WORLD_SIZE, "encoder_grad_l2": last_encoder_grad,
                 "full_grad_l2": grad_norm.item(), "lr": scheduler.get_last_lr(),
                 "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20})
        if step % args.save_every == 0:
            save("latest.ckpt")

        reason = 2 if interrupted else int(elapsed_before + monotonic() - launched >= args.seconds - 8)
        stop = torch.tensor(reason, device=device)
        dist.all_reduce(stop, op=dist.ReduceOp.MAX)
        if stop.item():
            stop_reason = "interrupted" if stop.item() == 2 else "time_budget"
            break

    del batches
    encoder = parameter_digest(parameters, origin)
    encoder_hashes = [None] * WORLD_SIZE
    dist.all_gather_object(encoder_hashes, encoder["sha256"])
    if len(set(encoder_hashes)) != 1 or (state["step"] and not encoder["changed_elements"]):
        raise RuntimeError("Encoder replicas diverged or parameters did not change.")
    kind = "latest.ckpt" if stop_reason == "interrupted" else "final.ckpt"
    save(kind, encoder)
    val_started = monotonic()
    val_losses = []
    if stop_reason != "interrupted" and args.val_batches:
        model.eval()
        validation = loader(stream, "val", 0, args.val_batches, args.workers, rank, args.seed)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
            for features, lengths, pair_types, _ in validation:
                loss, _ = ddp(features.to(device), lengths.to(device), pair_types.to(device))
                dist.all_reduce(loss)
                val_losses.append(loss.item() / WORLD_SIZE)
    summary = {
        "status": "interrupted" if stop_reason == "interrupted" else "finished",
        "stop_reason": stop_reason,
        "attempt_start_step": record_start,
        **state,
        "elapsed_seconds": elapsed_before + monotonic() - launched,
        "validation_seconds": monotonic() - val_started if val_losses else 0.0,
        "validation_batches_per_rank": len(val_losses),
        "validation_loss_mean_ranks": sum(val_losses) / len(val_losses) if val_losses else None,
        "last_logged_encoder_grad_l2": last_encoder_grad,
        "initial_encoder_sha256": initial["sha256"],
        "encoder": encoder,
        "per_rank_final_encoder_sha256": encoder_hashes,
        "checkpoint": kind,
    }
    log(summary)
    if rank == 0:
        write_json(args.out / "summary.json", summary)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
