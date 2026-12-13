"""Train the B0 encoder and loss with fixed-window length rebatching."""

from datetime import timedelta
import fcntl
import json
import math
import os
import signal
from time import monotonic

import pytorch_lightning as pl
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel

from further_train import INDEX_SHA, audited_facts, encoder_grad_norm, log_run, matching_replicas, parameter_hashes
from padding_window import (
    BLOCK_STEPS, LAYOUT, STREAM_END, complete_source, extend_rank_chain, initial_rank_chain,
    merge_receipts, rebatch_loader, window_key,
)
from sync_projector_bn import b0_model
from train import (
    PAIR_BATCH_SIZES, WORLD_SIZE, atomic_checkpoint, parameter_digest, parse_args, restore_rng, rng_state,
    timestamp, write_json,
)


def initialize(args):
    pl.seed_everything(args.seed)
    model, projector = b0_model()
    original = parameter_hashes(model)
    return model, {
        "entry": "padding_rebatch.py", "phase": "scratch_padding_rebatch", "variant": "padding_rebatch",
        "index": str(args.index.resolve()), "index_manifest_sha256": INDEX_SHA,
        "scope": "Natural reference isoforms and TOGA ortholog projections",
        "initialization": {"type": "from_scratch", "seed": args.seed},
        "model": model.model_config, "projector": projector,
        "optimizer": {"type": "AdamW", "betas": [0.9, 0.999], "eps": 1e-8, **model.opt_config},
        "scheduler": {
            "type": "SequentialLR", "linear_start_factor": 0.1,
            "warmup_steps": model.opt_config["warmup_steps"],
            "cosine_steps": model.train_config["number_steps"] - model.opt_config["warmup_steps"],
        },
        "loss": {"type": "upstream_dcl", "temperature": 0.1, "ortho_weight": 0.8},
        "data": {"algorithm": "pair-stream-v1", "batch_sizes": PAIR_BATCH_SIZES,
                 "rank_0": "alternating long then short", "rank_1": "short"},
        "batch_reordering": LAYOUT,
        "world_size": WORLD_SIZE, "precision": "bf16 autocast", "torch_version": str(torch.__version__),
        "target_steps": args.steps, "wall_seconds": args.seconds, "val_batches_per_rank": 0,
        "initial_encoder_sha256": original["encoder"],
        "initial_head_parameter_sha256": original["head_parameters"],
        "initial_head_state_sha256": original["head_state"],
    }, original


def validate_recovery(manifest, payload, metadata, target_steps):
    if (any(manifest.get(key) != value for key, value in metadata.items())
            or payload["metadata"] != metadata or len(payload["rng"]) != WORLD_SIZE):
        raise ValueError("Recovery requires a matching E checkpoint, seed, and data layout.")
    progress = payload["progress"]
    step = progress["step"]
    if not 0 <= step <= target_steps or payload["scheduler"]["last_epoch"] != payload["global_step"] or step != payload["global_step"]:
        raise ValueError("Recovered data and scheduler cursors differ.")
    chains = payload["rank_batch_chain_sha256"]
    if len(chains) != WORLD_SIZE or any(len(bytes.fromhex(value)) != 32 for value in chains):
        raise ValueError("E recovery lacks two valid emitted masked-batch digests.")
    if progress["rank_batch_chain_sha256"] != chains or complete_source(payload["source_windows"], step) != progress["complete_source"]:
        raise ValueError("Recovered window receipts fail the checkpoint's source digest.")
    continuation = manifest.get("continuation")
    if continuation and not continuation["start_step"] <= step <= continuation["end_step_limit"] == target_steps:
        raise ValueError("Recovery does not belong to the declared parent segment.")


def run(args, rank, device, launched):
    manifest = args.out / "run.json"
    if args.resume != manifest.is_file() or (args.out / "final.ckpt").is_file():
        raise ValueError("Choose a new run directory or explicitly resume an unfinished E run.")
    facts = audited_facts(args.index, rank)
    model, metadata, original = initialize(args)
    metadata["corpus_audit"] = facts["corpus_audit"]
    parameters = dict(model.model.named_parameters())
    reference = {name: value.detach().clone() for name, value in parameters.items()}
    ddp = DistributedDataParallel(model.to(device), device_ids=[rank])
    configured = model.configure_optimizers()
    optimizer = configured["optimizer"]
    scheduler = configured["lr_scheduler"]["scheduler"]
    progress = dict(step=0, elapsed_seconds=0.0, startup_seconds=0.0, train_seconds=0.0, data_seconds=0.0,
                    checkpoint_seconds=0.0, pairs=0, nt=0, ortho=0, padded_nt=0)
    receipts = {}
    rank_chain = initial_rank_chain(args.seed, rank)
    grad = None
    if args.resume:
        manifest_state = json.loads(manifest.read_text())
        restored = torch.load(args.out / "latest.ckpt", map_location="cpu", weights_only=False)
        validate_recovery(manifest_state, restored, metadata, args.steps)
        model.load_state_dict(restored["state_dict"], strict=True)
        optimizer.load_state_dict(restored["optimizer"])
        scheduler.load_state_dict(restored["scheduler"])
        progress.update(restored["progress"])
        receipts = restored["source_windows"].copy()
        rank_chain = restored["rank_batch_chain_sha256"][rank]
        grad = restored.get("encoder_grad_l2")
    start = progress["step"]
    batches = rebatch_loader(args.index, facts, args.seed, rank, start, args.steps, args.workers)
    loaded = matching_replicas(parameter_hashes(model))[0]
    if args.resume:
        restore_rng(restored["rng"][rank], device)
    elif loaded != original:
        raise RuntimeError("E initialization differs after distributed model setup.")
    previous_elapsed = progress["elapsed_seconds"]
    progress["startup_seconds"] += monotonic() - launched
    interrupted = False

    def request_stop(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def elapsed():
        return previous_elapsed + monotonic() - launched

    def save(filename, encoder=None):
        nonlocal receipts
        started = monotonic()
        ranks = [None] * WORLD_SIZE
        dist.all_gather_object(ranks, {"rng": rng_state(device), "windows": receipts, "chain": rank_chain})
        receipts = merge_receipts([state["windows"] for state in ranks])
        step = progress["step"]
        progress["complete_source"] = complete_source(receipts, step)
        progress["rank_batch_chain_sha256"] = [item["chain"] for item in ranks]
        if step % BLOCK_STEPS == 0 or step == STREAM_END:
            expected = progress["complete_source"]
            if (expected["pairs"], expected["effective_nt"], expected["ortho"]) != (
                progress["pairs"], progress["nt"], progress["ortho"],
            ):
                raise RuntimeError("A full saved boundary differs from its original B0 pair multiset.")
        progress["elapsed_seconds"] = elapsed()
        if rank == 0:
            atomic_checkpoint(args.out / filename, {
                "state_dict": model.state_dict(), "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(), "rng": [item["rng"] for item in ranks],
                "progress": progress, "metadata": metadata, "source_windows": receipts,
                "rank_batch_chain_sha256": progress["rank_batch_chain_sha256"],
                "global_step": step, "encoder": encoder, "encoder_grad_l2": grad,
            })
        dist.barrier()
        progress["checkpoint_seconds"] += monotonic() - started

    if not args.resume:
        save("latest.ckpt")
        if rank == 0:
            write_json(manifest, {**metadata, "created_at": timestamp(), "pid": os.getpid()})
    log_run(args.out, rank, {
        "status": "starting", **progress, "loaded_encoder_sha256": loaded["encoder"],
        "loaded_head_state_sha256": loaded["head_state"], "optimizer_state_entries": len(optimizer.state),
    })

    stop_reason = "target_steps"
    for step in range(start + 1, args.steps + 1):
        started = monotonic()
        features, lengths, types, counts = next(batches)
        progress["data_seconds"] += monotonic() - started
        window = counts["window"]
        key = window_key(window)
        if key in receipts and receipts[key] != window:
            raise RuntimeError("Rebuilt window differs from the checkpoint.")
        receipts[key] = window
        rank_chain = extend_rank_chain(rank_chain, counts["batch_sha256"])
        inputs = tuple(value.to(device, non_blocking=True) for value in (features, lengths, types))
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss, _ = ddp(*inputs)
        loss.backward()
        report = step <= 3 or step % 20 == 0 or step == args.steps
        if report:
            grad = encoder_grad_norm(parameters)
        full_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), model.opt_config["clipnorm"], error_if_nonfinite=True,
        )
        optimizer.step()
        scheduler.step()
        fields = ("pairs", "nt", "ortho", "padded_nt")
        sums = torch.tensor([loss.detach().item(), *(counts[name] for name in fields)], dtype=torch.float64, device=device)
        dist.all_reduce(sums)
        total_loss, *values = sums.tolist()
        if not math.isfinite(total_loss):
            raise RuntimeError(f"Nonfinite E objective at optimizer step {step}.")
        for field, value in zip(fields, values):
            progress[field] += int(value)
        progress["step"] = step
        progress["train_seconds"] += monotonic() - started
        if report:
            log_run(args.out, rank, {
                "status": "training", **progress, "elapsed_seconds": elapsed(), "loss_mean_ranks": total_loss / WORLD_SIZE,
                "encoder_grad_l2": grad, "full_grad_l2": full_norm.item(), "lr": scheduler.get_last_lr(),
                "gpu_peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
            })
        if step % args.save_every == 0:
            save("latest.ckpt")
        reason = 2 if interrupted else int(elapsed() >= args.seconds - 8)
        flag = torch.tensor(reason, device=device)
        dist.all_reduce(flag, op=dist.ReduceOp.MAX)
        if flag.item():
            stop_reason = "interrupted" if flag.item() == 2 else "time_budget"
            break

    del batches
    encoder = parameter_digest(parameters, reference)
    ranks = matching_replicas(encoder["sha256"])
    if progress["step"] and not encoder["changed_elements"]:
        raise RuntimeError("The E encoder did not update.")
    memory = [None] * WORLD_SIZE
    dist.all_gather_object(memory, {"peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                                   "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20})
    complete = stop_reason != "interrupted"
    filename = "final.ckpt" if complete else "latest.ckpt"
    save(filename, encoder)
    summary = {
        "status": "finished" if complete else "interrupted", "stop_reason": stop_reason,
        "attempt_start_step": start, **progress, "elapsed_seconds": elapsed(), "validation_seconds": 0.0,
        "initial_encoder_sha256": original["encoder"], "encoder": encoder, "per_rank_final_encoder_sha256": ranks,
        "last_logged_encoder_grad_l2": grad, "per_rank_peak_gpu": memory, "checkpoint": filename,
        "valid_nt_per_train_second": progress["nt"] / progress["train_seconds"] if progress["train_seconds"] else None,
    }
    log_run(args.out, rank, summary)
    if rank == 0:
        write_json(args.out / "summary.json", summary)


def main():
    launched = monotonic()
    args = parse_args()
    if args.val_batches or args.steps > STREAM_END:
        raise ValueError("Use the common external panel and the fixed 20,000-step schedule.")
    if int(os.environ.get("WORLD_SIZE", 0)) != WORLD_SIZE:
        raise RuntimeError("Launch with torchrun --standalone --nproc-per-node=2.")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=3))
    try:
        if rank == 0:
            args.out.mkdir(parents=True, exist_ok=True)
        dist.barrier()
        if rank == 0:
            with (args.out / ".training.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(args, rank, device, launched)
        else:
            run(args, rank, device, launched)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
