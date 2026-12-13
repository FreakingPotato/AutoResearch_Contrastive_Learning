"""Collect matched GPU gate evidence around the frozen B0 and G entry points."""

from hashlib import sha256
import os
from pathlib import Path
import pickle
import resource
import sys
from time import monotonic

import torch

from e_gpu_gate import atomic_json
import momentum_queue_g as g
import train as b0


class TracedB0Stream(b0.PairStream):
    def __getitem__(self, key):
        features, lengths, types, counts = super().__getitem__(key)
        return features, lengths, types, counts, {"v1_data_sha256": g.tensor_digest(features, lengths, types)}


def rng_digest(state):
    digest = sha256()
    numpy = state["numpy"]
    digest.update(pickle.dumps((state["python"], numpy[0], numpy[2:]), protocol=4))
    digest.update(numpy[1].tobytes())
    digest.update(state["torch"].cpu().numpy().tobytes())
    if state["cuda"] is not None:
        digest.update(state["cuda"].cpu().numpy().tobytes())
    return digest.hexdigest()


def resources():
    return {
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
        "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        "rank_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        "terminated_children_peak_rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
    }


def main():
    from torch import distributed as dist

    arm = sys.argv.pop(1)
    if arm not in ("B0", "G", "resumed_G"):
        raise ValueError(f"Unknown G gate arm {arm}")
    entry = b0 if arm == "B0" else g
    rank = int(os.environ["LOCAL_RANK"])
    output = Path(sys.argv[sys.argv.index("--out") + 1])
    start_step = 64 if arm == "resumed_G" else 0
    step, batch, timing = start_step, None, {}
    recorded, snapshots, ema, rng_restore = {}, {}, {}, {}
    queue = None
    warm_peak = None
    original_loader = entry.loader
    original_reduce = dist.all_reduce
    original_save = entry.atomic_checkpoint
    original_snapshot = g.snapshot
    original_update = g.update_teacher
    original_rng = g.set_rng
    original_forward = g.shuffled_keys
    original_append = g.KeyQueue.append
    preupdate_keys = None

    def tracked_loader(*args, **kwargs):
        batches = original_loader(*args, **kwargs)

        def observe():
            nonlocal batch
            while True:
                timing.update(start=monotonic())
                try:
                    item = next(batches)
                except StopIteration:
                    return
                features, lengths, types, counts, *details = item
                trace = details[-1]
                batch = {**trace, **counts, "padded_nt": features.shape[0] * features.shape[-1]}
                if arm != "B0":
                    gids, swap, _ = details
                    batch.update(gids=gids.tolist(), directions=swap.tolist(), types=types.tolist())
                timing.update(fetched=monotonic())
                yield item if arm != "B0" else item[:4]

        return observe()

    def save(path, state):
        original_save(path, state)
        index = state.get("global_step")
        if arm == "B0" and path.name == "latest.ckpt" and index in (0, 64):
            (output / f"step-{index:05d}.ckpt").hardlink_to(path)

    def snapshot(model, teacher, fifo, optimizer, scheduler, progress, metadata, device, encoder=None):
        payload = original_snapshot(model, teacher, fifo, optimizer, scheduler, progress, metadata, device, encoder)
        index = progress["step"]
        if index in (0, 64, 84):
            snapshots[index] = {
                "encoder_sha256": g.parameter_digest(dict(model.model.named_parameters()))["sha256"],
                "online_sha256": g.parameter_digest(dict(model.state_dict()))["sha256"],
                "teacher_sha256": g.parameter_digest(dict(teacher.state_dict()))["sha256"],
                "queue_sha256": fifo.digest(), "rng_sha256": rng_digest(payload["rng"][rank]),
            }
        return payload

    def restore_rng(state, device):
        original_rng(state, device)
        expected, restored = rng_digest(state), rng_digest(g.get_rng(device))
        if expected != restored:
            raise ValueError("Restored G RNG differs from the selected checkpoint rank")
        rng_restore.update(expected_sha256=expected, restored_sha256=restored)

    def keys(*args, **kwargs):
        nonlocal preupdate_keys
        result = original_forward(*args, **kwargs)
        if step + 1 in (1, 65, 66):
            projections, gids, *_ = result
            preupdate_keys = (projections.detach(), gids.detach())
        return result

    def update(online, teacher):
        index = step + 1
        if index not in (1, 65, 66):
            return original_update(online, teacher)
        source = dict(online.named_parameters())
        target = dict(teacher.named_parameters())
        names = [name for name, parameter in source.items() if parameter.is_floating_point()]
        saved = [target[name].detach().clone() for name in names]
        if any(p.requires_grad or p.grad is not None for p in target.values()):
            raise ValueError("G teacher has trainable parameters or gradients")
        original_update(online, teacher)
        max_error = max_move = 0.0
        for before, name in zip(saved, names):
            actual = target[name].detach()
            expected = before.mul(g.MOMENTUM).add_(source[name].detach(), alpha=1 - g.MOMENTUM)
            torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-6)
            max_error = max(max_error, float((actual - expected).abs().max()))
            max_move = max(max_move, float((actual - before).abs().max()))
        if not max_move > 0:
            raise ValueError("G teacher parameters did not change")
        ema[index] = {"parameters": len(names), "max_abs_error": max_error, "max_parameter_change": max_move}

    def append(fifo, key_values, gids):
        nonlocal queue, preupdate_keys
        queue = fifo
        index = step + 1
        pointer = fifo.pointer
        original_append(fifo, key_values, gids)
        if index in (1, 65, 66):
            if preupdate_keys is None or index not in ema:
                raise ValueError("G appended without observing the current teacher and EMA")
            projected, expected_gids = preupdate_keys
            with torch.autocast(device_type=projected.device.type, enabled=False):
                expected = torch.nn.functional.normalize(projected.float(), dim=1)
            written = (torch.arange(len(gids), device=gids.device) + pointer) % g.CAPACITY
            torch.testing.assert_close(fifo.keys[written], expected, atol=0, rtol=0)
            torch.testing.assert_close(fifo.gids[written], expected_gids, atol=0, rtol=0)
            ema[index]["queued_preupdate_keys"] = True
            preupdate_keys = None

    def reduce(tensor, *args, **kwargs):
        nonlocal step, warm_peak
        caller = sys._getframe(1)
        result = original_reduce(tensor, *args, **kwargs)
        if caller.f_globals is not vars(entry) or caller.f_code.co_name not in ("main", "train"):
            return result
        if tensor.dtype == torch.float64:
            torch.cuda.synchronize()
            timing["synchronized"] = monotonic()
        elif tensor.dtype == torch.int64 and kwargs.get("op") == dist.ReduceOp.MAX:
            tensor.item()
            ended = monotonic()
            step = caller.f_locals["state"]["step"]
            start, fetched, synchronized = (timing[key] for key in ("start", "fetched", "synchronized"))
            stats = {
                "data_seconds": fetched - start, "kernel_seconds": synchronized - fetched,
                "matched_core_seconds": synchronized - start, "main_loop_seconds": ended - start,
                "batch": batch,
            }
            if arm != "B0":
                stats.update(queue_length=queue.length, queue_pointer=queue.pointer, queue_total=queue.total,
                             queue_physical_gid_sha256=g.tensor_digest(queue.gids))
            recorded[step] = stats
            if step == 66:
                warm_peak = resources()
                torch.cuda.reset_peak_memory_stats()
        return result

    entry.loader = tracked_loader
    entry.atomic_checkpoint = save
    dist.all_reduce = reduce
    if arm == "B0":
        b0.PairStream = TracedB0Stream
    else:
        g.snapshot = snapshot
        g.update_teacher = update
        g.set_rng = restore_rng
        g.shuffled_keys = keys
        g.KeyQueue.append = append
    entry.main()
    atomic_json(output / f"rank-{rank}.json", {
        "rank": rank, "first_step": start_step, "last_step": step, "steps": recorded,
        "snapshots": snapshots, "ema": ema, "rng_restore": rng_restore,
        "warm_resources": warm_peak, "timed_and_exit_resources": resources(),
    })


if __name__ == "__main__":
    main()
