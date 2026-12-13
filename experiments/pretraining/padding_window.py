"""Materialize B0 pairs and stably regroup them in fixed nine-batch windows."""

from hashlib import sha256

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from train import PAIR_BATCH_SIZES, PairStream, collate_fn

WINDOW_BATCHES = 9
BLOCK_STEPS = 18
STREAM_END = 20_000
BUCKETS = ("long", "short")
LAYOUT = {
    "type": "max_view_length_nine_batch",
    "window_batches": WINDOW_BATCHES,
    "block_optimizer_steps": BLOCK_STEPS,
    "stream_optimizer_steps": STREAM_END,
    "order": ["max_view_length", "original_batch_index", "original_pair_index"],
    "short_bucket_cross_rank": True,
    "partial_final_window": "original_order",
    "preserved": "original positive pairs and masked six-track inputs",
    "changed": ["contrastive negative sets", "local BatchNorm batch composition", "example steps and ranks"],
}


def batch_slot(step, rank):
    if rank == 0 and step % 2 == 0:
        return "long", step // 2
    return "short", (step * 3 + 1) // 2 + rank - 1


def bucket_batches(steps):
    long = (steps + 1) // 2
    return {"long": long, "short": 2 * steps - long}


def window_slot(index):
    return index - index % WINDOW_BATCHES


def record_digest(records):
    digest = sha256()
    for source, position, pair in records:
        fields = (source, position, pair["base_len"], pair["pair_len"],
                  2 if pair["pairing_type"] == "ortho" else 1)
        digest.update(np.asarray(fields, dtype="<i8").tobytes())
        digest.update(pair["base_seq"].tobytes())
        digest.update(pair["pair_seq"].tobytes())
    return digest.hexdigest()


class CanonicalWindows(PairStream):
    """Use the B0 bucket permutation and exact original batch random seeds."""

    def source_batch(self, bucket, index):
        dataset = self.datasets[bucket]
        size = PAIR_BATCH_SIZES[bucket]
        epoch, offset = divmod(index, len(dataset) // size)
        bucket_id = tuple(PAIR_BATCH_SIZES).index(bucket)
        key = bucket, epoch
        if key not in self.orders:
            generator = torch.Generator().manual_seed(self.seed + 10_000 * (epoch + 1) + bucket_id)
            self.orders[key] = torch.randperm(len(dataset), generator=generator)
        selected = self.orders[key][offset * size:(offset + 1) * size].tolist()
        np.random.seed(np.random.SeedSequence([self.seed, bucket_id, index]).generate_state(4))
        return [(index, position, dataset[ordinal]) for position, ordinal in enumerate(selected)]

    def window(self, bucket, start):
        end = min(start + WINDOW_BATCHES, bucket_batches(STREAM_END)[bucket])
        if start != window_slot(start) or start >= end:
            raise ValueError("Use a canonical window inside the original schedule.")
        original = [item for index in range(start, end) for item in self.source_batch(bucket, index)]
        receipt = {
            "bucket": bucket, "start": start, "batches": end - start, "pair_count": len(original),
            "source_sha256": record_digest(original), "compacted": end - start == WINDOW_BATCHES,
            "effective_nt": sum(pair["base_len"] + pair["pair_len"] for _, _, pair in original),
            "ortho": sum(pair["pairing_type"] == "ortho" for _, _, pair in original),
        }
        ordered = sorted(original, key=lambda row: (max(row[2]["base_len"], row[2]["pair_len"]), *row[:2]))             if receipt["compacted"] else original
        size = PAIR_BATCH_SIZES[bucket]
        return [ordered[offset:offset + size] for offset in range(0, len(ordered), size)], receipt


class RebatchBlocks(Dataset):
    """One worker builds the windows needed to emit one rank's 18-step block."""

    def __init__(self, index, facts, seed, rank):
        self.raw = CanonicalWindows(index, facts, seed, rank)
        self.rank = rank

    def __len__(self):
        return (STREAM_END + BLOCK_STEPS - 1) // BLOCK_STEPS

    def __getitem__(self, block):
        begin = block * BLOCK_STEPS
        windows = {}
        output = []
        for step in range(begin, min(begin + BLOCK_STEPS, STREAM_END)):
            bucket, index = batch_slot(step, self.rank)
            start = window_slot(index)
            key = bucket, start
            if key not in windows:
                windows[key] = self.raw.window(bucket, start)
            batches, receipt = windows[key]
            records = batches[index - start]
            features, lengths, pair_types = collate_fn([row[2] for row in records])
            output.append((step, features, lengths, pair_types, {
                "pairs": len(records), "nt": int(lengths.sum()), "ortho": int((pair_types == 2).sum()),
                "padded_nt": int(features.shape[0] * features.shape[-1]),
                "batch_sha256": record_digest(records), "window": receipt,
            }))
        return output


def rebatch_loader(index, facts, seed, rank, start, stop, workers):
    if not 0 <= start <= stop <= STREAM_END:
        raise ValueError("The data cursor is outside the fixed 20,000-step stream.")
    blocks = range(start // BLOCK_STEPS, (stop + BLOCK_STEPS - 1) // BLOCK_STEPS)
    dataset = RebatchBlocks(index, facts, seed, rank)
    if workers:
        batches = DataLoader(
            dataset, batch_size=None, sampler=blocks, num_workers=workers, pin_memory=True,
            multiprocessing_context="spawn", prefetch_factor=1,
            generator=torch.Generator().manual_seed(seed + rank),
        )
    else:
        batches = (dataset[block] for block in blocks)
    pending = iter(batches)

    def steps():
        for group in pending:
            for step, features, lengths, pair_types, counts in group:
                if start <= step < stop:
                    yield features, lengths, pair_types, counts

    return steps()


def merge_receipts(dictionaries):
    result = {}
    for table in dictionaries:
        for key, row in table.items():
            if key in result and result[key] != row:
                raise ValueError(f"The ranks disagree on the original data in {key}.")
            result[key] = row
    return result


def complete_source(receipts, step):
    limits = bucket_batches(step)
    ordered = [row for row in receipts.values() if row["start"] + row["batches"] <= limits[row["bucket"]]]
    ordered.sort(key=lambda row: (BUCKETS.index(row["bucket"]), row["start"]))
    digest = sha256()
    totals = dict(windows=len(ordered), pairs=0, effective_nt=0, ortho=0)
    for row in ordered:
        digest.update(f"{row['bucket']}:{row['start']}:{row['source_sha256']}\n".encode())
        for key, field in (("pairs", "pair_count"), ("effective_nt", "effective_nt"), ("ortho", "ortho")):
            totals[key] += row[field]
    return {**totals, "sha256": digest.hexdigest()}


def window_key(receipt):
    return f"{receipt['bucket']}:{receipt['start']}"


def initial_rank_chain(seed, rank):
    return sha256(f"padding-rebatch-v1:{seed}:{rank}".encode()).hexdigest()


def extend_rank_chain(previous, batch_digest):
    return sha256(bytes.fromhex(previous) + bytes.fromhex(batch_digest)).hexdigest()
