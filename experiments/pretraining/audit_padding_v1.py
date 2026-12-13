"""Audit nine-batch padding reduction on materialized B0 pairs, on CPU."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import fmean, median
from time import monotonic

import numpy as np
import torch

from adaptive_evidence import file_sha
from train import PAIR_BATCH_SIZES, WORK, PairStream, write_json

HERE = Path(__file__).resolve().parent
INDEX = WORK / "repro/public-corpus/pair-index.sqlite3"
STEPS = 900
WINDOW = 9
BLOCK_STEPS = 2 * WINDOW
SEEDS = (0, 1)
BLOCK_SAMPLE_SEED = 20261213
TRACKS = 6
BATCHES_PER_BLOCK = {"long": WINDOW, "short": 3 * WINDOW}
LENGTH_LIMIT = {"long": 12288, "short": 3900}


@dataclass(frozen=True)
class Pair:
    batch: int
    position: int
    first: np.ndarray
    second: np.ndarray
    pairing_type: int

    @property
    def lengths(self):
        return self.first.shape[1], self.second.shape[1]

    @property
    def longest_view(self):
        return max(self.lengths)

    @property
    def bytes(self):
        return self.first.nbytes + self.second.nbytes


def source_key(bucket, batch_index):
    if bucket == "long":
        return 2 * batch_index, 0
    block, position = divmod(batch_index, 3)
    return 2 * block + int(position > 0), 0 if position == 1 else 1


def masked_view_digest(records):
    digest = sha256()
    for item in records:
        record = (item.batch, item.position, *item.lengths, item.pairing_type)
        digest.update(np.asarray(record, dtype="<i8").tobytes())
        digest.update(item.first.tobytes())
        digest.update(item.second.tobytes())
    return digest.hexdigest()


def materialize(streams, bucket, start):
    size = PAIR_BATCH_SIZES[bucket]
    original = []
    batch_padded = {}
    padded_bytes = []
    for batch_index in range(start, start + WINDOW):
        step, rank = source_key(bucket, batch_index)
        features, lengths, types, counts = streams[rank]["train", step]
        assert counts["pairs"] == size and tuple(features.shape[:2]) == (2 * size, TRACKS)
        assert features.dtype == torch.float16
        assert int(lengths.max()) == features.shape[-1]
        batch_padded[step, rank] = int(features.shape[-1] * 2 * size)
        padded_bytes.append(features.element_size() * features.numel()
                            + lengths.element_size() * lengths.numel() + types.element_size() * types.numel())
        shapes = lengths.tolist()
        tracks = features.numpy()
        pair_types = types.tolist()
        for position in range(size):
            first = tracks[position, :, :shapes[position]]
            second = tracks[size + position, :, :shapes[size + position]]
            packed_a, packed_b = first.astype(np.uint8), second.astype(np.uint8)
            assert np.array_equal(first, packed_a) and np.array_equal(second, packed_b)
            original.append(Pair(batch_index, position, packed_a, packed_b, pair_types[position]))
    return original, batch_padded, max(padded_bytes)


def inspect_window(streams, bucket, start):
    started = monotonic()
    original, original_padded, largest_source = materialize(streams, bucket, start)
    size = PAIR_BATCH_SIZES[bucket]
    materialized = monotonic()
    ordered = sorted(original, key=lambda item: (item.longest_view, item.batch, item.position))
    rebatch = {}
    group_hashes = {}
    for offset in range(WINDOW):
        chosen = ordered[offset * size:(offset + 1) * size]
        step, rank = source_key(bucket, start + offset)
        rebatch[step, rank] = 2 * size * max(item.longest_view for item in chosen)
        group_hashes[step, rank] = masked_view_digest(chosen)
    before = masked_view_digest(original)
    after = masked_view_digest(sorted(ordered, key=lambda item: (item.batch, item.position)))
    assert before == after
    true = sum(sum(item.lengths) for item in original)
    ortho = sum(item.pairing_type == 2 for item in original)
    compact = sum(item.bytes for item in original)
    return {
        "bucket": bucket, "window_start_batch": start, "pairs": len(original), "ortho_pairs": ortho,
        "true_nt": true, "padded_nt_b0": sum(original_padded.values()), "padded_nt_sorted": sum(rebatch.values()),
        "largest_compact_input_bytes": compact, "largest_source_batch_bytes": largest_source,
        "payload_and_source_bytes_upper": compact + largest_source,
        "materialize_seconds": materialized - started, "audit_sort_and_hash_seconds": monotonic() - materialized,
        "canonical_masked_pairs_sha256": before,
    }, original_padded, rebatch, group_hashes


def inspect_block(streams, block):
    physical = {}
    sorted_physical = {}
    rebatch_receipts = {}
    windows = []
    for bucket in BATCHES_PER_BLOCK:
        width = BATCHES_PER_BLOCK[bucket]
        for start in range(block * width, (block + 1) * width, WINDOW):
            stats, a, b, hashes = inspect_window(streams, bucket, start)
            windows.append(stats)
            assert not physical.keys() & a.keys()
            physical.update(a)
            sorted_physical.update(b)
            rebatch_receipts.update(hashes)
    base = block * BLOCK_STEPS
    original_critical, sorted_critical = 0, 0
    for step in range(base, base + BLOCK_STEPS):
        original_critical += max(physical[step, rank] for rank in (0, 1))
        sorted_critical += max(sorted_physical[step, rank] for rank in (0, 1))
    return {
        "block": block, "steps": [base, base + BLOCK_STEPS - 1], "windows": windows,
        "padded_nt_slowest_rank_b0": original_critical, "padded_nt_slowest_rank_sorted": sorted_critical,
    }, rebatch_receipts


def summarize(windows):
    true = sum(item["true_nt"] for item in windows)
    base = sum(item["padded_nt_b0"] for item in windows)
    new = sum(item["padded_nt_sorted"] for item in windows)
    materialize = [item["materialize_seconds"] for item in windows]
    return {
        "windows": len(windows), "pairs": sum(item["pairs"] for item in windows),
        "effective_nt": true, "b0_padded_nt": base, "sorted_padded_nt": new,
        "b0_padding_fraction": 1 - true / base, "sorted_padding_fraction": 1 - true / new,
        "padded_work_fraction_saved": 1 - new / base,
        "largest_compact_window_bytes": max(item["largest_compact_input_bytes"] for item in windows),
        "largest_compact_plus_one_source_batch_bytes_upper": max(item["payload_and_source_bytes_upper"] for item in windows),
        "materialize_seconds_median": median(materialize), "materialize_seconds_max": max(materialize),
        "materialize_seconds_total": sum(materialize),
        "audit_sort_and_hash_seconds_mean": fmean(item["audit_sort_and_hash_seconds"] for item in windows),
    }


def streams_for(index, facts, seed):
    return [PairStream(index, facts, seed, rank) for rank in (0, 1)]


def run(index, block_count):
    n_blocks = STEPS // BLOCK_STEPS
    assert n_blocks * BLOCK_STEPS == STEPS
    blocks = sorted(random.Random(BLOCK_SAMPLE_SEED).sample(range(n_blocks), block_count))
    facts_path = index.with_suffix(".json")
    facts = json.loads(facts_path.read_text())
    all_windows, summary = [], {}
    replays = []
    for seed in SEEDS:
        streams = streams_for(index, facts, seed)
        records = []
        for block in blocks:
            result, work = inspect_block(streams, block)
            records.append(result)
            if block == blocks[-1]:
                restart = block * BLOCK_STEPS + 7
                replay, hashes = inspect_block(streams_for(index, facts, seed), block)
                tail = {key: value for key, value in work.items() if key[0] >= restart}
                assert tail == {key: value for key, value in hashes.items() if key[0] >= restart}
                assert [window["canonical_masked_pairs_sha256"] for window in result["windows"]] == [
                    window["canonical_masked_pairs_sha256"] for window in replay["windows"]
                ]
                replays.append({"seed": seed, "restart_step": restart, "remaining_rank_batches": len(tail),
                                "ordered_masked_inputs_identical": True})
        windows = [window for block in records for window in block["windows"]]
        critical_b0 = sum(block["padded_nt_slowest_rank_b0"] for block in records)
        critical_sorted = sum(block["padded_nt_slowest_rank_sorted"] for block in records)
        summary[str(seed)] = {
            "buckets": {bucket: summarize([row for row in windows if row["bucket"] == bucket])
                        for bucket in BATCHES_PER_BLOCK},
            "combined": summarize(windows),
            "slowest_rank_padded_nt_b0": critical_b0, "slowest_rank_padded_nt_sorted": critical_sorted,
            "slowest_rank_padded_work_fraction_saved": 1 - critical_sorted / critical_b0,
            "sampled_blocks": records,
        }
        all_windows.extend(windows)
    aggregate = summarize(all_windows)
    conservative_window_bytes = {
        bucket: WINDOW * PAIR_BATCH_SIZES[bucket] * 2 * (LENGTH_LIMIT[bucket] - 1) * TRACKS
        for bucket in BATCHES_PER_BLOCK
    }
    a = sum(seed["slowest_rank_padded_nt_b0"] for seed in summary.values())
    b = sum(seed["slowest_rank_padded_nt_sorted"] for seed in summary.values())
    return {
        "status": "complete", "architecture": "B0 data stream and binary six-track masks",
        "scope": "CPU audit of padding and deterministic rebatching, without encoder training",
        "index": str(index.resolve()), "index_manifest_sha256": file_sha(facts_path),
        "pair_stream_source_sha256": file_sha(HERE / "train.py"), "window_batches": WINDOW,
        "sample_blocks_per_seed": block_count, "block_selection_seed": BLOCK_SAMPLE_SEED,
        "sampled_steps_per_seed": block_count * BLOCK_STEPS, "full_step_limit": STEPS,
        "full_bucket_batch_counts": {bucket: width * n_blocks for bucket, width in BATCHES_PER_BLOCK.items()},
        "full_bucket_window_counts": {bucket: width * n_blocks // WINDOW for bucket, width in BATCHES_PER_BLOCK.items()},
        "combined_seeds": aggregate, "combined_slowest_rank_padded_work_fraction_saved": 1 - b / a,
        "combined_slowest_rank_padded_nt_b0": a, "combined_slowest_rank_padded_nt_sorted": b,
        "theoretical_max_compact_window_bytes": conservative_window_bytes,
        "sha_replays": replays, "by_training_seed": summary,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default=INDEX, type=Path)
    parser.add_argument("--blocks", default=10, type=int)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if not 1 <= args.blocks <= STEPS // BLOCK_STEPS or args.out.exists():
        parser.error("Use a new output path and a sample of 1–50 aligned blocks.")
    torch.set_num_threads(1)
    result = run(args.index, args.blocks)
    assert not torch.cuda.is_initialized()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps({key: value for key, value in result.items() if key != "by_training_seed"}, indent=2))


if __name__ == "__main__":
    main()
