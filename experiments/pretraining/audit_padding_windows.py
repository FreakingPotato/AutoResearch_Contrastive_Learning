"""Compare theoretical window sizes on the same real B0 pairs, on CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from time import monotonic

import torch

from adaptive_evidence import file_sha
from audit_padding_v1 import (
    BLOCK_SAMPLE_SEED, HERE, INDEX, LENGTH_LIMIT, PAIR_BATCH_SIZES, SEEDS, STEPS, TRACKS,
    materialize, masked_view_digest, source_key, streams_for,
)
from train import write_json

WIDTHS = (3, 9, 27)
MACRO_STEPS = 2 * max(WIDTHS)


def source_batch_ranges(start, count):
    return {"long": (start // 2, count // 2), "short": (start * 3 // 2, count * 3 // 2)}


def compare_chunk(streams, bucket, begin, n_batches):
    """Read a common chunk once, then calculate each padding layout separately."""
    records = []
    reference = {}
    for start in range(begin, begin + n_batches, 9):
        pairs, padded, _ = materialize(streams, bucket, start)
        records.extend(pairs)
        reference.update(padded)
    size = PAIR_BATCH_SIZES[bucket]
    assert n_batches * size == len(records)
    layouts = {0: reference}
    raw_peak = {}
    unchanged_tail = {}
    for width in WIDTHS:
        assigned = {}
        raw_peak[width] = unchanged_tail[width] = 0
        for offset in range(0, n_batches, width):
            available = min(width, n_batches - offset)
            source = records[offset * size:(offset + available) * size]
            if available < width:
                unchanged_tail[width] += available
                for i in range(available):
                    key = source_key(bucket, begin + offset + i)
                    assigned[key] = reference[key]
                continue
            raw_peak[width] = max(raw_peak[width], sum(pair.bytes for pair in source))
            ordered = sorted(source, key=lambda pair: (pair.longest_view, pair.batch, pair.position))
            assert sorted(map(id, source)) == sorted(map(id, ordered))
            for index in range(width):
                key = source_key(bucket, begin + offset + index)
                group = ordered[index * size:(index + 1) * size]
                assigned[key] = 2 * size * max(pair.longest_view for pair in group)
        assert set(assigned) == set(reference)
        layouts[width] = assigned
    provenance = {
        "bucket": bucket, "start_batch": begin, "batches": n_batches, "pairs": len(records),
        "true_nt": sum(sum(pair.lengths) for pair in records),
        "canonical_masked_pairs_sha256": masked_view_digest(records),
        "compact_window_bytes_max": raw_peak, "unchanged_tail_batches": unchanged_tail,
    }
    return provenance, layouts


def audit(index, count):
    manifest = index.with_suffix(".json")
    facts = json.loads(manifest.read_text())
    complete, tail = divmod(STEPS, MACRO_STEPS)
    offsets = [block * MACRO_STEPS for block in sorted(random.Random(BLOCK_SAMPLE_SEED).sample(range(complete), count))]
    spans = [(offset, MACRO_STEPS) for offset in offsets]
    spans.append((complete * MACRO_STEPS, tail))
    totals = defaultdict(int)
    critical = defaultdict(int)
    per_bucket = defaultdict(lambda: defaultdict(int))
    peak = defaultdict(lambda: defaultdict(int))
    tail_batches = defaultdict(lambda: defaultdict(int))
    provenance = []
    started = monotonic()
    for seed in SEEDS:
        streams = streams_for(index, facts, seed)
        for start, steps in spans:
            layouts = {width: {} for width in (0, *WIDTHS)}
            for bucket, (first, length) in source_batch_ranges(start, steps).items():
                for batch in range(first, first + length, max(WIDTHS)):
                    n_batches = min(max(WIDTHS), first + length - batch)
                    row, comparison = compare_chunk(streams, bucket, batch, n_batches)
                    provenance.append({"seed": seed, **row})
                    for width, plan in comparison.items():
                        assert not layouts[width].keys() & plan.keys()
                        layouts[width].update(plan)
                        per_bucket[bucket][width] += sum(plan.values())
                    for width in WIDTHS:
                        peak[bucket][width] = max(peak[bucket][width], row["compact_window_bytes_max"][width])
                        tail_batches[bucket][width] += row["unchanged_tail_batches"][width]
            for width, plan in layouts.items():
                assert len(plan) == steps * 2
                totals[width] += sum(plan.values())
                critical[width] += sum(max(plan[step, rank] for rank in (0, 1)) for step in range(start, start + steps))

    true = sum(row["true_nt"] for row in provenance)
    result = {}
    for width in (0, *WIDTHS):
        result[str(width)] = {
            "padded_nt": totals[width], "padding_fraction": 1 - true / totals[width],
            "padded_work_fraction_saved": 1 - totals[width] / totals[0],
            "slowest_rank_padded_nt": critical[width], "slowest_rank_work_fraction_saved": 1 - critical[width] / critical[0],
            "by_bucket": {
                bucket: {
                    "padded_nt": per_bucket[bucket][width],
                    "padded_work_fraction_saved": 1 - per_bucket[bucket][width] / per_bucket[bucket][0],
                    "largest_compact_window_bytes": peak[bucket].get(width),
                    "compact_window_capacity_bytes": width * PAIR_BATCH_SIZES[bucket] * 2 * (LENGTH_LIMIT[bucket] - 1) * TRACKS,
                    "unchanged_tail_batches": tail_batches[bucket].get(width, 0),
                }
                for bucket in BATCHES_PER_BLOCK
            },
        }
    return {
        "status": "complete", "purpose": "same-sample padding sensitivity, no model or window selection",
        "index_manifest_sha256": file_sha(manifest), "pair_stream_source_sha256": file_sha(HERE / "train.py"),
        "audited_script_sha256": file_sha(Path(__file__)), "materializer_source_sha256": file_sha(HERE / "audit_padding_v1.py"),
        "seed_values": SEEDS, "spans": spans, "pairs": sum(row["pairs"] for row in provenance), "effective_nt": true,
        "windows": result, "wall_seconds": monotonic() - started, "canonical_samples": provenance,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=INDEX)
    parser.add_argument("--macroblocks", type=int, default=4)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 1 <= args.macroblocks <= STEPS // MACRO_STEPS or args.out.exists():
        parser.error("Choose a fresh output and a valid sample of complete 54-step blocks.")
    torch.set_num_threads(1)
    result = audit(args.index, args.macroblocks)
    assert not torch.cuda.is_initialized()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, result)
    print(json.dumps({name: value for name, value in result.items() if name != "canonical_samples"}, indent=2))


# Both buckets use the original B0 row sizes and the same sampled offsets.
BATCHES_PER_BLOCK = ("long", "short")

if __name__ == "__main__":
    main()
