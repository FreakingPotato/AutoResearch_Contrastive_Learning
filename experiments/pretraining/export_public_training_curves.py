"""Export training-curve provenance and lossless CSV shards by method and seed."""

import argparse
import csv
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path, PurePosixPath
import re

from export_public_status import encoded
from panel_common import HERE, atomic_json
from plot_current_training_curves import FIELDS, STEM
from report import write_temporary


PUBLIC = f"public-{STEM}"


def csv_bytes(rows):
    output = StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(FIELDS)
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def verify_relative_files(value):
    if isinstance(value, list):
        for item in value:
            verify_relative_files(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key == "file":
                path = PurePosixPath(item)
                if path.is_absolute() or ".." in path.parts or "\\" in item or "://" in item:
                    raise ValueError(f"Expected a relative artifact path: {item}")
            else:
                verify_relative_files(item)


def split_snapshot(snapshot, native_rows):
    expected = []
    groups = {}
    curves = []
    for curve in snapshot["curves"]:
        method, seed = curve["method"], curve["training_seed"]
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9-]*", method) or type(seed) is not int or seed < 0:
            raise ValueError("A training curve has an invalid method or seed")
        name = f"{method}-s{seed}"
        points = curve["points"]
        if not points:
            raise ValueError(f"Expected recorded points for {curve['chain']}")
        rows = []
        for point in points:
            if (tuple(point[key] for key in ("chain", "method", "training_seed"))
                    != (curve["chain"], method, seed) or set(point) != set(FIELDS)):
                raise ValueError(f"Point identity or columns differ from its curve: {curve['chain']}")
            rows.append(["" if point[key] is None else str(point[key]) for key in FIELDS])
        expected.extend(rows)
        shard = groups.setdefault(name, [])
        last = points[-1]
        curves.append({
            **{key: value for key, value in curve.items() if key != "points"},
            "points_csv": {"shard": name, "first_data_row": len(shard), "rows": len(rows)},
            "end_step": last["step"],
            "cumulative_checkpoint_main_elapsed_seconds": last["cumulative_checkpoint_main_elapsed_seconds"],
            "cumulative_training_loop_seconds": last["cumulative_training_loop_seconds"],
        })
        shard.extend(rows)
    if not expected or native_rows != expected:
        raise ValueError("The native JSON and 20-column CSV differ in values or order")

    files = {}
    shards = {}
    for name, rows in groups.items():
        data = csv_bytes(rows)
        digest = sha256(data).hexdigest()
        path = f"{PUBLIC}/{name}-{digest[:12]}.csv"
        files[path] = data
        shards[name] = {"file": path, "sha256": digest, "rows": len(rows), "bytes": len(data)}
    for curve in curves:
        reference = curve["points_csv"]
        shard = shards[reference["shard"]]
        reference.update(file=shard["file"], sha256=shard["sha256"], shard_rows=shard["rows"], bytes=shard["bytes"])

    index = {
        **{key: value for key, value in snapshot.items() if key != "curves"},
        "curves": curves,
        "point_csv_columns": FIELDS,
        "point_count": len(expected),
        "point_csv_shards": shards,
        "point_csv_order": "Read the curves in array order and their zero-based point row slices without the CSV header.",
    }
    verify_relative_files(index)
    return index, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "report" / f"{STEM}.json")
    parser.add_argument("--output", type=Path, default=HERE / "report")
    args = parser.parse_args()
    source = args.source.read_bytes()
    raw_csv = args.source.with_suffix(".csv").read_bytes()
    reader = csv.reader(StringIO(raw_csv.decode("utf-8"), newline=""))
    if next(reader, None) != list(FIELDS):
        raise ValueError("The native training CSV has unexpected columns")
    index, files = split_snapshot(json.loads(source), list(reader))
    index["native_snapshot_sha256"] = sha256(source).hexdigest()
    index["native_csv_sha256"] = sha256(raw_csv).hexdigest()
    encoded(index)

    for relative, data in files.items():
        path = args.output / relative
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"The content-addressed CSV differs: {relative}")
    (args.output / PUBLIC).mkdir(parents=True, exist_ok=True)
    for relative, data in files.items():
        path = args.output / relative
        if not path.exists():
            write_temporary(path, lambda handle: handle.write(data.decode("utf-8")))
        if path.read_bytes() != data:
            raise ValueError(f"The written CSV does not match the export: {relative}")
    target = args.output / f"{PUBLIC}.json"
    atomic_json(target, index)
    print(json.dumps({"points": index["point_count"], "csv_files": len(files), "summary_bytes": target.stat().st_size}))


if __name__ == "__main__":
    main()
