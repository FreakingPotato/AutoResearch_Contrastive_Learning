"""Split a local report snapshot into a small index and immutable result files."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile

from panel_common import HERE, PANEL_SHA256, atomic_json, load_panel


def encoded(value):
    data = json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n"
    for literal in re.findall(r'"(?:[^"\\]|\\.)*"', data):
        decoded = json.loads(literal)
        if re.search(r"(?:^|\s)(?:/[^\s]+|[a-zA-Z]:[\\/]|\\\\|file://)", decoded) or "/home/" in decoded:
            raise ValueError("The public artifact contains an absolute host path.")
    return data.encode()


def result_file(directory, model_id, data):
    path = directory / f"{model_id}.json"
    if path.is_file():
        if path.read_bytes() != data:
            raise ValueError(f"The existing result for {model_id} differs from the snapshot.")
        return False
    with NamedTemporaryFile(dir=directory, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            handle.write(data)
            handle.flush()
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != data:
                    raise ValueError(f"Another export wrote a conflicting result for {model_id}.")
                return False
        finally:
            temporary.unlink(missing_ok=True)
    return True


def split_snapshot(snapshot, repo_prefix):
    if snapshot["panel_sha256"] != PANEL_SHA256:
        raise ValueError("The status snapshot uses an unexpected validation panel.")
    panel = load_panel()
    expected = {(dataset, target, seed) for dataset, spec in panel["datasets"].items()
                for target in spec["targets"] for seed in panel["exploration_seeds"]}
    if len(expected) != 144:
        raise ValueError("The published validation panel must have 144 units.")
    index = snapshot.copy()
    results, file_hashes = {}, {}
    used_ids = set()
    for section, id_key in (("experiments", "experiment"), ("mature_controls", "model")):
        index[section] = []
        for row in snapshot[section]:
            model_id = row[id_key]
            if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._+-]*", model_id) or model_id in used_ids:
                raise ValueError(f"An invalid or duplicate model ID occurs in {section}.")
            used_ids.add(model_id)
            item = {key: value for key, value in row.items() if key != "units"}
            if row["status"] == "validated":
                units = row["units"]
                keys = {(unit["dataset"], unit["target"], unit["seed"]) for unit in units}
                if (len(units) != len(keys) or keys != expected
                        or not row["validation_units"] == row["expected_validation_units"] == len(expected)
                        or any(not math.isfinite(unit["score"]) or not math.isfinite(unit["z"]) for unit in units)):
                    raise ValueError(f"The result for {model_id} does not cover the complete validation panel.")
                payload = {id_key: model_id, "panel_sha256": snapshot["panel_sha256"],
                           "cut": "validation", "units": units}
                data = encoded(payload)
                repo_file = str(repo_prefix / "public-results" / f"{model_id}.json")
                checksum = hashlib.sha256(data).hexdigest()
                item.update(raw_results_file=repo_file, raw_results_sha256=checksum)
                file_hashes[repo_file] = checksum
                results[model_id] = data
            index[section].append(item)
    index["raw_results_manifest"] = file_hashes
    return index, results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=HERE / "report/status.json")
    parser.add_argument("--output", type=Path, default=HERE / "report")
    parser.add_argument("--repo-prefix", type=PurePosixPath, default=PurePosixPath("."),
                        help="Directory of the public index within the publication repository")
    args = parser.parse_args()
    if args.repo_prefix.is_absolute() or ".." in args.repo_prefix.parts:
        parser.error("Use a relative repository prefix without parent traversal.")

    raw = args.source.read_bytes()
    index, results = split_snapshot(json.loads(raw), args.repo_prefix)
    index["source_status_sha256"] = hashlib.sha256(raw).hexdigest()
    encoded(index)
    raw_directory = args.output / "public-results"
    raw_directory.mkdir(parents=True, exist_ok=True)
    # Check the existing batch before publishing individual additions or a new index.
    for model_id, data in results.items():
        path = raw_directory / f"{model_id}.json"
        if path.exists() and path.read_bytes() != data:
            raise ValueError(f"The existing result for {model_id} differs from the snapshot.")
    created = sum(result_file(raw_directory, model_id, data) for model_id, data in results.items())
    index_path = args.output / "public-status.json"
    atomic_json(index_path, index)
    print(f"{len(results)} complete result files, {created} new; index {index_path.stat().st_size:,} bytes")


if __name__ == "__main__":
    main()
