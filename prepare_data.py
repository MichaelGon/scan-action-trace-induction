"""Materialize each MCD split in the order specified by Google's row indices."""

import argparse
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

from src.data import PROJECT, read_pairs, split_file, write_pairs


SCAN_REVISION = "c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f"
SCAN_TASKS = f"https://raw.githubusercontent.com/brendenlake/SCAN/{SCAN_REVISION}/tasks.txt"
GOOGLE_SPLITS = "https://storage.googleapis.com/cfq_dataset/scan-splits.tar.gz"
SOURCE_HASHES = {
    "tasks.txt": "d824c7d9e9149ba497e25f701981dac79954e04bf670d22e5c209f076ac6c89f",
    "scan-splits.tar.gz": "e8fff9d88699abd1b88e8eeb44d199bc9706fb21dd9887c3a928dcb11f140785",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checked_source(local, url, name, cache):
    path = local or (cache / name)
    if local is None and not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(url, timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != SOURCE_HASHES[name]:
            raise ValueError(f"Unexpected bytes from {url}")
        path.write_bytes(data)
    if sha(path) != SOURCE_HASHES[name]:
        raise ValueError(f"Unexpected checksum for {path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", type=Path)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--root", type=Path, default=PROJECT / "data")
    args = parser.parse_args()
    cache = args.root / "download"
    tasks = checked_source(args.tasks, SCAN_TASKS, "tasks.txt", cache)
    archive_path = checked_source(args.archive, GOOGLE_SPLITS, "scan-splits.tar.gz", cache)
    rows = read_pairs(tasks)
    manifest = {"scan_revision": SCAN_REVISION, "sources": SOURCE_HASHES, "mcd": {}}
    with tarfile.open(archive_path) as archive:
        for split in ("mcd1", "mcd2", "mcd3"):
            with archive.extractfile(f"scan-splits/{split}.json") as file:
                indices = json.load(file)
            seen = set()
            manifest["mcd"][split] = {}
            for part in ("train", "dev", "test"):
                subset = indices[f"{part}Idxs"]
                if len(set(subset)) != len(subset) or seen.intersection(subset):
                    raise ValueError(f"Duplicate or overlapping row indices in {split}/{part}")
                if min(subset) < 0 or max(subset) >= len(rows):
                    raise ValueError(f"Out-of-range row index in {split}/{part}")
                seen.update(subset)
                dest = split_file(split, part, args.root)
                write_pairs(dest, (rows[i] for i in subset))
                manifest["mcd"][split][part] = {"rows": len(subset), "sha256": sha(dest)}
    (args.root / "mcd" / "sources.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
