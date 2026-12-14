"""Verify the checksums of the locally delivered project snapshot."""

import argparse
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "PACKAGE_MANIFEST.json"
EXCLUDED = {".git", ".venv", "__pycache__", "download"}


def inventory():
    for path in sorted(ROOT.rglob("*")):
        relative = path.relative_to(ROOT)
        if (path == MANIFEST or path.name == ".DS_Store" or not path.is_file()
                or EXCLUDED.intersection(relative.parts)
                or path.suffix == ".pyc"
                or relative.parts[0] == "report" and path.suffix in {".aux", ".log", ".blg", ".bbl", ".synctex"}):
            continue
        yield relative.as_posix(), path


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(65536), b""):
            digest.update(block)
    return {"size": path.stat().st_size, "sha256": digest.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="freeze the current project snapshot")
    args = parser.parse_args()
    current = {relative: checksum(path) for relative, path in inventory()}
    if args.write:
        MANIFEST.write_text(json.dumps({"files": current}, indent=2) + "\n")
        print(f"Recorded {len(current)} files")
        return
    expected = json.loads(MANIFEST.read_text())["files"]
    missing = expected.keys() - current.keys()
    added = current.keys() - expected.keys()
    changed = [name for name in expected.keys() & current.keys() if expected[name] != current[name]]
    if missing or added or changed:
        raise ValueError(f"Missing files: {sorted(missing)}; new files: {sorted(added)}; "
                         f"changed files: {sorted(changed)}")
    print(f"Verified {len(expected)} files")


if __name__ == "__main__":
    main()
