"""Read SCAN pairs and name the original and MCD split files."""

from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


PROJECT = Path(__file__).resolve().parents[1]
Words = Tuple[str, ...]
Pair = Tuple[Words, Words]

SPLITS = {
    "simple": ("simple_split", "simple"),
    "jump": ("add_prim_split", "addprim_jump"),
    "turn_left": ("add_prim_split", "addprim_turn_left"),
    "length": ("length_split", "length"),
    "around_right": ("template_split", "template_around_right"),
    "jump_around_right": ("template_split", "template_jump_around_right"),
    "opposite_right": ("template_split", "template_opposite_right"),
    "right": ("template_split", "template_right"),
    **{f"mcd{i}": ("mcd", f"mcd{i}") for i in range(1, 4)},
}


def split_file(split: str, part: str, root: Path = PROJECT / "data") -> Path:
    directory, name = SPLITS[split]
    if directory == "mcd":
        return root / directory / f"{name}_{part}.txt"
    if part not in {"train", "test"}:
        raise ValueError(f"{split} only has official train and test files")
    return root / "scan" / directory / f"tasks_{part}_{name}.txt"


def read_pairs(path: Path) -> List[Pair]:
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        command, sep, output = line.partition(" OUT:")
        if not command.startswith("IN:") or not sep or not command[3:].strip():
            raise ValueError(f"{path}:{number}: expected IN: command OUT: actions")
        rows.append((tuple(command[3:].split()), tuple(output.split())))
    if not rows:
        raise ValueError(f"No examples in {path}")
    return rows


def write_pairs(path: Path, rows: Iterable[Pair]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for command, output in rows:
            file.write(f"IN: {' '.join(command)} OUT: {' '.join(output)}\n")


def unique_pairs(rows: Iterable[Pair]) -> Dict[Words, Words]:
    grouped = defaultdict(set)
    for command, actions in rows:
        grouped[command].add(actions)
    for command, values in grouped.items():
        if len(values) != 1:
            raise ValueError(f"Conflicting labels for {' '.join(command)}")
    return {command: next(iter(values)) for command, values in grouped.items()}
