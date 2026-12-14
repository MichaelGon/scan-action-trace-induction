"""Run the pointer study with all checkpoint selection completed before scoring."""

import argparse
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from neural_trace import checkpoint_score, sha256
from src.data import PROJECT, split_file


SPLITS = ("simple", "jump", "length", "mcd1", "mcd2", "mcd3")
ABLATION_SPLITS = ("length", "mcd1", "mcd2", "mcd3")
SEEDS = (42, 43, 44)
TRAIN_FILES = ("weights.pt", "training.json")
SCORE_FILES = ("predictions.jsonl", "metrics.json")


def command(mode, params, log):
    args = [sys.executable, "neural_trace.py", mode, *map(str, params)]
    print(" ".join(args), flush=True)
    try:
        with log.open("w", encoding="utf-8") as file:
            subprocess.run(args, cwd=PROJECT, stdout=file, stderr=subprocess.STDOUT, check=True)
    except subprocess.CalledProcessError:
        print(log.read_text()[-5000:], file=sys.stderr, flush=True)
        raise


def cached_metadata(out, files, expected):
    paths = [out / name for name in files]
    if not any(path.exists() for path in paths):
        return None
    if not all(path.is_file() for path in paths):
        raise ValueError(f"Incomplete saved artifacts in {out}. Use a separate --output to rerun.")
    saved = json.loads(paths[-1].read_text(encoding="utf-8"))
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Saved artifacts in {out} do not match this run. Use a separate --output.")
    return saved


def fitted(out, expected):
    saved = cached_metadata(out, TRAIN_FILES, expected)
    if saved is not None:
        if saved["weights_sha256"] != sha256(out / "weights.pt"):
            raise ValueError(f"Checkpoint hash mismatch in {out}")
        selected = max(saved["history"], key=checkpoint_score)["epoch"]
        if selected != saved["selected_epoch"]:
            raise ValueError(f"{out}: uniform criterion selects epoch {selected}, "
                             f"saved epoch is {saved['selected_epoch']}. Use a separate --output.")
    return saved


def publish(mode, options, out, files):
    out.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{mode}-", dir=out) as stage:
        command(mode, [*options, "--output", stage], out / f"{mode}.log")
        for name in files:
            (Path(stage) / name).rename(out / name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("fit", "score", "both"), default="both")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "pointer")
    args = parser.parse_args()
    runs = [("aligned", split, seed) for split in SPLITS for seed in SEEDS]
    runs.extend(("no_alignment", split, seed) for split in ABLATION_SPLITS for seed in SEEDS)
    started = perf_counter()
    for mode in ("train", "evaluate"):
        if args.stage == "fit" and mode == "evaluate" or args.stage == "score" and mode == "train":
            continue
        for variant, split, seed in runs:
            out = args.output.resolve() / variant / split / f"seed-{seed}"
            train_file = split_file(split, "train")
            dev_file = split_file(split, "dev") if split.startswith("mcd") else None
            weight = 0.7 if variant == "aligned" else 0.0
            source = ["--train", train_file, "--threads", args.threads]
            expected = dict(width=96, seed=seed, train_sha256=sha256(train_file),
                            dev_sha256=sha256(dev_file) if dev_file else None, alignment_weight=weight,
                            batch_size=128, lr=0.003, max_length=64)
            if mode == "train":
                if fitted(out, dict(expected, epochs=args.epochs, threads=args.threads)) is not None:
                    continue
                options = ["--seed", seed, "--epochs", args.epochs, "--width", 96,
                           "--alignment-weight", weight, "--batch-size", 128, "--max-length", 64,
                           "--lr", 0.003]
                if dev_file:
                    options += ["--dev", dev_file]
                publish(mode, source + options, out, TRAIN_FILES)
            else:
                saved = fitted(out, expected)
                if saved is None:
                    raise ValueError(f"Fit the checkpoint before scoring {out}")
                test = split_file(split, "test")
                expected_score = dict(test_sha256=sha256(test), checkpoint_sha256=saved["weights_sha256"],
                                      selected_epoch=saved["selected_epoch"])
                if cached_metadata(out, SCORE_FILES, expected_score) is not None:
                    continue
                options = ["--checkpoint", out / "weights.pt", "--test", test, "--batch-size", 128]
                publish(mode, source + options, out, SCORE_FILES)
            print(f"Finished {mode} {variant}/{split}/{seed} at {perf_counter() - started:.1f}s", flush=True)


if __name__ == "__main__":
    main()
