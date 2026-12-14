"""Reproduce the SCAN Transformer suite and the 9-vs-30-epoch budget control."""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

from src.data import PROJECT, split_file


SPLITS = ("jump", "mcd2", "simple", "length", "mcd1", "mcd3")
CONTROL_SPLITS = ("simple", "mcd2")
MODEL_ARGS = ("--width", "64", "--heads", "4", "--encoder-layers", "2", "--decoder-layers", "2",
              "--ff-width", "128", "--dropout", "0.1", "--lr", "0.002", "--warmup-steps", "100",
              "--batch-size", "128", "--max-actions", "64")
SHARED_ARGS = ("--threads", "2", "--eval-batch-size", "128")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    pending.replace(path)


def child_cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def launch(mode, run, args):
    directory = Path(run["directory"])
    directory.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "neural_baseline.py", mode, *SHARED_ARGS, *map(str, args)]
    label = f"{mode} {run['split']} seed={run['seed']}"
    print(f"Starting {label}", flush=True)
    begin = time.monotonic()
    cpu_begin = child_cpu_seconds()
    with (directory / f"{mode}.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=PROJECT, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(f"[{label}] {line.rstrip()}", flush=True)
            if process.wait():
                raise subprocess.CalledProcessError(process.returncode, command)
    duration = dict(wall_seconds=time.monotonic() - begin, cpu_seconds=child_cpu_seconds() - cpu_begin)
    print(f"Finished {label} in {duration['wall_seconds']:.1f} s wall, "
          f"{duration['cpu_seconds']:.1f} CPU s", flush=True)
    return dict(command=command, **duration)


def fit(output, split, seed, epochs=9):
    directory = output / split / f"seed-{seed}"
    run = dict(split=split, seed=seed, directory=str(directory))
    options = [*MODEL_ARGS, "--epochs", epochs, "--seed", seed, "--holdout-seed", 1729,
               "--holdout-fraction", 0.1, "--train", split_file(split, "train"),
               "--output", directory / "train"]
    if split.startswith("mcd"):
        options.extend(["--validation", split_file(split, "dev")])
    run["train_execution"] = launch("train", run, options)
    run["train"] = read_json(directory / "train" / "metrics.json")
    return run


def final_eval(run):
    directory = Path(run["directory"])
    output = directory / "test"
    run["eval_execution"] = launch("eval", run, ["--checkpoint", directory / "train" / "checkpoint.pt",
                                                "--test", split_file(run["split"], "test"),
                                                "--output", output])
    run["test"] = read_json(output / "metrics.json")
    if run["train"]["checkpoint"]["sha256"] != run["test"]["checkpoint"]["sha256"]:
        raise ValueError(f"evaluated checkpoint differs from selected checkpoint at {directory}")
    write_json(directory / "metrics.json", run)


def budget_control(output, standard):
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    cpu_start = child_cpu_seconds()
    longer = [fit(output, split, 42, epochs=30) for split in CONTROL_SPLITS]
    for run in longer:
        final_eval(run)
    standard_runs = {run["split"]: run for run in standard["runs"] if run["seed"] == 42}
    comparison = []
    for run in longer:
        shorter = standard_runs[run["split"]]
        scores = []
        for result in (shorter, run):
            scores.append(dict(epochs=result["train"]["epochs"], best_epoch=result["train"]["best_epoch"],
                               dev_accuracy=result["train"]["validation"]["accuracy"],
                               test_accuracy=result["test"]["accuracy"], test_correct=result["test"]["correct"],
                               test_rows=result["test"]["rows"]))
        comparison.append(dict(split=run["split"], scores=scores))
    summary = dict(runs=longer, comparison=comparison, wall_seconds=time.monotonic() - start,
                   cpu_seconds=child_cpu_seconds() - cpu_start)
    write_json(output / "summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "transformer")
    parser.add_argument("--extra-seeds", choices=("auto", "always", "never"), default="auto",
                        help="repeat MCD2 with seeds 43 and 44 if budget permits, force, or skip")
    parser.add_argument("--budget-output", type=Path, help="directory for the 30-epoch control runs")
    parser.add_argument("--standard-only", action="store_true", help="skip the 30-epoch control")
    args = parser.parse_args()
    output = args.output.resolve()
    budget_output = (args.budget_output or output.with_name(output.name + "_budget")).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if (output / "summary.json").exists() or any((output / split).exists() for split in SPLITS):
        parser.error("choose a fresh --output directory for a new experiment")
    if not args.standard_only and (budget_output == output or (budget_output / "summary.json").exists()
                                   or any((budget_output / split).exists() for split in CONTROL_SPLITS)):
        parser.error("choose a separate, fresh --budget-output directory")
    start = time.monotonic()
    runs = [fit(output, split, 42) for split in SPLITS]
    mcd2 = next(run for run in runs if run["split"] == "mcd2")["train_execution"]
    wall_estimate = time.monotonic() - start + 2.4 * mcd2["wall_seconds"] + 90
    cpu_estimate = child_cpu_seconds() + 2.4 * mcd2["cpu_seconds"] + 110
    add_extras = args.extra_seeds == "always" or (args.extra_seeds == "auto" and wall_estimate <= 14 * 60)
    budget = dict(mode=args.extra_seeds, included=add_extras,
                  projected_wall_seconds=wall_estimate, projected_cpu_seconds=cpu_estimate)
    print(f"MCD2 extra seed decision {json.dumps(budget)}", flush=True)
    if add_extras:
        runs.extend(fit(output, "mcd2", seed) for seed in (43, 44))
    print("All selected checkpoints are frozen. Starting official test evaluation.", flush=True)
    summary = dict(python=platform.python_version(), platform=platform.platform(), torch=version("torch"),
                   extra_seed_decision=budget, runs=[])
    for run in runs:
        final_eval(run)
        summary["runs"].append(run)
        summary["pipeline_wall_seconds"] = time.monotonic() - start
        summary["pipeline_cpu_seconds"] = child_cpu_seconds()
        write_json(output / "summary.json", summary)
    if not args.standard_only:
        budget_control(budget_output, summary)


if __name__ == "__main__":
    main()
