"""Train the same direct Transformer in each of the eight scope languages."""

import json
import subprocess
import sys

from src.data import PROJECT
from verify_project import sha


def main():
    worlds = range(801, 809)
    for seed in worlds:
        data = PROJECT / "data" / "scope" / str(seed)
        out = PROJECT / "results" / "scope_transformer" / str(seed)
        fitted = out / "fit" / "metrics.json"
        weights = out / "fit" / "checkpoint.pt"
        if fitted.exists() and weights.exists():
            saved = json.loads(fitted.read_bytes())
            if (saved["epochs"] == 12 and saved["seed"] == 42
                    and saved["train_input"]["sha256"] == sha(data / "train.txt")
                    and saved["validation_input"]["sha256"] == sha(data / "dev.txt")
                    and saved["checkpoint"]["sha256"] == sha(weights)):
                continue
        subprocess.run([sys.executable, "neural_baseline.py", "train",
                        "--train", str(data / "train.txt"), "--validation", str(data / "dev.txt"),
                        "--output", str(out / "fit"), "--epochs", "12", "--seed", "42", "--threads", "2"],
                       cwd=PROJECT, check=True)
    for seed in worlds:
        data = PROJECT / "data" / "scope" / str(seed)
        out = PROJECT / "results" / "scope_transformer" / str(seed)
        metrics = out / "test" / "metrics.json"
        weights = out / "fit" / "checkpoint.pt"
        test = data / "test.txt"
        if metrics.exists() and (out / "test" / "predictions.jsonl").exists():
            saved = json.loads(metrics.read_bytes())
            if saved["checkpoint"]["sha256"] == sha(weights) and saved["test_input"]["sha256"] == sha(test):
                continue
        subprocess.run([sys.executable, "neural_baseline.py", "eval", "--threads", "2",
                        "--checkpoint", str(weights), "--test", str(test), "--output", str(out / "test")],
                       cwd=PROJECT, check=True)


if __name__ == "__main__":
    main()
