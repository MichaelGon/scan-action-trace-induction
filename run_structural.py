"""Fit and score the trace compiler, induced grammar, and retrieval controls."""

import argparse
import gzip
import hashlib
import json
import random
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import induction
from src.data import PROJECT, SPLITS, read_pairs, split_file, unique_pairs
from src.trace import TraceLearner


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class Retrieval:
    def fit(self, examples):
        rows = sorted(unique_pairs(examples).items())
        self.targets = [output for _, output in rows]
        self.vectorizer = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                                          ngram_range=(1, 3), dtype=np.float32)
        self.lexical = self.vectorizer.fit_transform([" ".join(command) for command, _ in rows])
        return self

    def batch(self, inputs):
        scores = self.vectorizer.transform([" ".join(x) for x in inputs]) @ self.lexical.T
        return [self.targets[i] for i in np.asarray(scores.argmax(axis=1)).ravel()]


def summarize(expected, predicted):
    correct = sum(a == b for a, b in zip(expected, predicted))
    coverage = sum(x is not None for x in predicted)
    return {"correct": correct, "count": len(expected), "em": correct / len(expected),
            "coverage": coverage / len(expected),
            "length_matches": sum(a is not None and len(a) == len(b) for a, b in zip(predicted, expected))}


def rename_probe(train, test, seed=501):
    """Change both alphabets. Fit sees only renamed training pairs."""
    rnd = random.Random(seed)
    inputs = sorted({word for x, _ in train for word in x})
    outputs = sorted({action for _, y in train for action in y})
    tok = dict(zip(inputs, rnd.sample(range(100, 1000), len(inputs))))
    act = dict(zip(outputs, rnd.sample(range(100, 1000), len(outputs))))

    def change(row):
        x, y = row
        return tuple(f"w{tok[w]}" if w in tok else f"unknown:{w}" for w in x), tuple(
            f"a{act[a]}" if a in act else f"unknown:{a}" for a in y)

    changed = TraceLearner().fit(map(change, train))
    pairs = [change(r) for r in test]
    return summarize([y for _, y in pairs], [changed.predict(x) for x, _ in pairs])


def run(split, out):
    train_file = split_file(split, "train")
    train = read_pairs(train_file)
    t = perf_counter()
    trace = TraceLearner().fit(train)
    fit_seconds = {"trace": perf_counter() - t}
    t = perf_counter()
    unprojected = TraceLearner().fit(train, project=False)
    fit_seconds["without_projection"] = perf_counter() - t
    t = perf_counter()
    grammar = induction.fit(train)
    fit_seconds["induced_sync_grammar"] = perf_counter() - t
    t = perf_counter()
    retrieval = Retrieval().fit(train)
    fit_seconds["ngram_retrieval"] = perf_counter() - t
    out.mkdir(parents=True, exist_ok=True)
    (out / "trace_fit.json").write_text(json.dumps(trace.state(), separators=(",", ":")) + "\n")

    test_file = split_file(split, "test")
    test = read_pairs(test_file)
    overlap = set(x for x, _ in train) & set(x for x, _ in test)
    if overlap:
        raise ValueError(f"{split} has {len(overlap)} overlapping commands")
    commands, targets = zip(*test)
    chart = [trace.derive(x) for x in commands]
    predictions = {
        "trace": [trace.render(x, d.trace) if d is not None else None for x, d in zip(commands, chart)],
        "flat_templates": [trace.predict(x, compose=False, factor=False) for x in commands],
        "without_projection": [unprojected.predict(x) for x in commands],
        "induced_sync_grammar": [grammar.predict(x) for x in commands],
        "ngram_retrieval": [target for i in range(0, len(commands), 256)
                            for target in retrieval.batch(commands[i:i + 256])],
    }
    with gzip.open(out / "predictions.jsonl.gz", "wt", encoding="utf-8") as file:
        for i, (command, gold) in enumerate(test):
            record = {"command": command, "gold": gold, "trace_indices": chart[i].trace if chart[i] else None,
                      "derivation": chart[i].steps if chart[i] else None,
                      **{name: values[i] for name, values in predictions.items()}}
            file.write(json.dumps(record, separators=(",", ":")) + "\n")

    lengths = Counter()
    for gold, pred in zip(targets, predictions["trace"]):
        lengths[(len(gold), gold == pred)] += 1
    lengths = {str(n): {"correct": lengths[n, True], "rows": lengths[n, True] + lengths[n, False]}
               for n in sorted({len(y) for y in targets})}
    metrics = {name: summarize(targets, values) for name, values in predictions.items()}
    metrics["renamed_trace"] = rename_probe(train, test)
    summary = {
        "split": split,
        "data": {"train_rows": len(train), "unique_train_commands": len(unique_pairs(train)),
                 "test_rows": len(test), "unique_test_commands": len(unique_pairs(test)),
                 "train_max_actions": max(len(y) for _, y in train), "test_max_actions": max(map(len, targets)),
                 "train_sha256": sha(train_file), "test_sha256": sha(test_file), "command_overlap": len(overlap)},
        "metrics": metrics, "fit_seconds": fit_seconds,
        "trace_rules": trace.audit(), "grammar_rules": len(grammar.rules), "grammar_facts": len(grammar.facts),
        "by_output_length": lengths,
    }
    (out / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", choices=tuple(SPLITS), default=tuple(SPLITS))
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "structural")
    args = parser.parse_args()
    for split in args.splits:
        result = run(split, args.output / split)
        print(split, json.dumps(result["metrics"]), flush=True)


if __name__ == "__main__":
    main()
