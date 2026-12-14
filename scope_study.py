"""Generate and evaluate anonymous command languages with held-out chain depths."""

import argparse
import json
import random
from pathlib import Path

from src.data import PROJECT, read_pairs, write_pairs
from src.scope import ScopeLearner


def make_world(seed, side):
    rng = random.Random(seed)
    tokens = rng.sample(range(100, 1000), 10)
    primitives = {f"w{n}": f"A{i}" for n, i in zip(tokens[:4], rng.sample(range(100, 1000), 4))}
    counts = rng.sample([2, 3, 4, 5], 4)
    prefixes = dict(zip((f"w{n}" for n in tokens[4:6]), counts[:2]))
    suffixes = dict(zip((f"w{n}" for n in tokens[6:8]), counts[2:]))
    order = dict(zip((f"w{n}" for n in tokens[8:]), rng.sample([False, True], 2)))
    leaves = {}
    for token, action in primitives.items():
        leaves[(token,)] = [action]
        for prefix, count in prefixes.items():
            leaves[(prefix, token)] = [action] * count
        for suffix, count in suffixes.items():
            leaves[(token, suffix)] = [action] * count

    def example(phrases, connectives):
        # Build the gold list by folding evaluated clauses in the declared direction.
        # The generator has no dependency on the learned representation.
        text = list(phrases[0])
        for glue, clause in zip(connectives, phrases[1:]):
            text.extend((glue, *clause))
        if side == "left":
            output = list(leaves[phrases[0]])
            for glue, clause in zip(connectives, phrases[1:]):
                part = leaves[clause]
                output = part + output if order[glue] else output + part
        else:
            output = list(leaves[phrases[-1]])
            for glue, clause in reversed(list(zip(connectives, phrases[:-1]))):
                part = leaves[clause]
                output = output + part if order[glue] else part + output
        return tuple(text), tuple(output)

    vocabulary = list(leaves)
    connectives = list(order)
    train = {words: tuple(actions) for words, actions in leaves.items()}
    for a in vocabulary:
        for b in vocabulary:
            for glue in connectives:
                words, output = example((a, b), (glue,))
                train[words] = output

    def sample(depth, number, excluded):
        seen = {}
        while len(seen) < number:
            words, output = example(rng.choices(vocabulary, k=depth), rng.choices(connectives, k=depth - 1))
            if words not in excluded:
                seen[words] = output
        return seen

    train.update(sample(3, 600, train))
    dev = sample(3, 240, train)
    test = {}
    for depth in (4, 5, 6):
        test.update(sample(depth, 600, {}))
    world = {"seed": seed, "association": side, "primitives": primitives, "prefixes": prefixes,
             "suffixes": suffixes, "reverse": order, "training_depths": [1, 2, 3], "test_depths": [4, 5, 6]}
    return world, [("train", train), ("dev", dev), ("test", test)]


def evaluate_world(directory):
    model = ScopeLearner().fit(read_pairs(directory / "train.txt"))
    test = read_pairs(directory / "test.txt")
    summary = {"learned_scope": model.association, "evidence": model.scope_evidence, "by_depth": {}}
    with (directory / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for command, gold in test:
            n = sum(token in model.infix for token in command) + 1
            learned = model.predict_with_scope(command)
            fixed = model.predict_with_scope(command, "right")
            part = summary["by_depth"].setdefault(str(n), {"correct": 0, "fixed_right_correct": 0, "rows": 0})
            part["correct"] += learned == gold
            part["fixed_right_correct"] += fixed == gold
            part["rows"] += 1
            file.write(json.dumps({"command": command, "gold": gold, "learned": learned, "fixed_right": fixed,
                                   "depth": n}, separators=(",", ":")) + "\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=PROJECT / "data" / "scope")
    parser.add_argument("--results", type=Path, default=PROJECT / "results" / "scope")
    args = parser.parse_args()
    summary = []
    for i, seed in enumerate(range(801, 809)):
        side = "left" if i % 2 == 0 else "right"
        data_dir = args.data / str(seed)
        world, parts = make_world(seed, side)
        for part, rows in parts:
            write_pairs(data_dir / f"{part}.txt", rows.items())
        (data_dir / "generator_config.json").write_text(json.dumps(world, indent=2) + "\n")
        scores = evaluate_world(data_dir)
        out = args.results / str(seed)
        out.mkdir(parents=True, exist_ok=True)
        (data_dir / "predictions.jsonl").replace(out / "predictions.jsonl")
        summary.append({"seed": seed, "generator_scope": side, **scores})
        print(json.dumps(summary[-1]), flush=True)
    (args.results / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
