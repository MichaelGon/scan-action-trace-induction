"""Compare trace learners and label-selection policies on official SCAN MCD."""

import argparse
import heapq
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

from src.data import PROJECT, read_pairs, split_file
from src.sparse_trace import MaskedInfixTraceLearner, SparseTraceLearner
from src.trace import TraceLearner


LABEL_BUDGETS = (32, 64, 128, 256, 418, 836)
SEEDS = (40, 41, 42, 43, 44)
POLICIES = ("uniform", "length_matched", "coverage")
LEARNERS = {"trace": TraceLearner, "sparse": SparseTraceLearner, "masked_infix": MaskedInfixTraceLearner}


def features(command):
    bordered = ("^", *command, "$")
    return frozenset(bordered[i:i + width] for width in (1, 2, 3)
                     for i in range(len(bordered) - width + 1))


def coverage_order(commands, limit, seed):
    """Select up to `limit` query texts without reading their outputs."""
    sets = [features(cmd) for cmd in commands]
    counts = Counter(token for seq in sets for token in seq)
    weights = {token: 1.0 / math.sqrt(count) for token, count in counts.items()}
    covered = Counter()

    def gain(index):
        return sum(weights[f] / (1 + covered[f]) ** 2 for f in sorted(sets[index])) / len(commands[index])

    rng = random.Random(seed)
    queue = [(-gain(i), rng.random(), i, 0) for i in range(len(commands))]
    heapq.heapify(queue)
    selected = []
    while len(selected) < limit:
        estimate, tie, index, refreshed = heapq.heappop(queue)
        if refreshed != len(selected):
            heapq.heappush(queue, (-gain(index), tie, index, len(selected)))
            continue
        selected.append(index)
        covered.update(sets[index])
    return selected


def length_matched(commands, selected, seed):
    pool = defaultdict(list)
    for i, words in enumerate(commands):
        pool[len(words)].append(i)
    histogram = Counter(len(commands[i]) for i in selected)
    rng = random.Random(f"{seed}:same-lengths")
    output = [i for size, n in sorted(histogram.items()) for i in rng.sample(pool[size], n)]
    rng.shuffle(output)
    return output


def run(study_split, budgets, seeds, learner, part, policies):
    train = read_pairs(split_file(study_split, "train"))
    heldout = read_pairs(split_file(study_split, part))
    texts = [x for x, _ in train]
    if len(set(texts)) != len(texts):
        raise ValueError(f"Expected a unique training pool in {study_split}")
    all_results = []
    for seed in seeds:
        random_ids = list(range(len(train)))
        random.Random(seed).shuffle(random_ids)
        cover_ids = coverage_order(texts, max(budgets), seed)
        for policy in policies:
            for budget in budgets:
                if policy == "uniform":
                    selected = random_ids[:budget]
                elif policy == "length_matched":
                    selected = length_matched(texts, cover_ids[:budget], seed)
                else:
                    selected = cover_ids[:budget]
                rows = [train[i] for i in selected]
                trace = learner().fit(rows)
                predictions = [trace.predict(x) for x, _ in heldout]
                correct = sum(pred == gold for pred, (_, gold) in zip(predictions, heldout))
                all_results.append({"split": study_split, "policy": policy, "seed": seed,
                                    "labels": budget, "correct": correct, "rows": len(heldout),
                                    "mean_input_length": mean(len(texts[i]) for i in selected),
                                    "coverage": sum(x is not None for x in predictions) / len(heldout),
                                    "exact_match": correct / len(heldout), "train_indices": selected})
    return all_results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", nargs="+", default=("mcd1", "mcd2", "mcd3"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--budgets", type=int, nargs="+", default=LABEL_BUDGETS)
    parser.add_argument("--part", choices=("dev", "test"), default="dev")
    parser.add_argument("--learner", choices=LEARNERS, default="sparse")
    parser.add_argument("--policies", choices=POLICIES, nargs="+", default=POLICIES)
    parser.add_argument("--output", type=Path, default=PROJECT / "results" / "label_budget.json")
    args = parser.parse_args()
    learner = LEARNERS[args.learner]
    records = [row for split in args.splits
               for row in run(split, args.budgets, args.seeds, learner, args.part, args.policies)]
    totals = []
    for split in args.splits:
        for policy in args.policies:
            for budget in args.budgets:
                values = [r["exact_match"] for r in records
                          if (r["split"], r["policy"], r["labels"]) == (split, policy, budget)]
                totals.append({"split": split, "policy": policy, "labels": budget,
                               "mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0,
                               "perfect_runs": values.count(1.0), "runs": len(values)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    data = {"evaluation": f"official MCD {args.part}", "learner": args.learner, "runs": records, "summary": totals}
    pending = args.output.with_suffix(".tmp")
    pending.write_text(json.dumps(data, separators=(",", ":")) + "\n")
    pending.replace(args.output)
    for total in totals:
        print(total)


if __name__ == "__main__":
    main()
