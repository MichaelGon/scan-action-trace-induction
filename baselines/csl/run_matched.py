"""Run the released CSL grammar search on the matched SCAN training pairs."""

import argparse
import json
import logging
import os
import random
import sys
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import ModuleType, SimpleNamespace

import numpy as np


HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
VENDOR = HERE / "vendor"
CONFIG = VENDOR / "language" / "compgen" / "csl" / "tasks" / "scan"
INDUCTION = json.loads((CONFIG / "induction_config.json").read_bytes())
UNARY_LIMIT = json.loads((CONFIG / "model_config_t2.json").read_bytes())["max_single_nt_applications"]


def load_upstream():
    # This runner needs the grammar code's logging and local text-file I/O only.
    absl = ModuleType("absl")
    absl.logging = logging
    tf = ModuleType("tensorflow")
    tf.io = ModuleType("tensorflow.io")
    tf.io.gfile = SimpleNamespace(GFile=open)
    sys.modules.update({"absl": absl, "tensorflow": tf, "tensorflow.io": tf.io})
    sys.path.insert(0, str(VENDOR))
    from language.compgen.csl.induction import greedy_policy, induction_utils
    from language.compgen.csl.qcfg import qcfg_parser, qcfg_rule

    return greedy_policy.GreedyPolicy, induction_utils, qcfg_parser, qcfg_rule


def induce(examples, greedy_policy, helpers):
    ordered = sorted(set(examples), key=lambda row: (len(row[0]), row))
    partitions = np.array_split(ordered, INDUCTION["num_partitions"])
    rules = set()
    for index, partition in enumerate(partitions):
        rows = helpers.get_examples_up_to_partition(partitions, index)
        rules |= helpers.get_example_rules(partition)
        policy = greedy_policy(INDUCTION, rows, set(), None)
        for step in range(INDUCTION["max_num_steps"]):
            actions = (policy.select_action(rule, rules) for rule in rules)
            metrics, rules = helpers.execute_action(helpers.aggregate_actions(actions), rules)
            logging.info("Partition %d step %d %s", index, step, metrics)
            if not (metrics["num_rules_to_add"] or metrics["num_rules_to_remove"]):
                break
    return sorted(rules)


def score(rules, test, trace, parser, rule_types):
    if any(set(rule_types.get_nts(rule.source)) != set(rule_types.get_nts(rule.target)) for rule in rules):
        raise ValueError("Exact target membership requires non-deleting rules")
    for index, (source, target) in enumerate(test):
        derivable = parser.can_parse(" ".join(source), " ".join(target), rules,
                                    max_single_nt_applications=UNARY_LIMIT)
        yield {"test_index": index, "csl_gold_derivable": derivable, "trace_correct": trace.predict(source) == target}


def run_case(selection, split_file, read_pairs, learner, output, verify, greedy_policy, helpers, parser, rule_types):
    split, seed, budget, policy = (selection[k] for k in ("split", "seed", "labels", "policy"))
    prefix = "" if policy == "coverage" else f"{policy}_"
    name = f"{prefix}{split}_labels{budget}_seed{seed}"
    directory = output / name
    if not verify:
        directory.mkdir(parents=True, exist_ok=True)
    train_file = split_file(split, "train")
    train = read_pairs(train_file)
    selected = [train[i] for i in selection["train_indices"]]
    examples = [(" ".join(x), " ".join(y)) for x, y in selected]
    if len(set(examples)) != budget:
        raise ValueError(f"{name}: invalid selected pairs")
    tsv = directory / "selected_train.tsv"
    selected_bytes = "".join(f"{x}\t{y}\n" for x, y in examples).encode()
    nqg_tsv = PROJECT / "results" / "nqg_matched" / name / "selected_train.tsv"
    if not nqg_tsv.is_file() or selected_bytes != nqg_tsv.read_bytes():
        raise ValueError(f"{name}: CSL and NQG were assigned different pairs")
    grammar = directory / "rules.txt"
    metrics_path = directory / "metrics.json"
    if verify:
        archived = json.loads(metrics_path.read_bytes())
        if tsv.read_bytes() != selected_bytes or archived["train_indices"] != selection["train_indices"]:
            raise ValueError(f"{name}: changed training examples")
        seconds = archived["fit_seconds"]
    else:
        tsv.write_bytes(selected_bytes)
        random.seed(seed)
        start = perf_counter()
        print(f"Starting {name}", flush=True)
        with (directory / "induction.log").open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
            logging.basicConfig(stream=log, level=logging.INFO, force=True)
            rules = induce(examples, greedy_policy, helpers)
        logging.basicConfig(force=True)
        seconds = perf_counter() - start
        grammar.write_text("".join(f"{rule}\n" for rule in rules), encoding="utf-8")
    rules = [rule_types.rule_from_string(line) for line in grammar.read_text().splitlines()]
    trace = learner().fit(selected)
    test_file = split_file(split, "test")
    tests = read_pairs(test_file)
    hits = list(score(rules, tests, trace, parser, rule_types))
    evaluation = directory / "evaluation.jsonl"
    result = {"split": split, "seed": seed, "policy": policy, "labels": budget, "test_rows": len(hits),
              "train_indices": selection["train_indices"], "rules": len(rules), "fit_seconds": seconds,
              "trace_correct": sum(row["trace_correct"] for row in hits),
              "csl_bound_correct": sum(row["csl_gold_derivable"] for row in hits),
              "grammar_sha256": sha256(grammar.read_bytes()).hexdigest(),
              "test_sha256": sha256(test_file.read_bytes()).hexdigest(),
              "selected_train_sha256": sha256(selected_bytes).hexdigest()}
    if verify:
        if result != archived or hits != [json.loads(line) for line in evaluation.read_text().splitlines()]:
            raise ValueError(f"{name}: persisted CSL evidence differs from replay")
    else:
        evaluation.write_text("".join(json.dumps(row) + "\n" for row in hits))
        metrics_path.write_text(json.dumps(result, indent=2) + "\n")
    print(name, result["trace_correct"], result["csl_bound_correct"], f"{seconds:.2f} s", flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--splits", nargs="+", default=("mcd1", "mcd2", "mcd3"))
    cli.add_argument("--seeds", nargs="+", type=int, default=(42,))
    cli.add_argument("--labels", nargs="+", type=int, choices=(64, 128), default=(64,))
    cli.add_argument("--policy", choices=("uniform", "length_matched", "coverage"), default="uniform")
    cli.add_argument("--output", type=Path, default=PROJECT / "results" / "csl_matched")
    cli.add_argument("--verify", action="store_true", help="replay the saved grammars and compare scores")
    args = cli.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        cli.error("set PYTHONHASHSEED=0 before launching Python")
    upstream_files = json.loads((HERE / "UPSTREAM.json").read_bytes())["files"]
    for filename, digest in upstream_files.items():
        if sha256((HERE / filename).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Changed upstream file {filename}")
    sys.path.insert(0, str(PROJECT))
    from src.data import read_pairs, split_file
    from src.sparse_trace import MaskedInfixTraceLearner

    upstream = load_upstream()
    frozen = json.loads((PROJECT / "results" / "masked_infix_test.json").read_bytes())["runs"]
    cases = {(r["split"], r["labels"], r["seed"]): r for r in frozen if r["policy"] == args.policy}
    for budget in args.labels:
        for seed in args.seeds:
            for split in args.splits:
                run_case(cases[split, budget, seed], split_file, read_pairs, MaskedInfixTraceLearner,
                         args.output, args.verify, *upstream)


if __name__ == "__main__":
    main()
