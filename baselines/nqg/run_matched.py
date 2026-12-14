"""Run the upstream NQG induction algorithm on the frozen SCAN label budgets."""

import argparse
import json
import os
import random
import sys
from contextlib import ExitStack, redirect_stdout
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
DEFAULT_PROJECT = HERE.parents[1]
REVISION = "81f9869d0b94dc8496e5b4f303e870fed395bf5e"
HASH_SEED = "0"

sys.path.insert(0, str(HERE / "vendor"))
from language.compgen.nqg.model.induction import derivation_utils, induction_utils, rule_utils, split_utils
from language.compgen.nqg.model.qcfg import qcfg_parser, qcfg_rule


# SCAN overrides and remaining defaults from the upstream induction CLI.
CONFIG = induction_utils.InductionConfig(
    sample_size=500,
    max_iterations=10000,
    min_delta=0,
    terminal_codelength=32,
    non_terminal_codelength=1,
    parse_sample=10,
    allow_repeated_target_nts=True,
    seed_exact_match=True,
    balance_parens=True,
)


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def induce(examples, memoize):
    with ExitStack() as stack:
        if memoize:
            # Upstream consumers only read the results of these pure helpers.
            for module, name, size in (
                (split_utils, "_get_split_candidates", 512),
                (rule_utils, "rhs_count", 131072),
                (derivation_utils, "_apply", 65536),
            ):
                original = getattr(module, name)
                stack.enter_context(patch.object(module, name, lru_cache(maxsize=size)(original)))
        return sorted(induction_utils.induce_rules(examples, CONFIG))


def read_verified_split(project, read_pairs, source_manifest, split, part):
    path = project / "data" / "mcd" / f"{split}_{part}.txt"
    source = source_manifest[split][part]
    digest = file_hash(path)
    if source["sha256"] != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    rows = read_pairs(path)
    if len(rows) != source["rows"]:
        raise ValueError(f"Row count mismatch for {path}")
    return rows, digest


def check_non_deleting(rules):
    """The upstream gold-substring filter is exact for non-deleting rules."""
    for rule in rules:
        for token in (qcfg_rule.NT_1, qcfg_rule.NT_2):
            if (token in rule.source) != (token in rule.target):
                raise ValueError(f"Cannot use gold substring pruning with {rule}")


def decode(source, rules, order):
    """Choose a minimum-application derivation and break ties by rule tree."""
    def node_fn(_begin, _end, rule, children):
        cost = 1 + sum(child[0] for child in children)
        tree = (order[rule], tuple(child[1] for child in children))
        output = qcfg_rule.apply_target(rule, [child[2] for child in children])
        return cost, tree, output

    def best_in_cell(nodes):
        return [min(nodes)] if nodes else []

    roots = qcfg_parser.parse(source.split(), rules, node_fn, best_in_cell)
    return min(roots)[2] if roots else None


def evaluate(rules, test, reference):
    order = {rule: rank for rank, rule in enumerate(rules)}
    for index, (source_tokens, target_tokens) in enumerate(test):
        source, target = " ".join(source_tokens), " ".join(target_tokens)
        prediction = decode(source, rules, order)
        oracle = qcfg_parser.can_parse(source, target, rules)
        if prediction == target and not oracle:
            raise AssertionError(f"QCFG membership missed a decoded output for test row {index}")
        yield {
            "test_index": index,
            "qcfg_prediction": prediction,
            "qcfg_correct": prediction == target,
            "qcfg_gold_derivable": oracle,
            "sparse_correct": reference.predict(source_tokens) == target_tokens,
        }


def run_case(project, output, budget_sha, source_manifest, baseline, read_pairs, record, memoize):
    split, seed, labels, policy = (record[key] for key in ("split", "seed", "labels", "policy"))
    key = f"{split}_labels{labels}_seed{seed}"
    if policy != "coverage":
        key = f"{policy}_{key}"
    directory = output / key
    directory.mkdir(parents=True, exist_ok=True)
    train, train_sha = read_verified_split(project, read_pairs, source_manifest, split, "train")
    indices = record["train_indices"]
    if len(indices) != labels or len(set(indices)) != labels or any(i < 0 or i >= len(train) for i in indices):
        raise ValueError(f"Invalid selected indices for {key}")
    selected = [train[index] for index in indices]
    examples = [(" ".join(source), " ".join(target)) for source, target in selected]
    selected_tsv = directory / "selected_train.tsv"
    selected_tsv.write_text("".join(f"{source}\t{target}\n" for source, target in examples), encoding="utf-8")
    print(f"Starting {key}", flush=True)
    random.seed(seed)
    start = perf_counter()
    with (directory / "induction.log").open("w", encoding="utf-8", buffering=1) as log, redirect_stdout(log):
        print(f"{REVISION=} {seed=} {HASH_SEED=} {CONFIG=} {memoize=}")
        rules = induce(examples, memoize)
    induction_seconds = perf_counter() - start
    check_non_deleting(rules)
    rules_file = directory / "rules.txt"
    rules_file.write_text("".join(f"{rule}\n" for rule in rules), encoding="utf-8")
    restored = [qcfg_rule.rule_from_string(line) for line in rules_file.read_text(encoding="utf-8").splitlines()]
    if restored != rules:
        raise AssertionError("Grammar changed during serialization")
    reference = baseline().fit(selected)

    # Both models are frozen before opening the official test for evaluation.
    test, test_sha = read_verified_split(project, read_pairs, source_manifest, split, "test")
    if len(test) != record["rows"] or {source for source, _ in train} & {source for source, _ in test}:
        raise ValueError(f"Unexpected test rows or train/test overlap for {key}")
    start = perf_counter()
    predictions = list(evaluate(restored, test, reference))
    sparse_correct = sum(row["sparse_correct"] for row in predictions)
    if sparse_correct != record["correct"]:
        raise AssertionError(f"Sparse rerun disagrees with frozen comparison for {key}")
    (directory / "evaluation.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in predictions), encoding="utf-8"
    )
    oracle = sum(row["qcfg_gold_derivable"] for row in predictions)
    exact = sum(row["qcfg_correct"] for row in predictions)
    covered = sum(row["qcfg_prediction"] is not None for row in predictions)
    if not exact <= oracle <= covered <= len(test):
        raise AssertionError("Inconsistent evaluation counts")
    result = {
        "split": split, "seed": seed, "labels": labels, "policy": policy, "test_rows": len(test),
        "sparse_correct": sparse_correct, "saved_sparse_correct": record["correct"],
        "qcfg_oracle_correct": oracle, "qcfg_exact_correct": exact, "qcfg_source_covered": covered,
        "sparse_em": sparse_correct / len(test), "qcfg_oracle_upper_bound_em": oracle / len(test),
        "qcfg_exact_em": exact / len(test), "qcfg_source_coverage": covered / len(test),
        "strict_margin_counts_vs_qcfg_oracle": sparse_correct - oracle,
        "qcfg_rules": len(rules), "qcfg_induction_seconds": round(induction_seconds, 3),
        "evaluation_seconds": round(perf_counter() - start, 3), "upstream_revision": REVISION,
        "induction_config": CONFIG._asdict(), "python_hash_seed": HASH_SEED, "memoized_upstream_helpers": memoize,
        "python_version": sys.version.split()[0], "train_indices": indices,
        "budget_sha256": budget_sha, "full_train_sha256": train_sha, "test_sha256": test_sha,
        "budget_record_sha256": sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest(),
        "selected_train_tsv_sha256": file_hash(selected_tsv), "grammar_sha256": file_hash(rules_file),
    }
    (directory / "metrics.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"{key} sparse={sparse_correct} oracle={oracle} exact={exact} covered={covered}/{len(test)} "
          f"rules={len(rules)} induction={induction_seconds:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--budget-file", type=Path, help="frozen test selections to match")
    parser.add_argument("--splits", nargs="+", default=("mcd1", "mcd2", "mcd3"))
    parser.add_argument("--seeds", type=int, nargs="+", default=(42,))
    parser.add_argument("--labels", type=int, nargs="+", default=(128,))
    parser.add_argument("--policy", choices=("coverage", "length_matched", "uniform"), default="coverage")
    parser.add_argument("--memoize", action="store_true", help="cache results of pure upstream helper calls")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != HASH_SEED:
        parser.error(f"set PYTHONHASHSEED={HASH_SEED} before launching Python")
    project = args.project.resolve()
    sys.path.insert(0, str(project))
    from src.data import read_pairs
    from src.sparse_trace import SparseTraceLearner

    budget_file = args.budget_file or project / "results" / "label_budget_test.json"
    budget_bytes = budget_file.read_bytes()
    budget_sha = sha256(budget_bytes).hexdigest()
    budget = json.loads(budget_bytes)
    if (budget["evaluation"], budget["learner"]) != ("official MCD test", "sparse"):
        raise ValueError("Expected the frozen SparseTraceLearner official test budget")
    records = {(r["split"], r["seed"], r["labels"]): r for r in budget["runs"] if r["policy"] == args.policy}
    source_manifest = json.loads((project / "data" / "mcd" / "sources.json").read_text(encoding="utf-8"))["mcd"]
    output = args.output or project / "results" / "nqg_matched"
    for labels in args.labels:
        for seed in args.seeds:
            for split in args.splits:
                run_case(project, output, budget_sha, source_manifest, SparseTraceLearner, read_pairs,
                         records[split, seed, labels], args.memoize)


if __name__ == "__main__":
    main()
