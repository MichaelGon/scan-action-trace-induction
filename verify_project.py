"""Recalculate recorded metrics and refit in a directory with only train data."""

import argparse
import csv
import gzip
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
from itertools import zip_longest
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from src.data import PROJECT, SPLITS, read_pairs, split_file
from src.trace import TraceLearner


FIT_SCRIPT = """
import json
import sys
from pathlib import Path
from src.data import read_pairs
from src.sparse_trace import MaskedInfixTraceLearner
from src.trace import TraceLearner

assert not Path('test.txt').exists()
learner = MaskedInfixTraceLearner if sys.argv[1] == 'masked_infix' else TraceLearner
print(json.dumps(learner().fit(read_pairs(Path('train.txt'))).state()))
"""


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def only_train(path, learner="trace"):
    with TemporaryDirectory(prefix="scan-train-only-") as temp:
        directory = Path(temp)
        (directory / "src").mkdir()
        for name in ("__init__.py", "data.py", "trace.py", "sparse_trace.py"):
            shutil.copyfile(PROJECT / "src" / name, directory / "src" / name)
        shutil.copyfile(path, directory / "train.txt")
        (directory / "fit.py").write_text(FIT_SCRIPT)
        result = subprocess.run([sys.executable, "-B", "fit.py", learner], cwd=directory,
                                check=True, text=True, capture_output=True)
        return TraceLearner.restore(json.loads(result.stdout))


def checked_pairs(predictions, gold, label):
    for row, pair in zip_longest(predictions, gold):
        require(row is not None and pair is not None, f"{label}: wrong prediction count")
        observed = json.loads(row)
        command, actions = pair
        source = observed["command"]
        observed_command = tuple(source.split()) if isinstance(source, str) else tuple(source)
        require(observed_command == command and tuple(observed["gold"]) == actions,
                f"{label}: input or target differs from the official row")
        yield command, list(actions), observed


def verify_structural(split):
    folder = PROJECT / "results" / "structural" / split
    stored = load(folder / "metrics.json")
    data = stored["data"]
    train_file, test_file = (split_file(split, part) for part in ("train", "test"))
    require(data["train_sha256"] == sha(train_file), f"{split}: changed training data")
    require(data["test_sha256"] == sha(test_file), f"{split}: changed test data")
    model = only_train(train_file)
    test = read_pairs(test_file)
    names = [name for name in stored["metrics"] if name != "renamed_trace"]
    counts = dict.fromkeys(names, 0)
    with gzip.open(folder / "predictions.jsonl.gz", "rt", encoding="utf-8") as file:
        for command, gold, row in checked_pairs(file, test, split):
            predicted = model.predict(command)
            archived = row["trace"]
            require(predicted == (tuple(archived) if archived is not None else None),
                    f"{split}: the isolated refit differs on {command}")
            for name in names:
                counts[name] += row[name] == gold
    for name in names:
        record = stored["metrics"][name]
        require(record["count"] == len(test) and record["correct"] == counts[name], f"{split}: {name} metric mismatch")
    return {"correct": counts["trace"], "rows": len(test)}


def verify_pointer():
    from run_neural import SEEDS, SPLITS as NEURAL_SPLITS

    root = PROJECT / "results" / "pointer"
    run_specs = [("aligned", split, seed) for split in NEURAL_SPLITS for seed in SEEDS]
    run_specs += [("no_alignment", split, seed)
                  for split in ("length", "mcd1", "mcd2", "mcd3") for seed in SEEDS]
    for variant, split, seed in run_specs:
        folder = root / variant / split / f"seed-{seed}"
        train = load(folder / "training.json")
        test = load(folder / "metrics.json")
        weights = sha(folder / "weights.pt")
        require(weights == train["weights_sha256"] == test["checkpoint_sha256"], f"{folder}: invalid weights")
        require(train["train_sha256"] == sha(split_file(split, "train")), f"{folder}: wrong train hash")
        require(test["test_sha256"] == sha(split_file(split, "test")), f"{folder}: wrong test hash")
        best = max(train["history"], key=lambda h: (h["validation"]["free"]["correct"], -h["train_loss"]))
        require(best["epoch"] == train["selected_epoch"] == test["selected_epoch"], f"{folder}: wrong epoch")
        gold = read_pairs(split_file(split, "test"))
        counts = dict.fromkeys(test["metrics"], 0)
        with (folder / "predictions.jsonl").open(encoding="utf-8") as file:
            for _, y, row in checked_pairs(file, gold, str(folder)):
                for name in counts:
                    counts[name] += row[name] == y
        for name, count in counts.items():
            record = test["metrics"][name]
            require(record["rows"] == len(gold) and record["correct"] == count, f"{folder}: {name} metric mismatch")
    return len(run_specs)


def verify_budget(part, filename):
    from sample_efficiency import LEARNERS, coverage_order, length_matched

    result = load(PROJECT / "results" / filename)
    require(result["evaluation"] == f"official MCD {part}", "Invalid label-budget split")
    learner = LEARNERS[result["learner"]]
    split_names = {r["split"] for r in result["runs"]}
    trains = {split: read_pairs(split_file(split, "train")) for split in split_names}
    heldout = {split: read_pairs(split_file(split, part)) for split in split_names}
    orders = {}
    scores = {}
    limit = max(record["labels"] for record in result["runs"])
    for record in result["runs"]:
        split, seed, policy = (record[k] for k in ("split", "seed", "policy"))
        train = trains[split]
        ids = record["train_indices"]
        require(len(set(ids)) == len(ids) == record["labels"], "Label count mismatch")
        texts = [x for x, _ in train]
        if policy == "uniform":
            key = split, seed, "uniform"
            if key not in orders:
                orders[key] = list(range(len(train)))
                random.Random(seed).shuffle(orders[key])
            expected = orders[key][:len(ids)]
        else:
            key = split, seed, "coverage"
            if key not in orders:
                orders[key] = coverage_order(texts, limit, seed)
            expected = orders[key][:len(ids)]
            if policy == "length_matched":
                expected = length_matched(texts, expected, seed)
        require(expected == ids, f"{split}/{seed}/{policy}: different label indices")
        fitted = learner().fit(train[i] for i in ids)
        test = heldout[split]
        correct = sum(fitted.predict(x) == y for x, y in test)
        require(correct == record["correct"] and len(test) == record["rows"], "Label-budget score mismatch")
        accuracy = correct / len(test)
        require(accuracy == record["exact_match"], "Label-budget exact match mismatch")
        key = split, policy, record["labels"]
        scores.setdefault(key, []).append(accuracy)
    seen = set()
    for record in result["summary"]:
        key = tuple(record[k] for k in ("split", "policy", "labels"))
        values = scores[key]
        require(key not in seen and record["runs"] == len(values), f"{filename}: invalid summary for {key}")
        seen.add(key)
        observed = record["mean"], record["std"], record["perfect_runs"]
        expected = mean(values), stdev(values) if len(values) > 1 else 0.0, values.count(1.0)
        require(observed == expected, f"{filename}: summary scores differ for {key}")
    require(seen == scores.keys(), f"{filename}: missing budget summary")
    return len(result["runs"])


def verify_scope():
    from src.scope import ScopeLearner

    summaries = load(PROJECT / "results" / "scope" / "metrics.json")
    worlds = []
    for info in summaries:
        name = str(info["seed"])
        data = PROJECT / "data" / "scope" / name
        train, dev, test = (read_pairs(data / f"{part}.txt") for part in ("train", "dev", "test"))
        seen = [{x for x, _ in part} for part in (train, dev, test)]
        require(not (seen[0] & seen[1] or seen[0] & seen[2] or seen[1] & seen[2]), f"{name}: overlap")
        fit = ScopeLearner().fit(train)
        require(fit.association == info["learned_scope"], f"{name}: different association")
        result = {depth: {"correct": 0, "fixed_right_correct": 0, "rows": 0}
                  for depth in info["by_depth"]}
        predfile = PROJECT / "results" / "scope" / name / "predictions.jsonl"
        with predfile.open(encoding="utf-8") as file:
            for command, gold, row in checked_pairs(file, test, name):
                result_row = result[str(row["depth"])]
                for key, fold in (("learned", None), ("fixed_right", "right")):
                    saved = tuple(row[key]) if row[key] is not None else None
                    require(fit.predict_with_scope(command, fold) == saved, f"{name}: {key} mismatch")
                result_row["correct"] += row["learned"] == gold
                result_row["fixed_right_correct"] += row["fixed_right"] == gold
                result_row["rows"] += 1
        require(result == info["by_depth"], f"{name}: scope scores mismatch")
        worlds.append(len(test))
    return {"worlds": len(worlds), "rows": sum(worlds)}


def verify_direct():
    root = PROJECT / "results"
    original = ("simple", "jump", "length", "mcd1", "mcd2", "mcd3")
    runs = [(root / "transformer" / split / "seed-42" / "train", split, 9) for split in original]
    runs += [(root / "transformer" / "mcd2" / f"seed-{seed}" / "train", "mcd2", 9) for seed in (43, 44)]
    runs += [(root / "transformer_budget" / split / "seed-42" / "train", split, 30) for split in ("simple", "mcd2")]
    runs += [(root / "scope_transformer" / str(seed) / "fit", str(seed), 12) for seed in range(801, 809)]
    for folder, split, epochs in runs:
        fit = load(folder / "metrics.json")
        score_dir = folder.parent / "test"
        outcome = load(score_dir / "metrics.json")
        if split in original:
            train_file, test_file = (split_file(split, part) for part in ("train", "test"))
        else:
            world = PROJECT / "data" / "scope" / split
            train_file, test_file = world / "train.txt", world / "test.txt"
        weight_hash = sha(folder / "checkpoint.pt")
        require(weight_hash == fit["checkpoint"]["sha256"] == outcome["checkpoint"]["sha256"],
                f"{folder}: changed checkpoint")
        require(sha(train_file) == fit["train_input"]["sha256"] and sha(test_file) == outcome["test_input"]["sha256"],
                f"{folder}: changed data")
        with (folder / "history.csv").open(newline="", encoding="utf-8") as file:
            history = list(csv.DictReader(file))
        require(len(history) == fit["epochs"] == epochs, f"{folder}: wrong number of epochs")
        best = max(history, key=lambda row: (float(row["validation_accuracy"]), -float(row["validation_loss"])))
        require(int(best["epoch"]) == fit["best_epoch"] == outcome["best_epoch"], f"{folder}: wrong epoch")
        test = read_pairs(test_file)
        n = 0
        with (score_dir / "predictions.jsonl").open(encoding="utf-8") as file:
            for _, gold, row in checked_pairs(file, test, str(score_dir)):
                correct = row["eos"] and row["pred"] == gold
                require(correct == row["correct"], f"{score_dir}: invalid row score")
                n += correct
        require(n == outcome["correct"] and len(test) == outcome["rows"], f"{score_dir}: score mismatch")
    return len(runs)


def verify_nqg():
    from baselines.nqg import run_matched as nqg
    from src.sparse_trace import SparseTraceLearner

    provenance = load(PROJECT / "baselines" / "nqg" / "UPSTREAM.json")
    vendor = PROJECT / "baselines" / "nqg"
    for path, digest in provenance["files"].items():
        require(sha(vendor / path) == digest, f"Changed upstream file {path}")
    paired = {}
    for filename in ("label_budget_test.json", "label_budget_uniform64.json"):
        path = PROJECT / "results" / filename
        digest = sha(path)
        for record in load(path)["runs"]:
            key = tuple(record[k] for k in ("split", "policy", "labels", "seed"))
            paired[key] = record, digest
    manifest = set()
    for path in sorted((PROJECT / "results" / "nqg_matched").glob("*/metrics.json")):
        result = load(path)
        key = tuple(result[k] for k in ("split", "policy", "labels", "seed"))
        split, _, _, _ = key
        require(key not in manifest, f"Duplicated NQG case {key}")
        manifest.add(key)
        train_file, test_file = (split_file(split, part) for part in ("train", "test"))
        require(sha(train_file) == result["full_train_sha256"] and sha(test_file) == result["test_sha256"],
                f"{key}: changed official files")
        require(result["upstream_revision"] == provenance["revision"], f"{key}: wrong upstream revision")
        require(result["induction_config"] == nqg.CONFIG._asdict(), f"{key}: wrong induction settings")
        indices = result["train_indices"]
        comparison, digest = paired[key]
        require(indices == comparison["train_indices"], f"{key}: methods used different examples")
        require(digest == result["budget_sha256"], f"{key}: changed selection file")
        train = read_pairs(train_file)
        fit_pairs = [train[i] for i in indices]
        tsv = "".join(f"{' '.join(x)}\t{' '.join(y)}\n" for x, y in fit_pairs)
        require((path.parent / "selected_train.tsv").read_text() == tsv, f"{key}: changed selected pairs")
        grammar = path.parent / "rules.txt"
        require(sha(grammar) == result["grammar_sha256"], f"{key}: changed grammar")
        rules = [nqg.qcfg_rule.rule_from_string(line) for line in grammar.read_text().splitlines()]
        nqg.check_non_deleting(rules)
        tested = read_pairs(test_file)
        trace = SparseTraceLearner().fit(fit_pairs)
        replay = list(nqg.evaluate(rules, tested, trace))
        with (path.parent / "evaluation.jsonl").open(encoding="utf-8") as file:
            recorded = [json.loads(line) for line in file]
        require(recorded == replay, f"{key}: grammar replay differs")
        correct = sum(row["sparse_correct"] for row in replay)
        bound = sum(row["qcfg_gold_derivable"] for row in replay)
        covered = sum(row["qcfg_prediction"] is not None for row in replay)
        exact = sum(row["qcfg_correct"] for row in replay)
        require(correct == result["sparse_correct"] == comparison["correct"],
                f"{key}: trace metric mismatch")
        require(bound == result["qcfg_oracle_correct"] and len(tested) == result["test_rows"],
                f"{key}: membership metric mismatch")
        require(covered == result["qcfg_source_covered"] and exact == result["qcfg_exact_correct"],
                f"{key}: decoded metric mismatch")
    splits = ("mcd1", "mcd2", "mcd3")
    expected = {(split, policy, budget, seed)
                for split in splits for seed in range(40, 45)
                for policy, budget in (("uniform", 64), ("uniform", 128), ("length_matched", 128),
                                       ("coverage", 128), ("coverage", 418))}
    expected.update((split, "uniform", 418, 42) for split in splits)
    require(expected == manifest, "Unexpected matched NQG matrix")
    return len(manifest)


def verify_mc2():
    from compare_mc2 import matched_replay, replay, verify_release

    saved = load(PROJECT / "results" / "mc2_comparison.json")
    require(json.dumps(saved, sort_keys=True) == json.dumps(replay(), sort_keys=True),
            "MC² comparison differs from train-only replay")
    archived = load(PROJECT / "results" / "mc2_matched_demonstrations.json")
    source = verify_release(PROJECT / "data" / "mc2_release_scan.zip")
    matched = matched_replay(source, per_query=True)
    require(json.dumps(archived, sort_keys=True) == json.dumps(matched, sort_keys=True),
            "MC² matched demonstrations differ from replay")
    return sum(len(row["trace"]) for row in saved["comparisons"])


def verify_csl():
    options = ("--seeds", "40", "41", "42", "43", "44", "--verify")
    cases = (("uniform", ("64", "128")), ("coverage", ("128",)), ("length_matched", ("128",)))
    for policy, labels in cases:
        subprocess.run([sys.executable, "-B", "baselines/csl/run_matched.py", "--policy", policy,
                        "--labels", *labels, *options], cwd=PROJECT, check=True, stdout=subprocess.DEVNULL,
                       env={**os.environ, "PYTHONHASHSEED": "0", "OPENBLAS_NUM_THREADS": "1"})
    found = len(list((PROJECT / "results" / "csl_matched").glob("*/metrics.json")))
    require(found == 60, "Unexpected matched CSL matrix")
    return found


def verify_masked_train_only():
    result = load(PROJECT / "results" / "masked_infix_test.json")
    runs = [r for r in result["runs"] if (r["policy"], r["labels"], r["seed"]) == ("uniform", 64, 42)]
    require(len(runs) == 3, "Missing isolated 64-pair cases")
    with TemporaryDirectory(prefix="scan-64-pairs-") as temp:
        selected = Path(temp) / "selected.txt"
        for run in runs:
            split = run["split"]
            train = read_pairs(split_file(split, "train"))
            rows = [train[i] for i in run["train_indices"]]
            selected.write_text("".join(f"IN: {' '.join(x)} OUT: {' '.join(y)}\n" for x, y in rows))
            fitted = only_train(selected, "masked_infix")
            test = read_pairs(split_file(split, "test"))
            require(sum(fitted.predict(x) == y for x, y in test) == run["correct"],
                    f"{split}: isolated 64-pair fit differs")
    return len(runs)


def verify_zero_shot():
    root = PROJECT / "results" / "zero_shot_sdtm"
    original = load(root / "summary.json")
    with TemporaryDirectory(prefix="scan-zero-shot-") as temp:
        directory = Path(temp)
        subprocess.run([sys.executable, "-B", "zero_shot_study.py", "--output", temp], cwd=PROJECT,
                       check=True, stdout=subprocess.DEVNULL)
        replay = load(directory / "summary.json")
        require(sha(directory / "shared_predictions.jsonl") == sha(root / "shared_predictions.jsonl"),
                "Zero-shot actions or LAUD tree predictions differ")
        for variant, case in original["runs"].items():
            for mode in ("copy", "no_copy"):
                require(case[mode] == replay["runs"][variant][mode], f"{variant}: zero-shot metric differs")
    return original["runs"]["shared"]["copy"]


def verify_hybrid(exact=False):
    root = PROJECT / "results" / ("nqg_exact_hybrid" if exact else "nqg_hybrid")
    cases = load(root / "summary.json")["runs"]
    regimes = (("uniform", 64), ("uniform", 128), ("coverage", 418)) if exact else (
        ("uniform", 128), ("length_matched", 128), ("coverage", 128), ("coverage", 418))
    seeds = (42, 43, 44) if exact else (42,)
    expected = {(split, policy, budget, seed) for split in ("mcd1", "mcd2", "mcd3")
                for policy, budget in regimes for seed in seeds}
    require(len(cases) == len(expected), "Incomplete hybrid comparison")
    for info in cases:
        key = tuple(info[k] for k in ("split", "policy", "labels", "seed"))
        require(key in expected, "Unexpected hybrid comparison")
        expected.remove(key)
        split = info["split"]
        directory = root / info["case"]
        nqg = PROJECT / "results" / "nqg_matched" / directory.name
        trained = load(directory / "training.json")
        require(info == load(directory / "metrics.json"), f"{directory.name}: hybrid summary differs")
        checkpoint_key = "fallback_checkpoint_sha256" if exact else "checkpoint_sha256"
        require(sha(directory / "checkpoint.pt") == info[checkpoint_key] == trained["checkpoint_sha256"],
                f"{directory.name}: changed hybrid checkpoint")
        if exact:
            require(sha(directory / "ranker.json") == info["ranker_sha256"], f"{directory.name}: changed ranker")
        require(sha(directory / "selected_train.tsv") == sha(nqg / "selected_train.tsv")
                == info["selected_train_tsv_sha256"], f"{directory.name}: different labelled pairs")
        require(sha(nqg / "rules.txt") == info["grammar_sha256"], f"{directory.name}: changed hybrid grammar")
        test = split_file(split, "test")
        require(sha(test) == info["test_sha256"], f"{directory.name}: changed hybrid test")
        pairs = read_pairs(test)
        archived = (nqg / "evaluation.jsonl").read_text().splitlines()
        methods = ("nqg_deterministic", "nqg_ranker", "fallback", "hybrid")
        counts = dict.fromkeys(methods, 0)
        with (directory / "predictions.jsonl").open(encoding="utf-8") as file:
            for index, (line, pair) in enumerate(zip_longest(file, pairs)):
                require(line is not None and pair is not None, f"{directory.name}: wrong hybrid prediction count")
                row = json.loads(line)
                command, target = map(" ".join, pair)
                old = json.loads(archived[index])
                tag = f"{directory.name} row {index}"
                require(row["test_index"] == index and row["gold"] == target and row["command"] == command,
                        f"{tag}: hybrid phrases differ")
                require(row["qcfg_gold_derivable"] == old["qcfg_gold_derivable"]
                        and row["nqg_deterministic"] == old["qcfg_prediction"], f"{tag}: QCFG replay differs")
                covered = old["qcfg_prediction"] is not None
                route = "nqg_ranker" if covered else "fallback"
                stored_coverage = row["covered"] if exact else bool(row["candidate_count"])
                require(row["hybrid"] == row[route] and stored_coverage == covered,
                        f"{tag}: hybrid chose the wrong route")
                for method in methods:
                    needs_eos = method == "fallback" or (method == "hybrid" and not covered)
                    correct = row[method] == target and (not needs_eos or row["fallback_eos"])
                    require(correct == row[f"{method}_correct"], f"{tag}: invalid {method} score")
                    counts[method] += correct
        for method, count in counts.items():
            require(info["scores"][method]["rows"] == len(pairs) and info["scores"][method]["correct"] == count,
                    f"{directory.name}: hybrid total differs for {method}")
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--structural-only", action="store_true", help="skip the pointer checkpoints")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = {"structural": {}, "status": "verified"}
    for split in SPLITS:
        report["structural"][split] = verify_structural(split)
    report["scope"] = verify_scope()
    report["replayed_label_budget_dev_runs"] = verify_budget("dev", "label_budget.json")
    report["replayed_label_budget_test_runs"] = verify_budget("test", "label_budget_test.json")
    report["replayed_base_learner_runs"] = verify_budget("test", "label_budget_base.json")
    report["replayed_sparse_uniform64_runs"] = verify_budget("test", "label_budget_uniform64.json")
    report["replayed_masked_infix_dev_runs"] = verify_budget("dev", "masked_infix_dev.json")
    report["replayed_masked_infix_test_runs"] = verify_budget("test", "masked_infix_test.json")
    report["replayed_masked_infix_confirmatory_runs"] = verify_budget("test", "masked_infix_test_repeats.json")
    report["replayed_mc2_runs"] = verify_mc2()
    report["replayed_masked_infix_train_only_runs"] = verify_masked_train_only()
    report["zero_shot_sdtm"] = verify_zero_shot()
    if not args.structural_only:
        report["nqg_matched_runs"] = verify_nqg()
        report["csl_matched_runs"] = verify_csl()
        report["nqg_hybrid_runs"] = verify_hybrid()
        report["nqg_exact_hybrid_runs"] = verify_hybrid(exact=True)
        report["pointer_runs"] = verify_pointer()
        report["transformer_runs"] = verify_direct()
    text = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(text)
    print(text, end="")


if __name__ == "__main__":
    main()
