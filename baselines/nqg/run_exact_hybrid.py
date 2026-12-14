"""Exact anchored-rule NQG ranker and matched Transformer fallback for SCAN V4."""

import argparse
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter, process_time

import run_hybrid as v3
from exact_ranker import AnchoredRuleModel, validate_exact
from run_matched import DEFAULT_PROJECT, REVISION, file_hash, qcfg_rule


SEEDS = (42, 43, 44)
PRIORITY = ((64, "uniform"), (418, "coverage"))
OPTIONAL = ((128, "uniform"),)


@dataclass(frozen=True)
class Case:
    split: str
    policy: str
    labels: int
    seed: int

    @property
    def name(self):
        prefix = "" if self.policy == "coverage" else f"{self.policy}_"
        return f"{prefix}{self.split}_labels{self.labels}_seed{self.seed}"


def load_budget(project):
    result = {}
    for name in ("label_budget_uniform64.json", "label_budget_test.json"):
        for row in v3.read_json(project / "results" / name)["runs"]:
            case = Case(row["split"], row["policy"], row["labels"], row["seed"])
            if case.seed in SEEDS and (case.labels, case.policy) in PRIORITY + OPTIONAL:
                result[case] = row["train_indices"]
    return result


def frozen_training(case, project, manifest, budget, matched):
    grammar_run = matched / case.name
    metadata = v3.read_json(grammar_run / "metrics.json")
    training_file = grammar_run / "selected_train.tsv"
    _, text, train_sha = v3.selected_training(project, manifest, budget, case)
    if (metadata["train_indices"] != budget[case] or metadata["full_train_sha256"] != train_sha
            or metadata["selected_train_tsv_sha256"] != file_hash(training_file)
            or text.encode("utf-8") != training_file.read_bytes()):
        raise ValueError(f"Frozen NQG and selected train labels differ for {case.name}")
    return metadata


def fit_fallback(case, project, manifest, budget, matched, output, budget_remaining):
    matched_metadata = frozen_training(case, project, manifest, budget, matched)
    directory = output / case.name
    previous = project / "results" / "nqg_hybrid" / case.name
    reference = directory / "fallback_reference.json"
    if reference.is_file():
        info = v3.read_json(reference)
        if (info["checkpoint_sha256"] != file_hash(directory / "checkpoint.pt")
                or info["selected_train_tsv_sha256"] != matched_metadata["selected_train_tsv_sha256"]):
            raise ValueError(f"Fallback checkpoint or labels changed for {case.name}")
        return info
    if (previous / "training.json").is_file():
        old = v3.read_json(previous / "training.json")
        keys = dict(seed=case.seed, split=case.split, labels=case.labels, policy=case.policy,
                    config=v3.CONFIG, schedule=v3.SCHEDULE, train_indices=budget[case],
                    selected_train_tsv_sha256=matched_metadata["selected_train_tsv_sha256"])
        if (any(old[key] != value for key, value in keys.items())
                or old["checkpoint_sha256"] != file_hash(previous / "checkpoint.pt")
                or old["selected_train_tsv_sha256"] != file_hash(previous / "selected_train.tsv")):
            raise ValueError(f"V3 fallback does not match {case.name}")
        directory.mkdir(parents=True, exist_ok=True)
        for filename in ("checkpoint.pt", "training.json", "selected_train.tsv"):
            shutil.copyfile(previous / filename, directory / filename)
        info = dict(kind="v3_reuse", source=str(previous.relative_to(project)), fit_cpu_seconds=0.0,
                    checkpoint_sha256=old["checkpoint_sha256"], selected_train_tsv_sha256=old["selected_train_tsv_sha256"])
        print(f"Reused V3 fallback for {case.name}", flush=True)
    else:
        # The V3 fitter uses its module seed. Each fit worker executes cases serially.
        v3.SEED = case.seed
        trained = v3.fit(case, project, manifest, budget, matched, output, budget_remaining)
        info = dict(kind="new_fit", fit_cpu_seconds=trained["fit_cpu_seconds"],
                    checkpoint_sha256=trained["checkpoint_sha256"],
                    selected_train_tsv_sha256=trained["selected_train_tsv_sha256"])
    v3.write_json(reference, info)
    return info


def ranker_fit(case, project, manifest, budget, matched, output):
    begin = process_time()
    upstream = frozen_training(case, project, manifest, budget, matched)
    grammar_run = matched / case.name
    grammar = grammar_run / "rules.txt"
    if upstream["upstream_revision"] != REVISION or file_hash(grammar) != upstream["grammar_sha256"]:
        raise ValueError(f"Unexpected QCFG grammar for {case.name}")
    identity = dict(case=case.name, grammar_sha256=upstream["grammar_sha256"],
                    selected_train_tsv_sha256=upstream["selected_train_tsv_sha256"])
    output_path = output / case.name / "ranker.json"
    if output_path.exists():
        saved = v3.read_json(output_path)
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError(f"Saved exact ranker metadata differs for {case.name}")
        if "unseen_anchor_integer_log_scores" not in saved:
            saved.update(AnchoredRuleModel.restore(saved).record())
            saved["fit_cpu_seconds"] += process_time() - begin
            v3.write_json(output_path, saved)
        return saved
    rules = [qcfg_rule.rule_from_string(line) for line in grammar.read_text(encoding="utf-8").splitlines()]
    examples = []
    for line in (grammar_run / "selected_train.tsv").read_text(encoding="utf-8").splitlines():
        command, actions = line.split("\t")
        examples.append((tuple(command.split()), tuple(actions.split())))
    model = AnchoredRuleModel.fit(rules, examples)
    result = dict(**identity, **model.record(), fit_cpu_seconds=process_time() - begin, train_rows=len(examples))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    v3.write_json(output_path, result)
    return result


def added_fit_cpu(output):
    return sum(v3.read_json(path)["fit_cpu_seconds"] for pattern in ("*/fallback_reference.json", "*/ranker.json")
               for path in output.glob(pattern))


def load_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def fallback_rows(case, project, directory, reference, test, test_sha):
    if reference["kind"] == "v3_reuse":
        previous = project / reference["source"]
        record = v3.read_json(previous / "metrics.json")
        if record["test_sha256"] != test_sha or record["checkpoint_sha256"] != reference["checkpoint_sha256"]:
            raise ValueError(f"Archived V3 greedy predictions differ for {case.name}")
        return load_jsonl(previous / "predictions.jsonl")
    checkpoint = v3.torch.load(directory / "checkpoint.pt", map_location="cpu", weights_only=True)
    source_words, target_words = checkpoint["source_words"], checkpoint["target_words"]
    model = v3.Translator(len(source_words), len(target_words), **checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    examples = [v3.Example(source, None) for source, _ in test]
    encoded = v3.encoded_rows(examples, source_words, target_words)
    _, predictions = v3.evaluate(model, encoded, examples, target_words, v3.EVAL_BATCH_SIZE, checkpoint["max_actions"])
    return [dict(command=row["command"], fallback=" ".join(row["pred"]), fallback_eos=row["eos"])
            for row in predictions]


def counts(rows, key):
    correct = sum(row[key] for row in rows)
    return dict(correct=correct, rows=len(rows), exact_match=correct / len(rows) if rows else None)


def score_case(case, project, manifest, matched, output):
    start = perf_counter()
    directory = output / case.name
    frozen = matched / case.name
    upstream = v3.read_json(frozen / "metrics.json")
    ranker = v3.read_json(directory / "ranker.json")
    fallback = v3.read_json(directory / "fallback_reference.json")
    test_path = project / "data" / "mcd" / f"{case.split}_test.txt"
    test_sha = file_hash(test_path)
    ranker_sha = file_hash(directory / "ranker.json")
    if (ranker["grammar_sha256"] != upstream["grammar_sha256"]
            or ranker["grammar_sha256"] != file_hash(frozen / "rules.txt")
            or ranker["selected_train_tsv_sha256"] != upstream["selected_train_tsv_sha256"]
            or fallback["selected_train_tsv_sha256"] != upstream["selected_train_tsv_sha256"]
            or file_hash(directory / "checkpoint.pt") != fallback["checkpoint_sha256"]
            or test_sha != manifest[case.split]["test"]["sha256"] or test_sha != upstream["test_sha256"]):
        raise ValueError(f"Frozen inputs differ for {case.name}")
    identity = dict(case=case.name, split=case.split, labels=case.labels, policy=case.policy, seed=case.seed,
                    grammar_sha256=ranker["grammar_sha256"], selected_train_tsv_sha256=ranker["selected_train_tsv_sha256"],
                    fallback_checkpoint_sha256=fallback["checkpoint_sha256"], ranker_sha256=ranker_sha, test_sha256=test_sha)
    metrics_path = directory / "metrics.json"
    predictions_path = directory / "predictions.jsonl"
    if metrics_path.exists():
        existing = v3.read_json(metrics_path)
        if any(existing[key] != value for key, value in identity.items()) or not predictions_path.exists():
            raise ValueError(f"Cached exact predictions differ for {case.name}")
        return existing
    test = v3.read_pairs(test_path)
    previous_nqg = load_jsonl(frozen / "evaluation.jsonl")
    standalone = fallback_rows(case, project, directory, fallback, test, test_sha)
    if len(test) != len(previous_nqg) or len(test) != len(standalone) or len(test) != manifest[case.split]["test"]["rows"]:
        raise ValueError(f"Unexpected test row count for {case.name}")

    model = AnchoredRuleModel.restore(ranker)
    predictions = []
    for index, ((source, target), old, greedy) in enumerate(zip(test, previous_nqg, standalone)):
        command, gold = " ".join(source), " ".join(target)
        choice, value = model.decode(source)
        deterministic = old["qcfg_prediction"]
        covered = deterministic is not None
        learned_correct = choice == gold
        oracle = old["qcfg_gold_derivable"]
        if (old["test_index"] != index or command != greedy["command"] or covered != (choice is not None)
                or learned_correct and not oracle):
            raise ValueError(f"Viterbi, fallback or archived coverage disagrees at {case.name}/{index}")
        greedy_correct = greedy["fallback_eos"] and greedy["fallback"] == gold
        predictions.append(dict(test_index=index, command=command, gold=gold, covered=covered, qcfg_gold_derivable=oracle,
                                nqg_deterministic=deterministic, nqg_deterministic_correct=deterministic == gold,
                                nqg_ranker=choice, nqg_ranker_correct=learned_correct, anchored_score=value,
                                fallback=greedy["fallback"], fallback_eos=greedy["fallback_eos"], fallback_correct=greedy_correct,
                                hybrid=choice if covered else greedy["fallback"], hybrid_route="qcfg" if covered else "fallback",
                                hybrid_correct=learned_correct if covered else greedy_correct))
    covered_rows = [row for row in predictions if row["covered"]]
    uncovered_rows = [row for row in predictions if not row["covered"]]
    scores = {method: counts(predictions, method + "_correct")
              for method in ("nqg_deterministic", "nqg_ranker", "fallback", "hybrid")}
    scores.update(nqg_oracle=counts(predictions, "qcfg_gold_derivable"), nqg_covered=len(covered_rows),
                  fallback_on_uncovered=counts(uncovered_rows, "fallback_correct"))
    if (scores["nqg_deterministic"]["correct"] != upstream["qcfg_exact_correct"]
            or scores["nqg_oracle"]["correct"] != upstream["qcfg_oracle_correct"]
            or scores["nqg_covered"] != upstream["qcfg_source_covered"]
            or scores["hybrid"]["correct"] != scores["nqg_ranker"]["correct"] + scores["fallback_on_uncovered"]["correct"]):
        raise ValueError(f"Archived counts disagree at {case.name}")
    temporary = predictions_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        for row in predictions:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(predictions_path)
    result = dict(**identity, ranker_fit_cpu_seconds=ranker["fit_cpu_seconds"],
                  ranker_gold_derivable_train_rows=ranker["gold_derivable_train_rows"],
                  fallback_kind=fallback["kind"], fallback_fit_cpu_seconds=fallback["fit_cpu_seconds"],
                  score_wall_seconds=perf_counter() - start, scores=scores)
    v3.write_json(metrics_path, result)
    print(f"Scored {case.name}: covered {len(covered_rows)}, hybrid {scores['hybrid']['correct']}/{len(test)}", flush=True)
    return result


def summarize(output, cases):
    runs = [v3.read_json(output / case.name / "metrics.json") for case in cases]
    groups = []
    for split, labels, policy in sorted({(case.split, case.labels, case.policy) for case in cases}):
        subset = [run for run in runs if (run["split"], run["labels"], run["policy"]) == (split, labels, policy)]
        stats = {}
        for method in ("nqg_deterministic", "nqg_ranker", "fallback", "hybrid", "nqg_oracle"):
            scores = {str(run["seed"]): run["scores"][method]["exact_match"] for run in subset}
            stats[method] = dict(by_seed=scores, mean=mean(scores.values()),
                                 sample_sd=stdev(scores.values()) if len(scores) >= 2 else None)
        coverage = {str(run["seed"]): run["scores"]["nqg_covered"] / run["scores"]["hybrid"]["rows"] for run in subset}
        groups.append(dict(split=split, labels=labels, policy=policy, seeds=[r["seed"] for r in subset],
                           nqg_coverage_by_seed=coverage, stats=stats))
    neural_cpu = sum(run["fallback_fit_cpu_seconds"] for run in runs)
    ranker_cpu = sum(run["ranker_fit_cpu_seconds"] for run in runs)
    result = dict(model="exact anchored-rule NQG–Transformer hybrid", nqg_revision=REVISION,
                  fallback_config=v3.CONFIG, fallback_schedule=v3.SCHEDULE, new_fallback_count=sum(
                      run["fallback_kind"] == "new_fit" for run in runs),
                  added_neural_fit_cpu_seconds=neural_cpu, added_ranker_fit_cpu_seconds=ranker_cpu,
                  added_fit_cpu_seconds=neural_cpu+ranker_cpu, score_wall_seconds=sum(run["score_wall_seconds"] for run in runs),
                  groups=groups, runs=runs,
                  reproduction="PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1 python3 baselines/nqg/run_exact_hybrid.py "
                  "--stage both --suite all --output /private/tmp/scan-nqg-exact-replay")
    v3.write_json(output / "summary.json", result)


def save_method(output):
    output.mkdir(parents=True, exist_ok=True)
    v3.write_json(output / "method.json", {
        "latent_supervision": "For each selected command/action pair, recover the fewest-rule gold-compatible derivation. "
        "Training cells retain the best tree per token-aligned substring of the gold action sequence. "
        "All linked target slots are non-deleting. Ties use rule and source-span tree order. "
        "Use the selected compatible trees to count each rule and each rule in its anchor context.",
        "anchor": "The tokens immediately to the left and right of the source span, with sentence boundary markers.",
        "formula": "p0(r)=(N(r)+1)/(N+|G|); p(r|c)=(N(r,c)+4*p0(r))/(N(c)+4); "
        "s(d,x)=sum_{(r,i,j) in d} round(1000000*log(p(r|c(x,i,j)))).",
        "exact_search": "Keep the best derivation in each source chart cell by integer additive score, then number of rules, "
        "then tree order. Each ancestor's score is independent of the child's output. Every child source span is strictly shorter. "
        "Render the winning tree once after the chart. The objective maximizes over derivations.",
        "gold_usage": "Only selected train pairs constrain the training charts. Test gold measures exact match after decoding. "
        "The existing full-grammar oracle is a separate archived diagnostic.",
        "fallback": "Use frozen greedy Transformer actions exactly when the Viterbi source chart has no root.",
        "exactness_checks": validate_exact(),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("fit", "rank-fit", "score", "summarize", "both", "self-test"), default="both")
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS, choices=SEEDS)
    parser.add_argument("--splits", nargs="+", default=v3.SPLITS, choices=v3.SPLITS)
    parser.add_argument("--suite", choices=("priority", "optional", "all"), default="all")
    parser.add_argument("--worker-fit-budget", type=float, default=float("inf"),
                        help="optional cap on fallback training CPU seconds")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 before launching Python")
    project = args.project.resolve()
    output = (args.output or project / "results" / "nqg_exact_hybrid").resolve()
    matched = project / "results" / "nqg_matched"
    if output in (matched, project / "results" / "nqg_hybrid"):
        parser.error("use a separate directory for the exact hybrid")
    if args.stage == "self-test":
        save_method(output)
        return
    v3.torch.set_num_threads(1)
    v3.torch.set_num_interop_threads(1)
    v3.torch.use_deterministic_algorithms(True)
    manifest = v3.read_json(project / "data" / "mcd" / "sources.json")["mcd"]
    budget = load_budget(project)
    suite = {"priority": PRIORITY, "optional": OPTIONAL, "all": PRIORITY + OPTIONAL}[args.suite]
    cases = [Case(split, policy, labels, seed) for seed in args.seeds for labels, policy in suite for split in args.splits]
    if args.stage in ("fit", "both"):
        spent = 0.0
        for case in cases:
            record = fit_fallback(case, project, manifest, budget, matched, output, args.worker_fit_budget - spent)
            spent += record["fit_cpu_seconds"]
        print(f"{len(cases)} frozen fallback checkpoints, {spent:.2f} CPU s of added fitting", flush=True)
    if args.stage in ("rank-fit", "both"):
        save_method(output)
        for case in cases:
            ranker_fit(case, project, manifest, budget, matched, output)
        print(f"{len(cases)} frozen rankers, {added_fit_cpu(output):.2f} CPU s total added fitting", flush=True)
    if args.stage in ("score", "both"):
        for case in cases:
            score_case(case, project, manifest, matched, output)
    if args.stage in ("summarize", "both"):
        summarize(output, cases)


if __name__ == "__main__":
    main()
