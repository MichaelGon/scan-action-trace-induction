"""Matched CPU-sized NQG–Transformer hybrid over frozen SCAN label budgets."""

import argparse
import json
import os
import random
import sys
from dataclasses import dataclass
from itertools import groupby, islice
from pathlib import Path
from time import perf_counter, process_time

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from run_matched import DEFAULT_PROJECT, REVISION, decode, file_hash, qcfg_parser, qcfg_rule

sys.path.insert(0, str(DEFAULT_PROJECT))
from neural_baseline import (BOS, EOS, PAD, SPECIAL, Example, Translator, encoded_rows,
                             evaluate, loss_sum, training_batches)
from src.data import read_pairs


SPLITS = ("mcd1", "mcd2", "mcd3")
POLICIES = ("coverage", "length_matched", "uniform")
SEED = 42
CONFIG = dict(width=48, heads=4, encoder_layers=2, decoder_layers=2, ff_width=96, dropout=0.1)
SCHEDULE = dict(epochs=100, batch_size=16, lr=0.002, warmup_steps=32, max_actions=64, threads=1)
EVAL_BATCH_SIZE = 128
EXHAUSTIVE_CASE_BUDGET = 200_000
SHORTLIST_SIZE = 64
LONG_TARGET_THRESHOLD = 512


@dataclass(frozen=True)
class Case:
    split: str
    policy: str
    labels: int

    @property
    def name(self):
        prefix = "" if self.policy == "coverage" else f"{self.policy}_"
        return f"{prefix}{self.split}_labels{self.labels}_seed{SEED}"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def selected_training(project, manifest, budget, case):
    indices = budget[case]
    train_path = project / "data" / "mcd" / f"{case.split}_train.txt"
    train_sha = file_hash(train_path)
    if train_sha != manifest[case.split]["train"]["sha256"]:
        raise ValueError(f"Changed official training file for {case.split}")
    rows = read_pairs(train_path)
    if (len(indices) != case.labels or len(set(indices)) != case.labels
            or any(index < 0 or index >= len(rows) for index in indices)):
        raise ValueError(f"Invalid frozen training indices for {case.name}")
    selected = [rows[index] for index in indices]
    content = "".join(f"{' '.join(command)}\t{' '.join(actions)}\n" for command, actions in selected)
    return [Example(command, actions) for command, actions in selected], content, train_sha


def fit(case, project, manifest, budget, matched, output, budget_remaining):
    wall_start, cpu_start = perf_counter(), process_time()
    directory = output / case.name
    directory.mkdir(parents=True, exist_ok=True)
    rows, selected_tsv, train_sha = selected_training(project, manifest, budget, case)
    frozen_tsv = matched / case.name / "selected_train.tsv"
    if frozen_tsv.is_file() and frozen_tsv.read_bytes() != selected_tsv.encode("utf-8"):
        raise ValueError(f"Frozen NQG labels disagree with official train indices for {case.name}")
    checkpoint_path = directory / "checkpoint.pt"
    fit_path = directory / "training.json"
    labels_path = directory / "selected_train.tsv"
    identity = dict(split=case.split, policy=case.policy, labels=case.labels, seed=SEED,
                    config=CONFIG, schedule=SCHEDULE, full_train_sha256=train_sha,
                    train_indices=budget[case])
    if fit_path.exists():
        saved = read_json(fit_path)
        if (any(saved[key] != value for key, value in identity.items())
                or saved["checkpoint_sha256"] != file_hash(checkpoint_path)
                or labels_path.read_bytes() != selected_tsv.encode("utf-8")):
            raise ValueError(f"Saved fit inputs or checkpoint differ for {case.name}")
        return saved
    if checkpoint_path.exists():
        raise ValueError(f"Found a checkpoint without fitting metadata in {directory}")
    labels_path.write_bytes(selected_tsv.encode("utf-8"))

    torch.manual_seed(SEED)
    rng = random.Random(SEED)
    source_words = list(SPECIAL) + sorted({word for row in rows for word in row.command})
    target_words = list(SPECIAL) + sorted({word for row in rows for word in row.actions})
    encoded = encoded_rows(rows, source_words, target_words)
    model = Translator(len(source_words), len(target_words), **CONFIG)
    optimizer = torch.optim.AdamW(model.parameters(), lr=SCHEDULE["lr"], betas=(0.9, 0.98))
    history = []
    steps = 0
    for epoch in range(1, SCHEDULE["epochs"] + 1):
        if process_time() - cpu_start >= budget_remaining:
            raise RuntimeError(f"Aggregate neural-fit budget reached before finishing {case.name}")
        summed_loss, tokens = 0.0, 0
        for source, target in training_batches(encoded, SCHEDULE["batch_size"], rng):
            steps += 1
            if steps <= SCHEDULE["warmup_steps"]:
                optimizer.param_groups[0]["lr"] = SCHEDULE["lr"] * steps / SCHEDULE["warmup_steps"]
            optimizer.zero_grad(set_to_none=True)
            loss, count = loss_sum(model, source, target)
            (loss / count).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            summed_loss += loss.detach().item()
            tokens += count
        history.append(dict(epoch=epoch, train_loss=summed_loss / tokens))

    checkpoint = dict(model=model.state_dict(), source_words=source_words, target_words=target_words,
                      config=CONFIG, seed=SEED, epoch=SCHEDULE["epochs"], max_actions=SCHEDULE["max_actions"])
    temporary = checkpoint_path.with_suffix(".tmp")
    torch.save(checkpoint, temporary)
    temporary.replace(checkpoint_path)
    result = dict(**identity, parameters=sum(p.numel() for p in model.parameters()), steps=steps,
                  selected_train_tsv_sha256=file_hash(labels_path), checkpoint_sha256=file_hash(checkpoint_path),
                  history=history, fit_wall_seconds=perf_counter() - wall_start,
                  fit_cpu_seconds=process_time() - cpu_start)
    write_json(fit_path, result)
    print(f"Fit {case.name} in {result['fit_wall_seconds']:.2f} wall s / "
          f"{result['fit_cpu_seconds']:.2f} CPU s", flush=True)
    return result


def grammar_outputs(command, rules):
    def apply(_begin, _end, rule, children):
        return qcfg_rule.apply_target(rule, children)

    return qcfg_parser.parse(command, rules, apply, lambda nodes: sorted(set(nodes)))


@torch.inference_mode()
def rank_grammar(model, sources, commands, rules, target_words, case):
    """Score outputs from a gold-blind chart, shortlisting very large cases."""
    memory, padding = model.encode(pad_sequence(sources, batch_first=True))
    order = {rule: rank for rank, rule in enumerate(rules)}
    target_ids = {word: index for index, word in enumerate(target_words)}
    records = []
    ambiguous_total = 0
    longest = 0
    for command in commands:
        outputs = grammar_outputs(command, rules)
        if len(outputs) > 1:
            ambiguous_total += len(outputs)
            longest = max(longest, max(action.count(" ") + 2 for action in outputs))
    cap = SHORTLIST_SIZE if ambiguous_total > EXHAUSTIVE_CASE_BUDGET else None
    long_targets = cap is None and longest > LONG_TARGET_THRESHOLD

    def candidates():
        for index, command in enumerate(commands):
            outputs = grammar_outputs(command, rules)
            deterministic = decode(" ".join(command), rules, order)
            if (outputs and deterministic not in outputs) or (not outputs and deterministic is not None):
                raise ValueError(f"Deterministic and exhaustive QCFG charts disagree on row {index}")
            records.append(dict(nqg_deterministic=deterministic, candidate_count=len(outputs),
                                nqg_ranker=outputs[0] if len(outputs) == 1 else None,
                                nqg_ranker_mean_log_probability=None, candidates=outputs if cap is None else None))
            if cap is not None and len(outputs) > cap:
                # The sample is independent of targets and always contains the frozen decode.
                rng = random.Random(f"{SEED}:{case.name}:{index}")
                others = [output for output in outputs if output != deterministic]
                outputs = sorted([deterministic, *rng.sample(others, cap - 1)])
            records[index]["ranked_candidate_count"] = len(outputs)
            if len(outputs) > 1:
                for output in outputs:
                    yield index, output

    tasks = candidates()

    def batches():
        def width(pair):
            return pair[1].count(" ") + 2  # action tokens plus EOS

        pool_size = EVAL_BATCH_SIZE * 24 if cap or long_targets else EVAL_BATCH_SIZE
        for pool in iter(lambda: list(islice(tasks, pool_size)), []):
            if cap or long_targets:
                pool.sort(key=width)
            groups = (pool,)
            if long_targets:
                groups = (list(group) for _, group in groupby(pool, key=lambda pair: width(pair) // 16))
            for group in groups:
                batch_size = EVAL_BATCH_SIZE
                if long_targets:
                    batch_size = min(batch_size, max(1, 2_000_000 // width(group[-1]) ** 2))
                for start in range(0, len(group), batch_size):
                    yield group[start:start + batch_size]

    previous_fastpath = torch.backends.mha.get_fastpath_enabled()
    # For long targets the SDPA path avoids a per-example dense attention mask.
    if long_targets:
        torch.backends.mha.set_fastpath_enabled(False)
    try:
        for batch in batches():
            indices = [index for index, _ in batch]
            labels = pad_sequence([torch.tensor([BOS] + [target_ids[word] for word in action.split()] + [EOS])
                                   for _, action in batch], batch_first=True)
            logits = model.output(model.decode(labels[:, :-1], memory[indices], padding[indices]))
            targets = labels[:, 1:]
            selected = logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            non_pad = targets.ne(PAD)
            scores = (selected.masked_fill(~non_pad, 0).sum(dim=-1) / non_pad.sum(dim=-1)).tolist()
            for (index, action), score in zip(batch, scores):
                record = records[index]
                best = record["nqg_ranker_mean_log_probability"]
                if best is None or score > best or (score == best and action < record["nqg_ranker"]):
                    record["nqg_ranker"], record["nqg_ranker_mean_log_probability"] = action, score
    finally:
        torch.backends.mha.set_fastpath_enabled(previous_fastpath)
    return records, cap


def extract_scores(records):
    def score(key, subset):
        correct = sum(row[key] for row in subset)
        return dict(correct=correct, rows=len(subset), exact_match=correct / len(subset) if subset else None)

    covered = [row for row in records if row["candidate_count"]]
    uncovered = [row for row in records if not row["candidate_count"]]
    methods = ("nqg_deterministic", "nqg_ranker", "fallback", "hybrid")
    result = {method: score(f"{method}_correct", records) for method in methods}
    result["nqg_oracle"] = score("qcfg_gold_derivable", records)
    result["fallback_on_uncovered"] = score("fallback_correct", uncovered)
    result["ranker_on_covered"] = score("nqg_ranker_correct", covered)
    result["nqg_covered"] = len(covered)
    result["nqg_ambiguous"] = sum(row["candidate_count"] > 1 for row in covered)
    result["candidate_total"] = sum(row["candidate_count"] for row in records)
    result["candidate_max_per_input"] = max(row["candidate_count"] for row in records)
    result["fallback_missing_eos"] = sum(not row["fallback_eos"] for row in records)
    return result


def score_case(case, project, manifest, matched, output):
    started = perf_counter()
    directory = output / case.name
    frozen = matched / case.name
    fit_record = read_json(directory / "training.json")
    nqg_record = read_json(frozen / "metrics.json")
    rules_path = frozen / "rules.txt"
    selected_sha = file_hash(directory / "selected_train.tsv")
    checkpoint_path = directory / "checkpoint.pt"
    checkpoint_sha = file_hash(checkpoint_path)
    if (nqg_record["upstream_revision"] != REVISION or fit_record["train_indices"] != nqg_record["train_indices"]
            or selected_sha != fit_record["selected_train_tsv_sha256"]
            or selected_sha != nqg_record["selected_train_tsv_sha256"]
            or selected_sha != file_hash(frozen / "selected_train.tsv")
            or checkpoint_sha != fit_record["checkpoint_sha256"]
            or file_hash(rules_path) != nqg_record["grammar_sha256"]):
        raise ValueError(f"Artifact mismatch between the hybrid and frozen NQG for {case.name}")
    rules = [qcfg_rule.rule_from_string(line) for line in rules_path.read_text(encoding="utf-8").splitlines()]
    test_path = project / "data" / "mcd" / f"{case.split}_test.txt"
    test_sha = file_hash(test_path)
    if test_sha != manifest[case.split]["test"]["sha256"] or test_sha != nqg_record["test_sha256"]:
        raise ValueError(f"Changed official test file for {case.split}")
    metrics_path = directory / "metrics.json"
    if metrics_path.exists():
        metrics = read_json(metrics_path)
        expected = dict(case=case.name, checkpoint_sha256=checkpoint_sha,
                        grammar_sha256=nqg_record["grammar_sha256"], selected_train_tsv_sha256=selected_sha,
                        test_sha256=test_sha)
        if (any(metrics[key] != value for key, value in expected.items())
                or not (directory / "predictions.jsonl").is_file()):
            raise ValueError(f"Saved score does not match the frozen artifacts for {case.name}")
        if "ranker_search" not in metrics:
            metrics["ranker_search"] = dict(mode="exhaustive", candidate_cap=None, capped_inputs=0,
                                            scored_candidates=metrics["scores"]["candidate_total"]
                                            - metrics["scores"]["nqg_covered"] + metrics["scores"]["nqg_ambiguous"])
            write_json(metrics_path, metrics)
        return metrics
    test = read_pairs(test_path)
    archived = [json.loads(line) for line in (frozen / "evaluation.jsonl").read_text(encoding="utf-8").splitlines()]
    if len(archived) != len(test) or len(test) != manifest[case.split]["test"]["rows"]:
        raise ValueError(f"Unexpected evaluation row count for {case.name}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    source_words, target_words = checkpoint["source_words"], checkpoint["target_words"]
    model = Translator(len(source_words), len(target_words), **checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    examples = [Example(command, None) for command, _ in test]
    encoded = encoded_rows(examples, source_words, target_words)
    ranked, cap = rank_grammar(model, [source for source, _ in encoded], [row.command for row in examples],
                               rules, target_words, case)
    _, fallback = evaluate(model, encoded, examples, target_words, EVAL_BATCH_SIZE, checkpoint["max_actions"])

    records = []
    for index, ((source, target), ranked_row, greedy, old) in enumerate(zip(test, ranked, fallback, archived)):
        gold = " ".join(target)
        candidate_outputs = ranked_row.pop("candidates")
        covered = ranked_row["candidate_count"] > 0
        gold_derivable = (gold in candidate_outputs if candidate_outputs is not None
                           else qcfg_parser.can_parse(" ".join(source), gold, rules))
        deterministic = ranked_row["nqg_deterministic"]
        ranker = ranked_row["nqg_ranker"]
        if (old["test_index"] != index or old["qcfg_prediction"] != deterministic
                or old["qcfg_gold_derivable"] != gold_derivable):
            raise ValueError(f"Matched NQG replay disagrees for {case.name} on row {index}")
        prediction = " ".join(greedy["pred"])
        greedy_correct = greedy["eos"] and prediction == gold
        records.append(dict(test_index=index, command=" ".join(source), gold=gold, **ranked_row,
                            qcfg_gold_derivable=gold_derivable,
                            nqg_deterministic_correct=deterministic == gold, nqg_ranker_correct=ranker == gold,
                            fallback=prediction, fallback_eos=greedy["eos"], fallback_correct=greedy_correct,
                            hybrid=ranker if covered else prediction, hybrid_route="qcfg" if covered else "fallback",
                            hybrid_correct=ranker == gold if covered else greedy_correct))
    scores = extract_scores(records)
    if (scores["nqg_deterministic"]["correct"] != nqg_record["qcfg_exact_correct"]
            or scores["nqg_covered"] != nqg_record["qcfg_source_covered"]
            or scores["nqg_oracle"]["correct"] != nqg_record["qcfg_oracle_correct"]
            or scores["hybrid"]["correct"] != scores["nqg_ranker"]["correct"]
            + scores["fallback_on_uncovered"]["correct"]):
        raise ValueError(f"Inconsistent NQG or hybrid totals for {case.name}")
    temporary = directory / "predictions.tmp"
    with temporary.open("w", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    temporary.replace(directory / "predictions.jsonl")
    search = dict(mode="shortlist" if cap else "exhaustive", candidate_cap=cap,
                  capped_inputs=sum(row["ranked_candidate_count"] < row["candidate_count"] for row in records),
                  scored_candidates=sum(row["ranked_candidate_count"] for row in records
                                        if row["ranked_candidate_count"] > 1))
    metrics = dict(case=case.name, split=case.split, labels=case.labels, seed=SEED, policy=case.policy,
                   parameters=fit_record["parameters"], fit_wall_seconds=fit_record["fit_wall_seconds"],
                   fit_cpu_seconds=fit_record["fit_cpu_seconds"], score_wall_seconds=perf_counter() - started,
                   checkpoint_sha256=checkpoint_sha, grammar_sha256=nqg_record["grammar_sha256"],
                   selected_train_tsv_sha256=selected_sha, test_sha256=test_sha, ranker_search=search, scores=scores)
    write_json(metrics_path, metrics)
    print(f"Scored {case.name} in {metrics['score_wall_seconds']:.2f} s, "
          f"{scores['nqg_covered']} covered, {scores['candidate_total']} candidates, "
          f"hybrid {scores['hybrid']['correct']}/{len(records)}", flush=True)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=DEFAULT_PROJECT)
    parser.add_argument("--matched", type=Path, help="directory of frozen matched official NQG runs")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--stage", choices=("fit", "score", "both"), default="both")
    parser.add_argument("--coverage-418", action="store_true", help="add the three coverage-418 cases")
    parser.add_argument("--fit-budget", type=float, default=float("inf"), help="optional cap on fitting CPU seconds")
    args = parser.parse_args()
    if os.environ.get("PYTHONHASHSEED") != "0":
        parser.error("set PYTHONHASHSEED=0 before launching Python")
    project = args.project.resolve()
    output = (args.output or project / "results" / "nqg_hybrid").resolve()
    matched = (args.matched or project / "results" / "nqg_matched").resolve()
    if output == matched:
        parser.error("hybrid and frozen NQG results require separate directories")
    torch.set_num_threads(SCHEDULE["threads"])
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    manifest = read_json(project / "data" / "mcd" / "sources.json")["mcd"]
    records = read_json(project / "results" / "label_budget_test.json")["runs"]
    budget = {Case(row["split"], row["policy"], row["labels"]): row["train_indices"]
              for row in records if row["seed"] == SEED}
    cases = [Case(split, policy, 128) for split in SPLITS for policy in POLICIES]
    if args.coverage_418:
        cases.extend(Case(split, "coverage", 418) for split in SPLITS)

    if args.stage in ("fit", "both"):
        fit_cpu = 0.0
        for case in cases:
            row = fit(case, project, manifest, budget, matched, output, args.fit_budget - fit_cpu)
            fit_cpu += row["fit_cpu_seconds"]
        print(f"Frozen {len(cases)} checkpoints, aggregate fit CPU {fit_cpu:.2f} s", flush=True)
    if args.stage in ("score", "both"):
        missing = [case.name for case in cases if not (matched / case.name / "metrics.json").is_file()]
        if missing:
            parser.error(f"matched NQG runs unavailable: {', '.join(missing)}")
        results = [score_case(case, project, manifest, matched, output) for case in cases]
        summary = dict(model="CPU-sized NQG–Transformer hybrid", nqg_revision=REVISION, torch=torch.__version__,
                       python=sys.version.split()[0], seed=SEED, config=CONFIG, schedule=SCHEDULE,
                       ranker="mean teacher-forced conditional token log probability including EOS",
                       ranker_tie_break="lexicographically earliest unique QCFG output",
                       ranker_shortlist=dict(exhaustive_case_budget=EXHAUSTIVE_CASE_BUDGET,
                                             per_input_cap=SHORTLIST_SIZE, includes_nqg_deterministic=True),
                       fit_cpu_seconds=sum(row["fit_cpu_seconds"] for row in results),
                       fit_wall_seconds=sum(row["fit_wall_seconds"] for row in results),
                       score_wall_seconds=sum(row["score_wall_seconds"] for row in results), runs=results)
        write_json(output / "summary.json", summary)


if __name__ == "__main__":
    main()
