"""Score the trace learner on the released MC² SCAN test subsets."""

import argparse
import json
import random
import re
from hashlib import sha256
from pathlib import Path
from statistics import mean
from zipfile import ZipFile

from src.data import PROJECT, read_pairs, split_file
from src.sparse_trace import MaskedInfixTraceLearner


RELEASE = "https://huggingface.co/datasets/xzyxzy/MC2/blob/984352b76ec75e21238ea2464537971708dc7805/dataset.zip"
PAPER = "https://aclanthology.org/2025.findings-emnlp.406.pdf#page=6"
TEST_INDEX_SHA = "2337fe835fbdbe19796c50ebcbd63713efba74d4fef7698470f2128e0d620466"
SCORES = {"DeepSeek-2.5": (76.6, 88.4, 57.5), "Qwen-plus": (78.2, 94.9, 59.4), "GPT-4o": (82.4, 90.8, 67.1)}
DEMONSTRATIONS = {"mcd1": (1696, 6.332), "mcd2": (1805, 6.682), "mcd3": (1698, 6.193)}
DEMO_SHA = {
    "mcd1": "e2226b5d21568c5581d0e2851ea2e8a0e6df031e4a28a62585db932896f2b5d2",
    "mcd2": "7de79bf5770e16c024783f3da1366f15055849319b9b72f9c92694d9c11c4524",
    "mcd3": "b60eec0e93f87a8be45829dd277502628db6886371eacfb01279728fc8f96a7c",
}
FOLD_SIZE = 200


def expand_actions(text):
    expanded = re.sub(r"\(([A-Z\s]+)\)\s*\*\s*(\d+)",
                      lambda group: (group[1].strip() + " ") * int(group[2]), text)
    return tuple("I_TURN_" + word if word in {"LEFT", "RIGHT"} else "I_" + word
                 for word in expanded.split())


def verify_release(path):
    """Return released selections after verifying ordered train/test pairs."""
    verified = {}
    with ZipFile(path) as archive:
        for split, expected in DEMONSTRATIONS.items():
            prefix = f"dataset/scan/{split}"
            index_member = f"{prefix}_test_idx_size=1000.json"
            indices = archive.read(index_member)
            if sha256(indices).hexdigest() != TEST_INDEX_SHA:
                raise ValueError(f"{split}: unexpected test index file")
            source = {"test_indices": {"member": index_member, "sha256": TEST_INDEX_SHA}}
            pairs = {}
            for part in ("train", "test"):
                member = f"{prefix}_{part}.jsonl"
                raw = archive.read(member)
                authors = [json.loads(line) for line in raw.splitlines()]
                normalized = [(tuple(row["input"].split()), expand_actions(row["output"])) for row in authors]
                official = split_file(split, part)
                pairs[part] = read_pairs(official)
                if normalized != pairs[part]:
                    raise ValueError(f"{split}/{part}: released rows differ from official SCAN")
                source[part] = {"member": member, "sha256": sha256(raw).hexdigest(),
                                "official_file": str(official.relative_to(PROJECT)),
                                "official_sha256": sha256(official.read_bytes()).hexdigest()}
            setting = "model=benepar_en3_large_match=vector-all-mpnet-base-v2_select=bfs_demo=bfs_cc=False_cf=True"
            demo_member = f"dataset/scan/parser_chunk/{split}_k=1_size=1000_{setting}.json"
            raw = archive.read(demo_member)
            demo_hash = sha256(raw).hexdigest()
            if demo_hash != DEMO_SHA[split]:
                raise ValueError(f"{split}: unexpected demonstration file")
            demos = json.loads(raw)["train_idx"]
            ids = json.loads(indices)["test_idx"]
            if len(ids) != 1000 or len(set(ids)) != 1000 or len(demos) != len(ids):
                raise ValueError(f"{split}: unexpected test/demo alignment")
            unique_demo_ids = set().union(*demos)
            if (not unique_demo_ids <= set(range(len(pairs["train"])))
                    or not set(ids) <= set(range(len(pairs["test"])))
                    or (len(unique_demo_ids), mean(map(len, demos))) != expected):
                raise ValueError(f"{split}: unexpected demonstration lists")
            source["demonstrations"] = {"member": demo_member, "sha256": demo_hash}
            verified[split] = pairs, ids, demos, source
    return verified


def fit_on_indices(train, indices):
    return MaskedInfixTraceLearner().fit(train[index] for index in sorted(indices))


def fit_record(train, train_ids, retrieval_positions):
    return {"retrieval_positions": retrieval_positions, "train_indices": sorted(train_ids),
            "labelled_pairs": len(train_ids),
            "train_pairs_sha256": sha256(json.dumps([train[i] for i in sorted(train_ids)]).encode()).hexdigest()}


def matched_replay(verified, per_query=False):
    result = []
    for split, (pairs, ids, demos, source) in verified.items():
        train, test = pairs["train"], pairs["test"]
        all_positions = list(range(len(ids)))
        union_ids = set().union(*demos)
        union_model = fit_on_indices(train, union_ids)
        queries = []
        folds = []
        for start in range(0, len(ids), FOLD_SIZE):
            stop = start + FOLD_SIZE
            positions = all_positions[:start] + all_positions[stop:]
            fold_ids = set().union(*(demos[i] for i in positions))
            fold_model = fit_on_indices(train, fold_ids)
            fold = fit_record(train, fold_ids, positions)
            fold["scored_positions"] = [start, stop]
            fold["excluded_list_labels_still_available"] = len(set().union(*demos[start:stop]) & fold_ids)
            for position in range(start, stop):
                test_index = ids[position]
                command, gold = test[test_index]
                query = {"position": position, "test_index": test_index, "command": command, "gold": gold,
                         "own_demo_indices": demos[position], "cross_fit_fold": len(folds)}
                for name, model in (("union", union_model), ("cross_fit", fold_model)):
                    prediction = model.predict(command)
                    query[name] = {"prediction": prediction, "correct": prediction == gold}
                if per_query:
                    prediction = fit_on_indices(train, set(demos[position])).predict(command) if demos[position] else None
                    query["per_query"] = {"prediction": prediction, "correct": prediction == gold}
                queries.append(query)
            fold["correct"] = sum(row["cross_fit"]["correct"] for row in queries[start:stop])
            folds.append(fold)
        modes = ("union", "cross_fit", "per_query") if per_query else ("union", "cross_fit")
        results = {name: {"correct": sum(row[name]["correct"] for row in queries),
                          "no_prediction": sum(row[name]["prediction"] is None for row in queries)}
                   for name in modes}
        result.append({"split": split, "test_rows": len(ids), "source": source, "scores": results,
                       "union_fit": fit_record(train, union_ids, all_positions), "cross_fit_folds": folds,
                       "queries": queries})
    return {"paper": PAPER, "data_release": RELEASE, "mc2_published_exact_match_percent": SCORES,
            "learner": "MaskedInfixTraceLearner", "cross_fit_fold_size": FOLD_SIZE,
            "indexing": "Zero-based official split row IDs and released query-list positions. Fold intervals are half-open.",
            "train_pairs_hash": "SHA-256 of UTF-8 Python default JSON for tokenized (command, actions) pairs in sorted train-index order.",
            "scope": "Only official train action labels are used for fitting. The union uses retrieval lists for all evaluation inputs. Each cross-fit model excludes its own fold's lists, but still uses lists produced from other evaluation inputs. Labels retrieved by another query may overlap. MC² prompts independently per query.",
            "comparisons": result}


def replay():
    root = PROJECT / "results"
    selections = []
    for name in ("masked_infix_test.json", "masked_infix_test_repeats.json"):
        selections.extend(json.loads((root / name).read_bytes())["runs"])
    result = []
    for split, (unique_labels, mean_demos) in DEMONSTRATIONS.items():
        train = read_pairs(split_file(split, "train"))
        test = read_pairs(split_file(split, "test"))
        ids = random.Random(0).sample(range(len(test)), 1000)
        encoded = json.dumps({"test_idx": ids}).encode()
        if sha256(encoded).hexdigest() != TEST_INDEX_SHA:
            raise ValueError(f"{split}: the deterministic indices differ from the MC² release")
        runs = []
        for row in selections:
            if (row["split"], row["policy"], row["labels"]) != (split, "uniform", 64):
                continue
            model = MaskedInfixTraceLearner().fit(train[i] for i in row["train_indices"])
            correct = sum(model.predict(test[i][0]) == test[i][1] for i in ids)
            runs.append({"seed": row["seed"], "correct": correct})
        if len(runs) != 10:
            raise ValueError(f"{split}: expected ten fixed selections")
        result.append({"split": split, "test_rows": len(ids), "trace_labels_per_fit": 64, "trace": runs,
                       "mc2_distinct_demonstration_pairs": unique_labels, "mc2_mean_demos_per_query": mean_demos})
    return {"paper": PAPER, "data_release": RELEASE, "test_indices_sha256": TEST_INDEX_SHA,
            "mc2_published_exact_match_percent": SCORES, "comparisons": result}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release", type=Path, help="optional authors' dataset.zip for provenance checks")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--matched-demonstrations", action="store_true", help="fit union and cross-fit MC² labels")
    parser.add_argument("--per-query", action="store_true", help="also fit an independent learner for each prompt")
    args = parser.parse_args()
    if args.per_query and not args.matched_demonstrations:
        parser.error("--per-query requires --matched-demonstrations")
    if args.matched_demonstrations and not args.release:
        parser.error("--matched-demonstrations requires the released ZIP or the exact SCAN members in a ZIP")
    name = "mc2_matched_demonstrations.json" if args.matched_demonstrations else "mc2_comparison.json"
    output = args.output or PROJECT / "results" / name
    verified = None
    if args.release:
        verified = verify_release(args.release)
    result = matched_replay(verified, args.per_query) if args.matched_demonstrations else replay()
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("x" if args.matched_demonstrations else "w", encoding="utf-8") as handle:
        handle.write(json.dumps(result, indent=2) + "\n")
