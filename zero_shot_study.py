"""Reconstruct the sDTM zero-shot SCAN test and evaluate a train-licensed copier."""

import argparse
import ast
import json
import math
import random
import runpy
from collections import Counter
from copy import copy
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from src.data import PROJECT, read_pairs, split_file, write_pairs
from src.sparse_trace import SparseTraceLearner


SDTM_REVISION = "de132183849256d76a31c6e1af25208402de2c1c"
SCAN_REVISION = "c4b756cbc010d75c912f16c42c8f15dc6b7e6c8f"
PREPROCESS = "preprocessing/preprocess_scan.py"
PREPROCESS_SHA = "58e8ff42b8184df6796f92ab9ea722505042a4c71910c0b2934c19a382def523"
PAPER = (
    "https://proceedings.neurips.cc/paper_files/paper/2024/file/"
    "ccfa9ba5a84d0e4c620093d27102b7c5-Paper-Conference.pdf"
)
SDTM = f"https://github.com/psoulos/sdtm/blob/{SDTM_REVISION}"


class LicensedCopyTrace:
    """Treat unseen words as provisional lexical entries in a single query."""

    def __init__(self, examples):
        self.learner = SparseTraceLearner().fit(examples)
        self.input_vocabulary = {token for command, _ in examples for token in command}
        links = self.learner.lexicon
        self.identity_words = sorted(word for word, action in links.items() if word == action)
        self.copy_licensed = len(self.identity_words) >= 2 and len(self.identity_words) == len(links)

    def predict(self, command, allow_copy=True):
        unseen_positions = {i for i, word in enumerate(command) if word not in self.input_vocabulary}
        if not allow_copy or not self.copy_licensed or not unseen_positions:
            return self.learner.predict(command)

        # Share the fitted templates without changing the model's vocabulary.
        decoder = copy(self.learner)
        decoder.lexicon = {**self.learner.lexicon, **{command[i]: command[i] for i in unseen_positions}}
        derivation = decoder.derive(command)
        if derivation is None or not unseen_positions.issubset(derivation.trace):
            return None
        return decoder.render(command, derivation.trace)


def digest_file(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def flatten_tree(tree):
    return tuple(token for token in tree.split() if token not in {"(", ")", "<NT>", "<EOB>"})


def laud_tree(actions):
    """Place the actions left to right at one depth, with a unary singleton root."""
    def subtree(tokens, width):
        if width == 1:
            return tokens[0]
        half = width // 2
        children = [subtree(tokens[:half], half)]
        if len(tokens) > half:
            children.append(subtree(tokens[half:], half))
        return f"( <NT> {' '.join(children)} )"

    if not actions:
        return None
    return subtree(actions, max(2, 1 << (len(actions) - 1).bit_length()))


def author_tree_functions(author_root):
    path = author_root / PREPROCESS
    code = path.read_bytes()
    if sha256(code).hexdigest() != PREPROCESS_SHA:
        raise ValueError(f"Expected preprocess_scan.py from sDTM {SDTM_REVISION}")
    module = ast.parse(code, str(path))
    wanted = {"build_separate_tree", "build_out_parsed_tree", "build_parsed_tree", "build_leaves_tree"}
    functions = [node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in wanted]
    if {node.name for node in functions} != wanted:
        raise ValueError("Missing sDTM tree transformations")

    # separate_to_parsed takes the separate source tree and only the target
    # returned by build_parsed_tree. The internal NLTK source tree is discarded.
    namespace = {"build_in_parsed_tree": lambda _tokens: None, "math": math}
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["build_separate_tree"], namespace["build_parsed_tree"], namespace["build_leaves_tree"]


def check_released_iid(author_root, build_leaves_tree):
    """Validate flattening against the actual files shipped at the pinned revision."""
    directory = author_root / "data/SCAN/simple_split/separate_to_parsed"
    manifests = {}
    partitions = {}
    for part in ("train", "validation", "test"):
        path = directory / f"{part}.json"
        laud_path = directory.with_name("separate_to_leaves") / path.name
        trees = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        partitions[part] = [(flatten_tree(row["source"]), flatten_tree(row["target"])) for row in trees]
        expected = [build_leaves_tree(list(actions), push_single_output_node_down=True)
                    for _, actions in partitions[part]]
        released = [json.loads(line) for line in laud_path.read_text(encoding="utf-8").splitlines()]
        actual = [row["target"] for row in released]
        if actual != expected or [laud_tree(actions) for _, actions in partitions[part]] != actual:
            raise ValueError(f"LAUD encoder differs from the released IID {part} trees")
        if [flatten_tree(row["source"]) for row in released] != [command for command, _ in partitions[part]]:
            raise ValueError(f"Released IID {part} LAUD commands differ from the parsed commands")
        manifests[part] = {"rows": len(trees), "parsed_sha256": digest_file(path), "laud_sha256": digest_file(laud_path)}
    if partitions["train"] != read_pairs(split_file("simple", "train")):
        raise ValueError("Released IID training leaves differ from the original SCAN pairs or order")
    if partitions["validation"] != partitions["train"]:
        raise ValueError("Expected the released IID validation file to mirror training")
    if partitions["test"] != read_pairs(split_file("simple", "test")):
        raise ValueError("Released IID test leaves differ from the original SCAN pairs or order")
    return {"files": manifests, "validation_is_train_copy": True}


def prepare(author_root, directory, seed):
    source_tree, parsed_tree, build_leaves_tree = author_tree_functions(author_root)
    iid = check_released_iid(author_root, build_leaves_tree)
    node_path = author_root / "node.py"
    if digest_file(node_path) != "28059dd630a1643eed9d02542826f1fad9d3d6e743af6b3d4d1ba34fb07b0e79":
        raise ValueError(f"Expected node.py from sDTM {SDTM_REVISION}")
    nodes = runpy.run_path(str(node_path))
    raw_files = {part: split_file("jump", part) for part in ("train", "test")}
    raw_train = read_pairs(raw_files["train"])
    repeated = Counter(command for command, _ in raw_train if len(command) == 1)
    composed_words = {word for command, _ in raw_train if len(command) > 1 for word in command}
    heldout = [command for command, count in repeated.items() if count > 1 and command[0] not in composed_words]
    if len(heldout) != 1:
        raise ValueError("Expected one replicated isolated primitive in the source split")
    removed = heldout[0]
    training_pool = [row for row in raw_train if row[0] != removed]
    # The author samples 25% of the pool by default. Their sampled indices and
    # preprocessing seed for the unshipped zero-shot split are unavailable.
    validation_indices = random.Random(seed).sample(range(len(training_pool)), len(training_pool) // 4)
    validation_ids = set(validation_indices)
    partitions = {
        "train": [row for i, row in enumerate(training_pool) if i not in validation_ids],
        "validation": [training_pool[i] for i in validation_indices],
        "test": read_pairs(raw_files["test"]),
    }
    directory.mkdir(parents=True, exist_ok=True)
    files = {}
    for part, raw in partitions.items():
        flat = []
        trees = sha256()
        gold_laud = []
        max_depths = Counter()
        for command, original_actions in raw:
            source = source_tree(command)
            text = " ".join(command)
            _, canonical = parsed_tree(text, lowercase=False)
            _, shared = parsed_tree(text, lowercase=True)
            actions = flatten_tree(shared)
            if flatten_tree(source) != command or flatten_tree(canonical) != original_actions:
                raise ValueError(f"Author tree disagrees with the canonical SCAN pair for {command!r}")
            if not actions or any(action not in command for action in actions):
                raise ValueError(f"Expected shared-vocabulary actions for {command!r}")
            flat.append((command, actions))
            trees.update((json.dumps({"source": source, "target": shared}) + "\n").encode())
            laud = build_leaves_tree(list(actions), push_single_output_node_down=True)
            if laud != laud_tree(actions):
                raise ValueError(f"LAUD encoder differs for {command!r}")
            for name, tree in (("parsed", shared), ("laud", laud)):
                root, = nodes["text_tree_to_node"](tree, nodes["AddEobTokens"].UNARY)
                max_depths[name] = max(max_depths[name], root.get_max_depth())
            if part == "test":
                gold_laud.append(laud)
        path = directory / f"{part}.txt"
        write_pairs(path, flat)
        files[part] = {"rows": len(flat), "flat_sha256": digest_file(path),
                       "reconstructed_tree_jsonl_sha256": trees.hexdigest(), "max_tree_depth_with_unary_eob": dict(max_depths)}
        if max(max_depths.values()) > 7:
            raise ValueError("Pinned sDTM depth limit would filter some reconstructed rows")
        if gold_laud:
            path = directory / "test_laud.txt"
            path.write_text("\n".join(gold_laud) + "\n", encoding="utf-8")
            files[part]["laud_gold_sha256"] = digest_file(path)

    author_paths = (PREPROCESS, "hyperparameter_search/scan_hparams.yaml", "trainer.py", "node.py", "data.py")
    write_json(directory / "sources.json", {
        "status": "reconstructed; pinned release contains IID trees, no zero_split files",
        "sdtm_revision": SDTM_REVISION,
        "scan_revision": SCAN_REVISION,
        "sdtm_archive_sha256": "025572179fa15a8b71024ecadb34db4939a1f513d631b7d36f6758a3e5bda819",
        "author_sha256": {path: digest_file(author_root / path) for path in author_paths},
        "raw_addprim_sha256": {part: digest_file(path) for part, path in raw_files.items()},
        "raw_train_rows": len(raw_train),
        "removed_input": list(removed),
        "removed_copies": repeated[removed],
        "zero_shot_pool_rows": len(training_pool),
        "validation_seed": seed,
        "validation_fraction": 0.25,
        "tree_encoding": "separate_to_parsed, lowercase=True, default singleton handling",
        "laud_encoding": "separate_to_leaves with shared action symbols and push_single_output_node_down=True, verified against released IID",
        "released_iid_tree_audit": iid,
        "files": files,
    })


def load_verified(directory, sources, part):
    path = directory / f"{part}.txt"
    meta = sources["files"][part]
    rows = read_pairs(path)
    if digest_file(path) != meta["flat_sha256"] or len(rows) != meta["rows"]:
        raise ValueError(f"Changed reconstructed data: {path}")
    return rows


def relabel(rows, source_prefix, target_prefix):
    """Use injective namespaces defined independently of the data vocabularies."""
    return [(tuple(source_prefix + token.encode().hex() for token in command),
             tuple(target_prefix + token.encode().hex() for token in actions)) for command, actions in rows]


def evaluate(model, test, prediction_stream=None, laud_gold=None):
    counts = {name: Counter() for name in ("copy", "no_copy")}
    started = perf_counter()
    for i, (command, gold) in enumerate(test):
        for name, count in counts.items():
            prediction = model.predict(command, allow_copy=name == "copy")
            count["correct"] += prediction == gold
            count["abstained"] += prediction is None
            row = {"variant": name, "command": command, "gold": gold, "prediction": prediction}
            if laud_gold is not None:
                predicted_tree = laud_tree(prediction)
                tree_exact = predicted_tree == laud_gold[i]
                count["laud_tree_exact_correct"] += tree_exact
                row["laud_tree_exact"] = tree_exact
            if prediction_stream is not None:
                prediction_stream.write(json.dumps(row) + "\n")
    return {
        "evaluation_seconds": round(perf_counter() - started, 6),
        **{name: {"rows": len(test), "exact_match": count["correct"] / len(test), **count}
           for name, count in counts.items()},
    }


def run(directory, output):
    sources = json.loads((directory / "sources.json").read_bytes())
    train = load_verified(directory, sources, "train")
    validation = load_verified(directory, sources, "validation")
    variants = [
        ("shared", train, None),
        ("shared_full_pool", train + validation, None),
        ("shared_renamed", relabel(train, "z_", "z_"), ("z_", "z_")),
        ("source_target_disjoint", relabel(train, "s_", "t_"), ("s_", "t_")),
    ]
    fitted = []
    for name, rows, mapping in variants:
        start = perf_counter()
        model = LicensedCopyTrace(rows)
        fit_seconds = round(perf_counter() - start, 6)
        details = {
            "fit_seconds": fit_seconds,
            "train_rows": len(rows),
            "distinct_train_actions": len({token for _, actions in rows for token in actions}),
            "identity_words": model.identity_words,
            "copy_licensed": model.copy_licensed,
            "lexicon": model.learner.lexicon,
        }
        fitted.append((name, model, mapping, details))

    # The first read of the reconstructed or original test occurs after all fits.
    test = load_verified(directory, sources, "test")
    path = directory / "test_laud.txt"
    laud_gold = path.read_text(encoding="utf-8").splitlines()
    if digest_file(path) != sources["files"]["test"]["laud_gold_sha256"] or len(laud_gold) != len(test):
        raise ValueError("Changed reconstructed LAUD targets")
    if any(flatten_tree(tree) != gold for tree, (_, gold) in zip(laud_gold, test)):
        raise ValueError("LAUD target leaves differ from the saved action labels")
    official = read_pairs(split_file("jump", "test"))
    if [command for command, _ in test] != [command for command, _ in official]:
        raise ValueError("Reconstructed test must retain all original Add Jump queries in order")
    exposed_commands = {command for command, _ in train + validation}
    if exposed_commands.intersection(command for command, _ in test):
        raise ValueError("Train/test command overlap in the zero-shot reconstruction")
    heldout = fitted[0][1].input_vocabulary
    unseen = {token for command, _ in test for token in command} - heldout
    if unseen != set(sources["removed_input"]) or not all(unseen.intersection(command) for command, _ in test):
        raise ValueError("Unexpected zero-shot query vocabulary")

    output.mkdir(parents=True, exist_ok=True)
    predictions = output / "shared_predictions.jsonl"
    metrics = {}
    for name, model, mapping, details in fitted:
        evaluation = relabel(test, *mapping) if mapping is not None else test
        if name == "shared":
            with predictions.open("w", encoding="utf-8") as stream:
                scores = evaluate(model, evaluation, stream, laud_gold)
        elif name == "shared_full_pool":
            scores = evaluate(model, evaluation, laud_gold=laud_gold)
        else:
            scores = evaluate(model, evaluation)
        metrics[name] = {**details, **scores}
        print(name, f"fit_seconds={details['fit_seconds']:.3f}",
              f"copy={scores['copy']['correct']}/{len(test)}", f"no_copy={scores['no_copy']['correct']}/{len(test)}")
    write_json(output / "summary.json", {
        "comparison": {
            "reference_model": "sDTM (LAUD trees), SCAN 0-Shot Lexical",
            "table_3_best_of_five": {"laud": 0.98, "parsed": 0.99, "url": PAPER + "#page=10"},
            "table_7_five_run_summary": {"laud_mean": 0.75, "laud_std": 0.22, "parsed_mean": 0.80,
                                         "parsed_std": 0.34, "url": PAPER + "#page=19"},
            "protocol": PAPER + "#page=17",
            "author_config": SDTM + "/hyperparameter_search/scan_hparams.yaml#L4-L20",
            "author_metric": SDTM + "/trainer.py#L545-L554",
            "scoring": "Exact equality of canonical LAUD trees, including all structure labels. The author trainer checks token IDs at non-padding gold roles, so full tree equality satisfies that criterion.",
            "qualification": "Original zero-shot tree files and validation draw were unavailable. LAUD is a deterministic encoder applied after predicting actions.",
        },
        "data": sources,
        "official_addprim_queries_in_original_order": len(official),
        "test_only_input_words": sorted(unseen),
        "shared_predictions_sha256": digest_file(predictions),
        "runs": metrics,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=PROJECT / "data/zero_shot_sdtm")
    parser.add_argument("--output", type=Path, default=PROJECT / "results/zero_shot_sdtm")
    parser.add_argument("--prepare-from", type=Path, help="Unpacked sDTM release at the pinned revision")
    parser.add_argument("--validation-seed", type=int, default=42)
    args = parser.parse_args()
    if args.prepare_from:
        prepare(args.prepare_from, args.data_dir, args.validation_seed)
    run(args.data_dir, args.output)


if __name__ == "__main__":
    main()
