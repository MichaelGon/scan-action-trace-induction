"""Train a factorized pointer transducer with induced alignment supervision."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from time import perf_counter, process_time

import torch
from torch import nn
from torch.nn import functional as F

from src.data import read_pairs
from src.trace import TraceLearner


MODES = ("compiled", "given_length", "free")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validation_split(rows, seed=1729):
    commands = sorted({x for x, _ in rows})
    random.Random(seed).shuffle(commands)
    reserved = set(commands[:max(1, round(0.10 * len(commands)))])
    train = [row for row in rows if row[0] not in reserved]
    dev = [row for row in rows if row[0] in reserved]
    return train, dev


def encode_source(commands, word_ids):
    width = max(map(len, commands))
    ids = torch.zeros((len(commands), width), dtype=torch.long)
    for i, words in enumerate(commands):
        ids[i, :len(words)] = torch.tensor([word_ids.get(word, 1) for word in words])
    return ids


class TrainingData:
    def __init__(self, rows, word_ids, action_ids, compiler):
        self.source = encode_source([x for x, _ in rows], word_ids)
        width = max(len(y) for _, y in rows)
        self.actions = torch.full((len(rows), width), -100, dtype=torch.long)
        self.alignments = torch.full_like(self.actions, -100)
        self.supervised_rows = 0
        for i, (words, gold) in enumerate(rows):
            self.actions[i, :len(gold)] = torch.tensor([action_ids[a] for a in gold])
            if compiler is not None:
                result = compiler.derive(words)
                if result and compiler.render(words, result.trace) == gold:
                    self.alignments[i, :len(gold)] = torch.tensor(result.trace, dtype=torch.long)
                    self.supervised_rows += 1
        self.lengths = (self.actions >= 0).sum(dim=1)


class PointerTransducer(nn.Module):
    def __init__(self, words, actions, width, max_length):
        super().__init__()
        self.max_length = max_length
        self.embedding = nn.Embedding(words, width, padding_idx=0)
        self.encoder = nn.GRU(width, width // 2, batch_first=True, bidirectional=True)
        self.lexical = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, actions))
        self.length = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, 1))
        self.query = nn.Sequential(nn.Linear(width + 17, width), nn.GELU(), nn.Linear(width, width))
        self.key = nn.Linear(width, width, bias=False)
        self.scale = width ** -0.5

    def encode(self, source):
        embeddings = self.embedding(source)
        context, _ = self.encoder(embeddings)
        mask = source > 0
        pooled = (context * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
        log_length = self.length(pooled).squeeze(-1)
        return context, pooled, mask, self.lexical(embeddings), log_length

    def attend(self, encoded, lengths):
        context, pooled, mask, lexical, _ = encoded
        width = int(lengths.max())
        step = torch.arange(width, dtype=torch.float32)
        frequencies = torch.exp(-math.log(1000) * torch.arange(8) / 8)
        angle = step[None, :, None] * frequencies
        phase = step[None, :] / lengths[:, None].clamp_min(1)
        position = torch.cat((angle.sin().expand(len(lengths), -1, -1),
                              angle.cos().expand(len(lengths), -1, -1), phase.unsqueeze(-1)), dim=-1)
        query = self.query(torch.cat((pooled[:, None, :].expand(-1, width, -1), position), dim=-1))
        scores = (query @ self.key(context).transpose(1, 2)) * self.scale
        scores = scores.masked_fill(~mask[:, None, :], -10000)
        log_attention = scores.log_softmax(dim=-1)
        log_lexical = lexical.log_softmax(dim=-1)
        distribution = torch.logsumexp(log_attention.unsqueeze(-1) + log_lexical[:, None], dim=2)
        return scores, distribution

    def loss(self, source, gold, alignment, length, alignment_weight):
        encoded = self.encode(source)
        scores, distribution = self.attend(encoded, length)
        gold = gold[:, :distribution.shape[1]]
        alignment = alignment[:, :gold.shape[1]]
        result = F.nll_loss(distribution.transpose(1, 2), gold)
        result = result + 0.5 * F.smooth_l1_loss(encoded[-1], length.float().log())
        known = alignment >= 0
        if alignment_weight and known.any():
            lexical = encoded[3][torch.arange(len(source))[:, None], alignment.clamp_min(0)]
            result = result + alignment_weight * (F.cross_entropy(scores[known], alignment[known])
                                                   + F.cross_entropy(lexical[known], gold[known]))
        return result


def decode_actions(ids, names):
    return tuple(names[i] for i in ids)


@torch.no_grad()
def predict(model, rows, word_ids, action_names, compiler, batch_size):
    model.eval()
    output = []
    for start in range(0, len(rows), batch_size):
        block = rows[start:start + batch_size]
        commands = [x for x, _ in block]
        traces = [compiler.derive(x) for x in commands]
        src = encode_source(commands, word_ids)
        encoded = model.encode(src)
        free_length = encoded[-1].exp().round().long().clamp(1, model.max_length)
        lengths = torch.tensor([len(t.trace) if t else int(free_length[i]) for i, t in enumerate(traces)])
        _, free = model.attend(encoded, free_length)
        _, given_length = model.attend(encoded, lengths)
        free_actions = free.argmax(dim=-1).tolist()
        given_actions = given_length.argmax(dim=-1).tolist()
        lexical = encoded[3].argmax(dim=-1).tolist()
        for i, (command, gold) in enumerate(block):
            trace = traces[i]
            compiled = decode_actions([lexical[i][j] for j in trace.trace], action_names) if trace else None
            output.append({
                "command": command,
                "gold": gold,
                "compiled": compiled,
                "given_length": decode_actions(given_actions[i][:int(lengths[i])], action_names),
                "free": decode_actions(free_actions[i][:int(free_length[i])], action_names),
                "trace": trace.trace if trace else None,
                "steps": trace.steps if trace else None,
            })
    return output


def measures(output):
    n = len(output)
    return {mode: {"correct": sum(o[mode] == o["gold"] for o in output),
                   "rows": n,
                   "exact_match": sum(o[mode] == o["gold"] for o in output) / n,
                   "length_correct": sum(o[mode] is not None and len(o[mode]) == len(o["gold"])
                                         for o in output)} for mode in MODES}


def checkpoint_score(record):
    return record["validation"]["free"]["exact_match"], -record["train_loss"]


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def train(args):
    if args.width % 2:
        raise ValueError("An even width is required for the bidirectional encoder")
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    original_rows = read_pairs(args.train)
    if args.dev:
        train_rows, validation = original_rows, read_pairs(args.dev)
        if {x for x, _ in train_rows} & {x for x, _ in validation}:
            raise ValueError("The external validation set overlaps training commands")
    else:
        train_rows, validation = validation_split(original_rows)
    words = sorted({w for x, _ in train_rows for w in x})
    actions = sorted({a for _, y in train_rows for a in y})
    if not actions or any(not y for _, y in train_rows):
        raise ValueError("The pointer model requires nonempty output sequences")
    word_ids = {word: i + 2 for i, word in enumerate(words)}
    action_ids = {action: i for i, action in enumerate(actions)}
    compiler = TraceLearner().fit(train_rows)
    supervision = compiler if args.alignment_weight else None
    batches = TrainingData(train_rows, word_ids, action_ids, supervision)
    model = PointerTransducer(len(words) + 2, len(actions), args.width, args.max_length)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=True)
    history = []
    checkpoint = {"words": words, "actions": actions, "width": args.width,
                  "max_length": args.max_length, "seed": args.seed, "train_sha256": sha256(args.train),
                  "dev_sha256": sha256(args.dev) if args.dev else None,
                  "alignment_weight": args.alignment_weight}
    best = (-1, float("-inf"))
    wall_start, cpu_start = perf_counter(), process_time()
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        model.train()
        running, n = 0.0, 0
        permutation = torch.randperm(len(train_rows), generator=generator)
        for ids in permutation.split(args.batch_size):
            source = batches.source[ids]
            result = model.loss(source, batches.actions[ids], batches.alignments[ids],
                                batches.lengths[ids], args.alignment_weight)
            optimizer.zero_grad(set_to_none=True)
            result.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running += float(result.detach()) * len(ids)
            n += len(ids)
        validation_output = predict(model, validation, word_ids, actions, compiler, args.batch_size)
        val = measures(validation_output)
        record = {"epoch": epoch, "train_loss": running / n, "validation": val,
                  "seconds": perf_counter() - started}
        history.append(record)
        score = checkpoint_score(record)
        if score > best:
            best = score
            checkpoint["selected_epoch"] = epoch
            torch.save({**checkpoint, "model": model.state_dict()}, args.output / "weights.pt")
        print(json.dumps(record), flush=True)
    metadata = {**checkpoint, "epochs": args.epochs, "width": args.width, "lr": args.lr,
                "batch_size": args.batch_size, "threads": args.threads,
                "parameters": sum(p.numel() for p in model.parameters()),
                "train_rows": len(train_rows), "validation_rows": len(validation),
                "rows_with_alignment": batches.supervised_rows,
                "wall_seconds": perf_counter() - wall_start, "cpu_seconds": process_time() - cpu_start,
                "weights_sha256": sha256(args.output / "weights.pt"), "history": history}
    write_json(args.output / "training.json", metadata)


def evaluate(args):
    state = torch.load(args.checkpoint, weights_only=True)
    if sha256(args.train) != state["train_sha256"]:
        raise ValueError("The train file differs from the original training input")
    initial_train = read_pairs(args.train)
    if state["dev_sha256"] is None:
        initial_train, _ = validation_split(initial_train)
    test = read_pairs(args.test)
    if {x for x, _ in initial_train} & {x for x, _ in test}:
        raise ValueError("Evaluation contains a training command")
    compiler = TraceLearner().fit(initial_train)
    actions = state["actions"]
    model = PointerTransducer(len(state["words"]) + 2, len(actions), state["width"], state["max_length"])
    model.load_state_dict(state["model"])
    word_ids = {word: i + 2 for i, word in enumerate(state["words"])}
    output = predict(model, test, word_ids, actions, compiler, args.batch_size)
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as file:
        for row in output:
            file.write(json.dumps(row) + "\n")
    result = {"metrics": measures(output), "test_sha256": sha256(args.test),
              "checkpoint_sha256": sha256(args.checkpoint), "selected_epoch": state["selected_epoch"]}
    write_json(args.output / "metrics.json", result)
    print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--dev", type=Path)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--width", type=int, default=64)
    fit.add_argument("--epochs", type=int, default=12)
    fit.add_argument("--lr", type=float, default=0.003)
    fit.add_argument("--max-length", type=int, default=64)
    fit.add_argument("--alignment-weight", type=float, default=0.7)
    fit.set_defaults(run=train)
    score = sub.add_parser("evaluate")
    score.add_argument("--checkpoint", type=Path, required=True)
    score.add_argument("--test", type=Path, required=True)
    score.set_defaults(run=evaluate)
    for subparser in (fit, score):
        subparser.add_argument("--train", type=Path, required=True)
        subparser.add_argument("--output", type=Path, required=True)
        subparser.add_argument("--batch-size", type=int, default=128)
        subparser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.run(args)


if __name__ == "__main__":
    main()
