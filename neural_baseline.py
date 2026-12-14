"""Train a CPU Transformer on SCAN and evaluate a frozen checkpoint separately."""

import argparse
import copy
import csv
import hashlib
import json
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence


SPECIAL = ("<pad>", "<bos>", "<eos>", "<unk>")
PAD, BOS, EOS, UNK = range(len(SPECIAL))


@dataclass(frozen=True)
class Example:
    command: tuple[str, ...]
    actions: Optional[tuple[str, ...]]


def load_examples(path, require_actions=True):
    examples = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = " ".join(line.split())
        if not line:
            continue
        source, separator, target = line.partition(" OUT:")
        command = tuple(source[4:].split())
        actions = tuple(target.split()) if separator else None
        if (not source.startswith("IN: ") or not command or actions == ()
                or (require_actions and actions is None)):
            raise ValueError(f"{path}:{lineno}: expected IN: command with OUT: actions")
        if set(SPECIAL).intersection(command + (actions or ())):
            raise ValueError(f"{path}:{lineno}: the record contains a reserved token")
        examples.append(Example(command, actions))
    if not examples:
        raise ValueError(f"{path}: no examples")
    return examples


def train_holdout(examples, seed, fraction):
    counts = Counter(example.command for example in examples)
    if len(counts) < 2:
        raise ValueError("a train holdout needs at least two unique commands")
    # Keep upsampled SCAN primitives in the fit subset, preserving their weights.
    candidates = sorted(counts, key=" ".join)
    random.Random(seed).shuffle(candidates)
    count = max(1, int(fraction * len(counts)))
    singletons = [command for command in candidates if counts[command] == 1]
    selected = set(singletons[:count])
    if not selected:
        raise ValueError("automatic holdout needs singleton commands or an explicit --validation")
    return ([row for row in examples if row.command not in selected],
            [row for row in examples if row.command in selected])


def encoded_rows(examples, source_words, target_words):
    source_ids = {word: index for index, word in enumerate(source_words)}
    target_ids = {word: index for index, word in enumerate(target_words)}
    rows = []
    for row in examples:
        source = torch.tensor([source_ids.get(word, UNK) for word in row.command] + [EOS])
        target = None
        if row.actions is not None:
            target = torch.tensor([BOS] + [target_ids.get(word, UNK) for word in row.actions] + [EOS])
        rows.append((source, target))
    return rows


def training_batches(rows, size, rng):
    # Sort inside shuffled pools to trim target padding, then shuffle the batches.
    order = list(range(len(rows)))
    rng.shuffle(order)
    batches = []
    pool_size = size * 16
    for start in range(0, len(order), pool_size):
        pool = sorted(order[start:start + pool_size], key=lambda index: len(rows[index][1]))
        batches.extend(pool[i:i + size] for i in range(0, len(pool), size))
    rng.shuffle(batches)
    for indices in batches:
        source, target = zip(*(rows[index] for index in indices))
        yield pad_sequence(source, batch_first=True), pad_sequence(target, batch_first=True)


class Translator(nn.Module):
    def __init__(self, source_size, target_size, width, heads, encoder_layers, decoder_layers,
                 ff_width, dropout):
        super().__init__()
        self.source = nn.Embedding(source_size, width, padding_idx=PAD)
        self.target = nn.Embedding(target_size, width, padding_idx=PAD)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("frequencies", 10000 ** (-torch.arange(0, width, 2) / width),
                             persistent=False)
        layer = dict(d_model=width, nhead=heads, dim_feedforward=ff_width, dropout=dropout,
                     activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer), encoder_layers,
                                             norm=nn.LayerNorm(width), enable_nested_tensor=False)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer), decoder_layers,
                                             norm=nn.LayerNorm(width))
        self.output = nn.Linear(width, target_size)
        # Transformer stacks clone a prototype layer. Draw independent weights per layer.
        for weight in self.parameters():
            if weight.ndim > 1:
                nn.init.xavier_uniform_(weight)
        with torch.no_grad():
            for embedding in (self.source, self.target):
                nn.init.normal_(embedding.weight, std=width ** -0.5)
                embedding.weight[PAD].zero_()

    def embed(self, tokens, embedding):
        angles = torch.outer(torch.arange(tokens.size(1), device=tokens.device), self.frequencies)
        positions = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        return self.dropout(embedding(tokens) * embedding.embedding_dim ** 0.5 + positions)

    def encode(self, source):
        padding = source.eq(PAD)
        return self.encoder(self.embed(source, self.source), src_key_padding_mask=padding), padding

    def decode(self, target, memory, padding):
        length = target.size(1)
        causal = torch.ones((length, length), dtype=torch.bool, device=target.device).triu(diagonal=1)
        # A right-padded target's active positions cannot attend to the padding.
        return self.decoder(self.embed(target, self.target), memory, tgt_mask=causal,
                            memory_key_padding_mask=padding, tgt_is_causal=True)

    def forward(self, source, target):
        memory, padding = self.encode(source)
        return self.output(self.decode(target, memory, padding))

    @torch.inference_mode()
    def generate(self, source, max_actions):
        memory, padding = self.encode(source)
        tokens = source.new_full((len(source), max_actions + 2), BOS)
        active = torch.arange(len(source), device=source.device)
        for step in range(1, max_actions + 2):
            logits = self.output(self.decode(tokens[active, :step], memory, padding)[:, -1])
            logits[:, (PAD, BOS, UNK)] = -torch.inf
            chosen = logits.argmax(dim=-1)
            tokens[active, step] = chosen
            keep = chosen.ne(EOS)
            if not keep.all():
                active = active[keep]
                if not len(active):
                    break
                memory, padding = memory[keep], padding[keep]
        results = []
        for row in tokens[:, 1:step + 1].tolist():
            ended = EOS in row
            sequence = row[:row.index(EOS)] if ended else row[:max_actions]
            results.append((sequence, ended))
        return results


def loss_sum(model, source, target):
    logits = model(source, target[:, :-1])
    labels = target[:, 1:]
    loss = F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=PAD, reduction="sum")
    return loss, int(labels.ne(PAD).sum())


def evaluate(model, rows, examples, target_words, batch_size, max_actions, with_loss=False):
    model.eval()
    predictions = [None] * len(examples)
    total_loss, total_tokens = 0.0, 0
    order = sorted(range(len(rows)), key=lambda index: len(rows[index][0]))
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            source, targets = zip(*(rows[index] for index in indices))
            source = pad_sequence(source, batch_first=True)
            if with_loss:
                loss, token_count = loss_sum(model, source, pad_sequence(targets, batch_first=True))
                total_loss += loss.item()
                total_tokens += token_count
            for index, (ids, ended) in zip(indices, model.generate(source, max_actions)):
                example = examples[index]
                prediction = tuple(target_words[token] for token in ids)
                correct = None if example.actions is None else ended and prediction == example.actions
                predictions[index] = dict(command=" ".join(example.command), gold=example.actions,
                                          pred=prediction, eos=ended, correct=correct)
    labeled = sum(record["correct"] is not None for record in predictions)
    correct = sum(record["correct"] is True for record in predictions)
    return dict(rows=len(rows), labeled=labeled, correct=correct,
                accuracy=correct / labeled if labeled else None,
                loss=total_loss / total_tokens if total_tokens else None,
                truncated=sum(not row["eos"] for row in predictions)), predictions


def file_metadata(path):
    absolute = path.resolve()
    project = Path(__file__).resolve().parent
    name = absolute.relative_to(project) if absolute.is_relative_to(project) else absolute
    return dict(path=str(name), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def write_metrics(output, metrics, predictions):
    with (output / "predictions.jsonl").open("w", encoding="utf-8") as stream:
        for record in predictions:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")


def train(args):
    begin = time.perf_counter()
    fit = load_examples(args.train)
    validation_metadata = dict(mode="holdout", seed=args.holdout_seed, fraction=args.holdout_fraction)
    if args.validation is None:
        fit, validation = train_holdout(fit, args.holdout_seed, args.holdout_fraction)
    else:
        validation = load_examples(args.validation)
        if {row.command for row in fit}.intersection(row.command for row in validation):
            raise ValueError("training and validation files share commands")
        validation_metadata = dict(mode="file", **file_metadata(args.validation))

    source_words = list(SPECIAL) + sorted({word for row in fit for word in row.command})
    target_words = list(SPECIAL) + sorted({word for row in fit for word in row.actions})
    fit_rows = encoded_rows(fit, source_words, target_words)
    validation_rows = encoded_rows(validation, source_words, target_words)
    config = {name: getattr(args, name) for name in
              ("width", "heads", "encoder_layers", "decoder_layers", "ff_width", "dropout")}
    model = Translator(len(source_words), len(target_words), **config)
    parameters = sum(weight.numel() for weight in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.98))
    rng = random.Random(args.seed)
    steps = 0
    history = []
    best_key = (-1, float("-inf"))
    for epoch in range(1, args.epochs + 1):
        train_start = time.perf_counter()
        model.train()
        total_loss, total_tokens = 0.0, 0
        for source, target in training_batches(fit_rows, args.batch_size, rng):
            steps += 1
            if steps <= args.warmup_steps:
                optimizer.param_groups[0]["lr"] = args.lr * steps / args.warmup_steps
            optimizer.zero_grad(set_to_none=True)
            loss, count = loss_sum(model, source, target)
            (loss / count).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total_loss += loss.detach().item()
            total_tokens += count
        validation_start = time.perf_counter()
        score, predictions = evaluate(model, validation_rows, validation, target_words,
                                      args.eval_batch_size, args.max_actions, with_loss=True)
        history.append(dict(epoch=epoch, train_loss=total_loss / total_tokens,
                            validation_loss=score["loss"], validation_accuracy=score["accuracy"],
                            validation_truncated=score["truncated"],
                            train_seconds=validation_start - train_start,
                            validation_seconds=time.perf_counter() - validation_start,
                            elapsed_minutes=(time.perf_counter() - begin) / 60))
        print(json.dumps(history[-1]), flush=True)
        key = (score["correct"], -score["loss"])
        if key > best_key:
            best_key = key
            best_epoch, best_score, best_predictions = epoch, score, predictions
            best_state = copy.deepcopy(model.state_dict())

    checkpoint = dict(model=best_state, config=config, source_words=source_words,
                      target_words=target_words, seed=args.seed, epoch=best_epoch,
                      max_actions=args.max_actions)
    torch.save(checkpoint, args.output / "checkpoint.pt")
    with (args.output / "history.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    metrics = dict(best_epoch=best_epoch, validation=best_score, train_rows=len(fit),
                   train_input=file_metadata(args.train), validation_input=validation_metadata,
                   parameters=parameters, config=config, seed=args.seed, threads=args.threads,
                   epochs=args.epochs, steps=steps, lr=args.lr, warmup_steps=args.warmup_steps,
                   batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                   max_actions=args.max_actions, minutes=(time.perf_counter() - begin) / 60,
                   checkpoint=file_metadata(args.output / "checkpoint.pt"))
    write_metrics(args.output, metrics, best_predictions)


def test(args):
    begin = time.perf_counter()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    source_words, target_words = checkpoint["source_words"], checkpoint["target_words"]
    model = Translator(len(source_words), len(target_words), **checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    examples = load_examples(args.test, require_actions=False)
    rows = encoded_rows(examples, source_words, target_words)
    max_actions = checkpoint["max_actions"] if args.max_actions is None else args.max_actions
    score, predictions = evaluate(model, rows, examples, target_words, args.eval_batch_size,
                                  max_actions)
    metrics = dict(**score, seed=checkpoint["seed"], best_epoch=checkpoint["epoch"],
                   parameters=sum(weight.numel() for weight in model.parameters()),
                   minutes=(time.perf_counter() - begin) / 60, threads=args.threads,
                   max_actions=max_actions, eval_batch_size=args.eval_batch_size,
                   checkpoint=file_metadata(args.checkpoint), test_input=file_metadata(args.test))
    write_metrics(args.output, metrics, predictions)
    print(json.dumps(metrics), flush=True)


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    training = commands.add_parser("train", help="fit and select an epoch using train-derived validation")
    testing = commands.add_parser("eval", help="decode IN records from a saved checkpoint")
    for command in (training, testing):
        command.add_argument("--output", type=Path, required=True, help="directory for run artifacts")
        command.add_argument("--threads", type=int, choices=(1, 2), default=2)
        command.add_argument("--eval-batch-size", type=positive_int, default=128)
        command.add_argument("--max-actions", type=positive_int, help="maximum decoded action count")
    training.set_defaults(max_actions=64)
    training.add_argument("--train", type=Path, required=True)
    training.add_argument("--validation", type=Path, help="held-out training records in a separate file")
    training.add_argument("--holdout-seed", type=int, default=1729)
    training.add_argument("--holdout-fraction", type=float, default=0.1)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--width", type=positive_int, default=64)
    training.add_argument("--heads", type=positive_int, default=4)
    training.add_argument("--encoder-layers", type=positive_int, default=2)
    training.add_argument("--decoder-layers", type=positive_int, default=2)
    training.add_argument("--ff-width", type=positive_int, default=128)
    training.add_argument("--dropout", type=float, default=0.1)
    training.add_argument("--epochs", type=positive_int, default=20)
    training.add_argument("--batch-size", type=positive_int, default=128)
    training.add_argument("--lr", type=float, default=0.002)
    training.add_argument("--warmup-steps", type=int, default=100)
    testing.add_argument("--checkpoint", type=Path, required=True)
    testing.add_argument("--test", type=Path, required=True)
    args = parser.parse_args()
    if args.mode == "train":
        if args.width % 2 or args.width % args.heads:
            training.error("--width must be even and divisible by --heads")
        if not 0 < args.holdout_fraction < 1 or not 0 <= args.dropout < 1:
            training.error("--holdout-fraction must be in (0, 1) and --dropout in [0, 1)")
        if not 0 < args.lr < float("inf") or args.warmup_steps < 0:
            training.error("--lr must be finite and positive, and --warmup-steps non-negative")
    args.output.mkdir(parents=True, exist_ok=True)
    for name in ("checkpoint.pt", "history.csv", "metrics.json", "predictions.jsonl"):
        if (args.output / name).exists():
            parser.error(f"output already contains {name}: choose a new --output directory")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(args.seed if args.mode == "train" else 0)
    try:
        (train if args.mode == "train" else test)(args)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
