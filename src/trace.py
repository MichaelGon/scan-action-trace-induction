"""Induce action alignments and reusable phrase rules from paired sequences."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
from itertools import combinations
from typing import Dict, Iterable, Optional, Tuple

from .data import Pair, Words, unique_pairs


Trace = Tuple[int, ...]
Shape = Tuple[Optional[str], ...]


@dataclass(frozen=True)
class Derivation:
    trace: Trace
    steps: Tuple[str, ...]


@dataclass
class Template:
    masks: Tuple[int, ...]
    support: int = 1
    conflict: bool = False

    def observe(self, masks):
        self.support += 1
        if len(masks) != len(self.masks):
            self.conflict = True
            return
        self.masks = tuple(a & b for a, b in zip(self.masks, masks))
        if any(mask == 0 for mask in self.masks):
            self.conflict = True


class TraceLearner:
    def __init__(self):
        self.lexicon: Dict[str, str] = {}
        self.templates: Dict[Shape, Template] = {}
        self.infix = {}
        self.repeats = {}
        self.silent = {}
        self.projected = 0
        self.fitted = False

    def shape(self, command: Words) -> Shape:
        return tuple(None if word in self.lexicon else word for word in command)

    @staticmethod
    def _anchor_lexicon(examples):
        common = {}
        for command, output in examples.items():
            symbols = set(output)
            for token in set(command):
                common[token] = common[token] & symbols if token in common else symbols.copy()
        candidate = {token: next(iter(values)) for token, values in common.items() if len(values) == 1}
        constraints = defaultdict(set)
        for command, output in examples.items():
            for symbol in set(output):
                available = frozenset(token for token in command if candidate.get(token) == symbol)
                if available:
                    constraints[symbol].add(available)

        # A modifier can always co-occur with one action in a biased split.
        # Keep the words that are needed to explain that action's occurrences.
        lexicon = {}
        for symbol, clauses in constraints.items():
            vocabulary = sorted(set.union(*(set(clause) for clause in clauses)))
            for n in range(1, len(vocabulary) + 1):
                covers = [set(group) for group in combinations(vocabulary, n)
                          if all(set(group) & clause for clause in clauses)]
                if covers:
                    for token in set.intersection(*covers):
                        lexicon[token] = symbol
                    break
        return lexicon

    def _record(self, shape, masks):
        if shape in self.templates:
            self.templates[shape].observe(masks)
        else:
            self.templates[shape] = Template(masks)

    def fit(self, examples: Iterable[Pair], project=True):
        self.__init__()
        rows = unique_pairs(examples)
        self.lexicon = self._anchor_lexicon(rows)
        for command, actions in rows.items():
            slots = defaultdict(int)
            for i, token in enumerate(command):
                if token in self.lexicon:
                    slots[self.lexicon[token]] |= 1 << i
            masks = tuple(slots[action] for action in actions)
            if not all(masks):
                continue
            self._record(self.shape(command), masks)
        if self.lexicon:
            self.templates.setdefault((None,), Template((1,), support=0))

        self.infix = self._infer_infix(rows)
        self.repeats = self._infer_repeats(rows)
        if project:
            initial = len(self.templates)
            self._project_clauses()
            self._divide_repetitions()
            self.projected = len(self.templates) - initial
        self.silent = self._infer_silent_slots()
        self.fitted = True
        return self

    def _template_trace(self, shape, words):
        record = self.templates.get(shape)
        if record is None or record.conflict:
            return None
        trace = []
        for mask in record.masks:
            spans = [i for i in range(len(shape)) if mask & (1 << i)]
            if len({self.lexicon.get(words[i]) for i in spans}) != 1:
                return None
            trace.append(spans[0])
        return tuple(trace)

    def _direct(self, words):
        return self._template_trace(self.shape(words), words)

    def render(self, command, trace):
        return tuple(self.lexicon[command[i]] for i in trace)

    def _infer_infix(self, rows):
        evidence = defaultdict(Counter)
        for command, gold in rows.items():
            for i, name in enumerate(command[1:-1], 1):
                if name in self.lexicon:
                    continue
                left, right = command[:i], command[i + 1:]
                a, b = self._direct(left), self._direct(right)
                if a is None or b is None:
                    continue
                u, v = self.render(left, a), self.render(right, b)
                if u != v:
                    evidence[name][(u + v == gold, v + u == gold)] += 1
        rules = {}
        for name, counts in evidence.items():
            for reverse in (False, True):
                matches = sum(n for flags, n in counts.items() if flags[reverse])
                rival = sum(n for flags, n in counts.items() if flags[not reverse])
                if matches >= 3 and matches == sum(counts.values()) and matches > rival:
                    rules[name] = (reverse, matches)
        return rules

    def _infer_repeats(self, rows):
        evidence = defaultdict(Counter)
        for command, gold in rows.items():
            if len(command) < 2 or any(token in self.infix for token in command):
                continue
            for prefix in (True, False):
                name = command[0] if prefix else command[-1]
                if name in self.lexicon:
                    continue
                inside = command[1:] if prefix else command[:-1]
                trace = self._direct(inside)
                if not trace:
                    continue
                actions = self.render(inside, trace)
                count, remainder = divmod(len(gold), len(actions))
                value = count if not remainder and count > 0 and actions * count == gold else 0
                evidence[(name, prefix)][value] += 1
        rules = {}
        for key, counts in evidence.items():
            if len(counts) != 1:
                continue
            count, support = next(iter(counts.items()))
            if count > 1 and support >= 3:
                rules[key] = (count, support)
        return rules

    def _project_clauses(self):
        for shape, template in list(self.templates.items()):
            sites = [(i, name) for i, name in enumerate(shape) if name in self.infix]
            if template.conflict or len(sites) != 1:
                continue
            i, name = sites[0]
            lower = (1 << i) - 1
            upper = ((1 << len(shape)) - 1) ^ ((1 << (i + 1)) - 1)
            if not i or i == len(shape) - 1:
                continue
            if any(mask & lower and mask & upper for mask in template.masks):
                continue
            left = tuple(mask for mask in template.masks if mask & lower)
            right = tuple(mask >> (i + 1) for mask in template.masks if mask & upper)
            reverse, _ = self.infix[name]
            right_global = tuple(mask << (i + 1) for mask in right)
            expected = right_global + left if reverse else left + right_global
            if left and right and template.masks == expected:
                self._record(shape[:i], left)
                self._record(shape[i + 1:], right)

    def _divide_repetitions(self):
        for shape, template in list(self.templates.items()):
            if template.conflict or len(shape) < 2 or any(x in self.infix for x in shape):
                continue
            for prefix in (True, False):
                edge = shape[0] if prefix else shape[-1]
                rule = self.repeats.get((edge, prefix))
                if rule is None:
                    continue
                count, _ = rule
                length, rest = divmod(len(template.masks), count)
                if rest or not length:
                    continue
                masks = list(template.masks[:length])
                for j, mask in enumerate(template.masks[length:]):
                    masks[j % length] &= mask
                if all(masks):
                    inside = shape[1:] if prefix else shape[:-1]
                    self._record(inside, tuple(mask >> int(prefix) for mask in masks))

    @staticmethod
    def _known_positions(template):
        if template is None or template.conflict:
            return None
        if any(mask & (mask - 1) for mask in template.masks):
            return None
        return tuple(mask.bit_length() - 1 for mask in template.masks)

    def _infer_silent_slots(self):
        evidence = defaultdict(Counter)
        for shape, template in self.templates.items():
            positions = self._known_positions(template)
            if positions is None or len(shape) > 4:
                continue
            for i, token in enumerate(shape):
                if token is None or token in self.infix:
                    continue
                donor = shape[:i] + (None,) + shape[i + 1:]
                source = self._known_positions(self.templates.get(donor))
                if source is not None and i in source:
                    evidence[token][tuple(j for j in source if j != i) == positions] += 1
        return {token: counts[True] for token, counts in evidence.items()
                if counts[True] >= 2 and not counts[False]}

    def derive(self, command: Words, compose=True, factor=True) -> Optional[Derivation]:
        if not self.fitted:
            raise RuntimeError("Fit the trace learner before predicting")

        @lru_cache(maxsize=None)
        def chart(words):
            if compose:
                for i, token in enumerate(words[1:-1], 1):
                    if token not in self.infix:
                        continue
                    a, b = chart(words[:i]), chart(words[i + 1:])
                    if a is not None and b is not None:
                        left, right = a.trace, tuple(j + i + 1 for j in b.trace)
                        reverse, _ = self.infix[token]
                        trace = right + left if reverse else left + right
                        return Derivation(trace, a.steps + b.steps + (f"infix:{token}",))

                if len(words) >= 2:
                    for prefix in (True, False):
                        token = words[0] if prefix else words[-1]
                        rule = self.repeats.get((token, prefix))
                        if rule is not None:
                            branch = chart(words[1:] if prefix else words[:-1])
                            if branch is not None:
                                trace = tuple(i + int(prefix) for i in branch.trace) * rule[0]
                                return Derivation(trace, branch.steps + (f"repeat:{token}",))

            direct = self._direct(words)
            if direct is not None:
                return Derivation(direct, ("template",))

            if factor:
                shape = self.shape(words)
                for i, token in enumerate(words):
                    if token not in self.silent:
                        continue
                    donor = shape[:i] + (None,) + shape[i + 1:]
                    source = self._known_positions(self.templates.get(donor))
                    if source is not None:
                        trace = tuple(j for j in source if j != i)
                        if trace:
                            return Derivation(trace, (f"erase:{token}",))
            return None

        return chart(command)

    def predict(self, command: Words, compose=True, factor=True) -> Optional[Words]:
        derivation = self.derive(command, compose=compose, factor=factor)
        return None if derivation is None else self.render(command, derivation.trace)

    def audit(self):
        return {
            "lexicon": self.lexicon,
            "template_count": len(self.templates),
            "new_projected_templates": self.projected,
            "conflicting_templates": sum(x.conflict for x in self.templates.values()),
            "infix": {word: {"reverse": reverse, "support": support}
                      for word, (reverse, support) in self.infix.items()},
            "repetition": [{"token": token, "prefix": prefix, "count": count, "support": support}
                           for (token, prefix), (count, support) in self.repeats.items()],
            "silent_slots": self.silent,
        }

    def state(self):
        return {**self.audit(), "templates": [
            {"shape": shape, "masks": entry.masks, "support": entry.support, "conflict": entry.conflict}
            for shape, entry in self.templates.items()
        ]}

    @classmethod
    def restore(cls, state):
        learner = cls()
        learner.lexicon = state["lexicon"]
        learner.infix = {word: (rule["reverse"], rule["support"]) for word, rule in state["infix"].items()}
        learner.repeats = {(rule["token"], rule["prefix"]): (rule["count"], rule["support"])
                           for rule in state["repetition"]}
        learner.silent = state["silent_slots"]
        learner.projected = state["new_projected_templates"]
        learner.templates = {tuple(row["shape"]): Template(tuple(row["masks"]), row["support"], row["conflict"])
                             for row in state["templates"]}
        learner.fitted = True
        return learner
