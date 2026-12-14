"""Induce a string transducer from input/output pairs using only the supplied rows."""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from typing import Union

Tokens = tuple[str, ...]
Row = tuple[Tokens, Tokens]
Pattern = tuple[Union[str, int], ...]
Example = tuple[tuple[Tokens, ...], Tokens]


@dataclass(frozen=True)
class Rule:
    """An integer stands for a span on the source and its output on the target."""

    source: Pattern
    target: Pattern
    support: int

    @property
    def arity(self) -> int:
        return sum(isinstance(part, int) for part in self.source)


def _instantiate(template: Pattern, outputs: tuple[Tokens, ...]) -> Tokens:
    return tuple(
        token
        for part in template
        for token in (outputs[part] if isinstance(part, int) else (part,))
    )


def _collect_examples(rows: dict[Tokens, Tokens]) -> dict[Pattern, dict[int, list[Example]]]:
    groups: dict[Pattern, dict[int, list[Example]]] = defaultdict(lambda: defaultdict(list))
    for command, output in rows.items():
        spans = []
        for start in range(len(command)):
            for end in range(start + 1, len(command) + 1):
                if end - start == len(command):
                    continue
                child = rows.get(command[start:end])
                if child is None:
                    continue
                source = command[:start] + (0,) + command[end:]
                groups[source][end - start].append(((child,), output))
                spans.append((start, end, child))

        for (start, end, left), (next_start, next_end, right) in combinations(spans, 2):
            if end < next_start:
                # Leave a literal separator to anchor the two disjoint spans.
                separator = command[end:next_start]
                source = command[:start] + (0,) + separator + (1,) + command[next_end:]
                groups[source][0].append(((left, right), output))
    return groups


def _align(examples: list[Example], arity: int) -> Pattern | None:
    """Find one sequence of literal or slot emissions shared by the examples."""
    targets = tuple(target for _, target in examples)
    ends = tuple(map(len, targets))
    slot_values = [tuple(children[slot] for children, _ in examples) for slot in range(arity)]

    @cache
    def search(positions: tuple[int, ...], unused: int) -> Pattern | None:
        if positions == ends:
            return None if unused else ()

        for slot, values in enumerate(slot_values):
            if not any(values):
                continue
            advances = tuple(pos + len(value) for pos, value in zip(positions, values))
            if all(
                target[pos:end] == value
                for target, pos, end, value in zip(targets, positions, advances, values)
            ):
                suffix = search(advances, unused & ~(1 << slot))
                if suffix is not None:
                    return (slot,) + suffix

        if all(pos < end for pos, end in zip(positions, ends)):
            literal = targets[0][positions[0]]
            if all(target[pos] == literal for target, pos in zip(targets, positions)):
                suffix = search(tuple(pos + 1 for pos in positions), unused)
                if suffix is not None:
                    return (literal,) + suffix
        return None

    return search((0,) * len(examples), (1 << arity) - 1)


def _induce_rules(rows: dict[Tokens, Tokens]) -> list[Rule]:
    rules = []
    for source, strata in _collect_examples(rows).items():
        arity = 2 if 1 in source else 1
        examples = []
        for width in sorted(strata):
            examples.extend(strata[width])
            # A local operator on short children may also occur next to a
            # longer span that crosses one of its constituent boundaries.
            if len({example[0][0] for example in examples}) >= 2:
                break
        else:
            continue
        first = min(examples, key=lambda example: len(example[1]))
        witnesses = [first]
        for slot in range(arity):
            if any(example[0][slot] != first[0][slot] for example in witnesses):
                continue
            contrast = next((example for example in examples if example[0][slot] != first[0][slot]), None)
            if contrast is None:
                break
            witnesses.append(contrast)
        else:
            while (target := _align(witnesses, arity)) is not None:
                counterexample = next(
                    (example for example in examples if _instantiate(target, example[0]) != example[1]),
                    None,
                )
                if counterexample is None:
                    rules.append(Rule(source, target, len(examples)))
                    break
                witnesses.append(counterexample)
    return rules


def _anchors(rule: Rule) -> tuple[Tokens, ...]:
    pieces: list[list[str]] = [[]]
    for part in rule.source:
        if isinstance(part, str):
            pieces[-1].append(part)
        else:
            pieces.append([])
    return tuple(tuple(piece) for piece in pieces)


@dataclass(frozen=True)
class _Production:
    rule: Rule
    anchors: tuple[Tokens, ...]

    def bindings(self, command: Tokens) -> Iterator[tuple[Tokens, ...]]:
        prefix, *rest, suffix = self.anchors
        start = len(prefix)
        end = len(command) - len(suffix)
        if command[:start] != prefix or command[end:] != suffix:
            return
        if not rest:
            if start < end:
                yield (command[start:end],)
            return
        separator = rest[0]
        for split in range(start + 1, end - len(separator)):
            right = split + len(separator)
            if command[split:right] == separator:
                yield command[start:split], command[right:end]


def _recover_fragments(rows: dict[Tokens, Tokens], rules: Iterable[Rule]) -> dict[Tokens, Tokens]:
    """Invert learned concatenations where one child is already grounded."""
    candidates = [
        _Production(rule, _anchors(rule)) for rule in rules
        if rule.source[0] == 0 and rule.source[-1] == 1 and rule.target in ((0, 1), (1, 0))
    ]
    evidence: dict[Tokens, Counter[Tokens]] = defaultdict(Counter)
    for command, output in rows.items():
        proposals = set()
        for production in candidates:
            for binding in production.bindings(command):
                first, second = (binding[slot] for slot in production.rule.target)
                prefix, suffix = rows.get(first), rows.get(second)
                if prefix is not None and suffix is None and output[:len(prefix)] == prefix:
                    proposals.add((second, output[len(prefix):]))
                if prefix is None and suffix is not None and output[len(output) - len(suffix):] == suffix:
                    proposals.add((first, output[:len(output) - len(suffix)]))
        for phrase, target in proposals:
            evidence[phrase][target] += 1

    return {
        phrase: target
        for phrase, votes in evidence.items()
        if len(votes) == 1
        for target, support in votes.items()
        if support >= 2
    }


@dataclass(frozen=True)
class _Derivation:
    output: Tokens
    rule: Rule | None = None
    children: tuple[_Derivation, ...] = ()
    projected: bool = False


class _Decoder:
    def __init__(self, rules: Iterable[Rule], word_counts: Counter[str]):
        self.index: dict[str, list[int]] = defaultdict(list)
        self.productions: list[_Production] = []
        ordered = sorted(rules, key=lambda rule: (
            not rule.support,
            -rule.arity,
            len(rule.source) - rule.arity,
            -rule.support,
            repr(rule.source),
            repr(rule.target),
        ))
        for rule in ordered:
            anchors = _anchors(rule)
            anchor = min((token for piece in anchors for token in piece), key=word_counts.__getitem__)
            self.index[anchor].append(len(self.productions))
            self.productions.append(_Production(rule, anchors))

    def derive(self, command: Tokens, chart: dict[Tokens, _Derivation | None]) -> _Derivation | None:
        candidates = sorted({index for word in command for index in self.index.get(word, ())})
        fallback = None
        for index in candidates:
            production = self.productions[index]
            if len(production.rule.source) > len(command):
                continue
            for binding in production.bindings(command):
                children = tuple(chart[span] for span in binding)
                if None in children:
                    continue
                derivations = tuple(child for child in children if child is not None)
                outputs = tuple(child.output for child in derivations)
                projected = not production.rule.support or any(child.projected for child in derivations)
                result = _Derivation(
                    _instantiate(production.rule.target, outputs), production.rule, derivations, projected
                )
                if not projected:
                    return result
                if fallback is None:
                    fallback = result
        return fallback

    def fill(
        self,
        command: Tokens,
        facts: dict[Tokens, Tokens],
        chart: dict[Tokens, _Derivation | None],
        fallback_facts: dict[Tokens, Tokens] | None = None,
    ) -> None:
        for size in range(1, len(command) + 1):
            for start in range(len(command) - size + 1):
                span = command[start:start + size]
                if span in chart:
                    continue
                derivation = _Derivation(facts[span]) if span in facts else self.derive(span, chart)
                if derivation is None and fallback_facts is not None and span in fallback_facts:
                    derivation = _Derivation(fallback_facts[span], projected=True)
                chart[span] = derivation


def _fit_derivations(
    rows: dict[Tokens, Tokens], rules: Iterable[Rule], word_counts: Counter[str]
) -> tuple[dict[Tokens, Tokens], set[Rule]]:
    """Keep successful derivations and the residual phrases that require a fact."""
    decoder = _Decoder(rules, word_counts)
    chart: dict[Tokens, _Derivation | None] = {}
    facts: dict[Tokens, Tokens] = {}
    used: set[Rule] = set()

    def mark(derivation: _Derivation) -> None:
        if derivation.rule is not None and derivation.rule not in used:
            used.add(derivation.rule)
        for child in derivation.children:
            mark(child)

    for command, output in rows.items():
        decoder.fill(command, facts, chart)
        derivation = chart[command]
        if derivation is not None and derivation.output == output:
            mark(derivation)
        else:
            facts[command] = output
            chart[command] = _Derivation(output)
    return facts, used


def _lexical_links(productions: Iterable[Rule]) -> dict[tuple[str, str], set[tuple[str, str]]]:
    """Agreeing substitutions on both sides identify contextual lexical values."""
    groups: dict[tuple[Pattern, int], list[tuple[str, Pattern]]] = defaultdict(list)
    for rule in productions:
        for pos, word in enumerate(rule.source):
            if isinstance(word, str):
                key = (rule.source[:pos] + (-1,) + rule.source[pos + 1:], len(rule.target))
                groups[key].append((word, rule.target))

    links: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for group in groups.values():
        for (word, target), (other_word, other_target) in combinations(group, 2):
            if word == other_word:
                continue
            differences = {(value, other) for value, other in zip(target, other_target) if value != other}
            if len(differences) != 1:
                continue
            value, other_value = differences.pop()
            if not isinstance(value, str) or not isinstance(other_value, str):
                continue
            if other_value in target or value in other_target:
                continue
            links[word, value].add((other_word, other_value))
            links[other_word, other_value].add((word, value))
    return links


def _project_lexical_rules(
    rules: set[Rule], facts: dict[Tokens, Tokens], rows: dict[Tokens, Tokens]
) -> tuple[set[Rule], dict[Tokens, Tokens]]:
    grounded = {Rule(command, target, 1) for command, target in facts.items()}
    bases = rules | grounded
    links = _lexical_links(bases)
    proposals: dict[Pattern, set[Pattern]] = defaultdict(set)
    occupied = {rule.source for rule in bases}
    for rule in bases:
        literals = {part for part in rule.target if isinstance(part, str)}
        for pos, word in enumerate(rule.source):
            if not isinstance(word, str):
                continue
            for value in literals:
                for other_word, other_value in links.get((word, value), ()):
                    other_parts = rule.source[:pos] + rule.source[pos + 1:]
                    if any((part, value) in links for part in other_parts):
                        continue
                    source = rule.source[:pos] + (other_word,) + rule.source[pos + 1:]
                    if source not in occupied:
                        target = tuple(other_value if part == value else part for part in rule.target)
                        proposals[source].add(target)

    projected_rules = set()
    projected_facts = {}
    for source, targets in proposals.items():
        if len(targets) != 1:
            continue
        target = next(iter(targets))
        if any(isinstance(part, int) for part in source):
            projected_rules.add(Rule(source, target, 0))
        elif source not in rows:
            projected_facts[source] = target
    return projected_rules, projected_facts


class InductionModel:
    """A deterministic, single-threaded learner with exact-match token outputs."""

    def __init__(self) -> None:
        self.rules: tuple[Rule, ...] = ()
        self.facts: dict[Tokens, Tokens] = {}
        self.projected_facts: dict[Tokens, Tokens] = {}
        self.recovered_fragments: dict[Tokens, Tokens] = {}
        self._decoder = _Decoder((), Counter())

    def fit(self, rows: Iterable[Row]) -> InductionModel:
        """Replace the model with rules and facts inferred from these pairs."""
        observed: dict[Tokens, Tokens] = {}
        for command, output in rows:
            if not command:
                raise ValueError("Training commands must be nonempty")
            previous = observed.setdefault(command, output)
            if previous != output:
                raise ValueError(f"Conflicting outputs for {command!r}")
        observed = dict(sorted(observed.items(), key=lambda row: (len(row[0]), row[0])))
        word_counts = Counter(word for command in observed for word in command)

        trained = _induce_rules(observed)
        self.recovered_fragments = _recover_fragments(observed, trained)
        grounded = observed | self.recovered_fragments
        if self.recovered_fragments:
            grounded = dict(sorted(grounded.items(), key=lambda row: (len(row[0]), row[0])))
            trained = _induce_rules(grounded)
        self.facts, used = _fit_derivations(grounded, trained, word_counts)
        projected, self.projected_facts = _project_lexical_rules(used, self.facts, grounded)
        self._decoder = _Decoder(used | projected, word_counts)
        self.rules = tuple(production.rule for production in self._decoder.productions)
        return self

    def predict(self, command: Tokens) -> Tokens | None:
        """Return the best complete derivation, or None if no derivation exists."""
        chart: dict[Tokens, _Derivation | None] = {}
        # Observed phrases are axioms. Projected facts are fallback hypotheses.
        self._decoder.fill(command, self.facts, chart, self.projected_facts)
        result = chart.get(command)
        return result.output if result is not None else None


def fit(rows: Iterable[Row]) -> InductionModel:
    """Fit a fresh model. The same training pairs reproduce it in any row order."""
    return InductionModel().fit(rows)
