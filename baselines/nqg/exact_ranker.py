"""Fit anchored QCFG log probabilities and decode with exact source Viterbi."""

import math
from collections import Counter, defaultdict
from dataclasses import dataclass

from run_matched import check_non_deleting, qcfg_parser, qcfg_rule


NT = {qcfg_rule.NT_1: 0, qcfg_rule.NT_2: 1}
BACKOFF = 4
SCORE_SCALE = 1_000_000


@dataclass(frozen=True)
class Tree:
    value: int
    size: int
    order: tuple
    rule: int
    span: tuple
    children: tuple
    target: tuple = ()


def tree_key(tree):
    return -tree.value, tree.size, tree.order


def anchor(command, begin, end):
    return command[begin - 1] if begin else "<s>", command[end] if end < len(command) else "</s>"


def check_grammar(rules):
    check_non_deleting(rules)
    for rule in rules:
        slots = [token for token in rule.source if token in NT]
        if (not rule.source or (len(rule.source) == 1 and slots)
                or slots != list(NT)[:rule.arity]):
            raise ValueError(f"Expected a normalized QCFG with strictly shorter children: {rule}")


def chart(command, rules, score, gold=None, exhaustive=False):
    """Gold limits the training chart to attainable target substrings."""
    order = {rule: index for index, rule in enumerate(rules)}
    allowed = None if gold is None else {gold[i:j] for i in range(len(gold) + 1)
                                         for j in range(i, len(gold) + 1)}

    def populate(begin, end, rule, children):
        target = ()
        if allowed is not None:
            target = tuple(word for token in rule.target
                           for word in (children[NT[token]].target if token in NT else (token,)))
            if target not in allowed:
                return None
        index = order[rule]
        tree_order = (index, begin, end, tuple(child.order for child in children))
        return Tree(score(index, begin, end) + sum(child.value for child in children),
                    1 + sum(child.size for child in children), tree_order, index, (begin, end), tuple(children), target)

    def reduce(nodes):
        if allowed is None:
            return nodes if exhaustive or not nodes else [min(nodes, key=tree_key)]
        best = {}
        for node in nodes:
            if node is not None and (node.target not in best or tree_key(node) < tree_key(best[node.target])):
                best[node.target] = node
        return list(best.values())

    roots = qcfg_parser.parse(command, rules, populate, reduce)
    if allowed is not None:
        roots = [root for root in roots if root.target == gold]
    return roots


def render(tree, rules):
    return qcfg_rule.apply_target(rules[tree.rule], [render(child, rules) for child in tree.children])


class AnchoredRuleModel:
    def __init__(self, rules, counts, anchored_counts, gold_derivable):
        self.rules = rules
        self.counts = counts
        self.anchored_counts = anchored_counts
        self.gold_derivable = gold_derivable
        self.total = sum(counts.values())
        self.anchor_totals = {context: sum(histogram.values()) for context, histogram in anchored_counts.items()}
        self.weights = {}

    @classmethod
    def fit(cls, rules, examples):
        check_grammar(rules)
        histogram = Counter()
        anchors = defaultdict(Counter)
        derivable = 0
        for command, gold in examples:
            roots = chart(command, rules, lambda *_: 0, gold=gold)
            if not roots:
                continue
            derivable += 1
            stack = [roots[0]]
            while stack:
                node = stack.pop()
                histogram[node.rule] += 1
                anchors[anchor(command, *node.span)][node.rule] += 1
                stack.extend(node.children)
        return cls(rules, histogram, anchors, derivable)

    def weight(self, rule, context):
        key = rule, context
        if key not in self.weights:
            prior = (self.counts[rule] + 1) / (self.total + len(self.rules))
            anchored = self.anchored_counts.get(context, {}).get(rule, 0)
            probability = (anchored + BACKOFF * prior) / (self.anchor_totals.get(context, 0) + BACKOFF)
            self.weights[key] = round(SCORE_SCALE * math.log(probability))
        return self.weights[key]

    def decode(self, command):
        roots = chart(command, self.rules, lambda rule, i, j: self.weight(rule, anchor(command, i, j)))
        if not roots:
            return None, None
        return render(roots[0], self.rules), roots[0].value

    def record(self):
        contexts = sorted(self.anchored_counts)
        return dict(rules=[str(rule) for rule in self.rules], counts=dict(self.counts),
                    anchored_counts=[dict(context=context, counts=dict(self.anchored_counts[context]),
                                          integer_log_scores=[self.weight(index, context) for index in range(len(self.rules))])
                                     for context in contexts],
                    unseen_anchor_integer_log_scores=[self.weight(index, ("<unseen>", "<unseen>"))
                                                      for index in range(len(self.rules))],
                    gold_derivable_train_rows=self.gold_derivable, score_scale=SCORE_SCALE, backoff=BACKOFF)

    @classmethod
    def restore(cls, saved):
        if saved["backoff"] != BACKOFF or saved["score_scale"] != SCORE_SCALE:
            raise ValueError("Invalid anchored rule score settings")
        return cls([qcfg_rule.rule_from_string(rule) for rule in saved["rules"]],
                   Counter({int(key): value for key, value in saved["counts"].items()}),
                   {tuple(row["context"]): Counter({int(key): value for key, value in row["counts"].items()})
                    for row in saved["anchored_counts"]}, saved["gold_derivable_train_rows"])


def validate_exact():
    rules = [qcfg_rule.rule_from_string(rule) for rule in (
        "a ### x", "a ### y", "b ### z", "NT_1 b ### NT_1 NT_1 z", "a b ### x z",
        "NT_1 plus NT_2 ### NT_2 NT_1 NT_2", "a plus b ### z y z", "q ### x", "q ### y",
    )]
    check_grammar(rules)
    weights = (2, 4, 3, 5, 6, 1, 7, 4, 4)

    def score(rule, begin, end):
        return weights[rule] + int(rule == 1 and begin == 0 and end == 1)

    checks = []
    for command, expected in (
        (("a", "b"), [("x x z", 7), ("y y z", 10), ("x z", 6)]),
        (("a", "plus", "b"), [("z x z", 6), ("z y z", 9), ("z y z", 7)]),
        (("q",), [("x", 4), ("y", 4)]),
        (("b", "q"), []),
    ):
        exhaustive = chart(command, rules, score, exhaustive=True)
        assert sorted((render(tree, rules), tree.value) for tree in exhaustive) == sorted(expected)
        exact = chart(command, rules, score)
        assert exact == ([min(exhaustive, key=tree_key)] if exhaustive else [])
        if exact and len(command) == 1:
            assert render(exact[0], rules) == "x"
        checks.append(dict(command=command, enumerated_derivations=expected,
                           viterbi_output=render(exact[0], rules) if exact else None,
                           viterbi_score=exact[0].value if exact else None))
    training = [(('a', 'b'), ('x', 'x', 'z')), (('a', 'plus', 'b'), ('z', 'x', 'z'))]
    fitted = AnchoredRuleModel.fit(rules, training)
    assert fitted.gold_derivable == 2 and fitted.counts[0] == 2 and not fitted.counts[1]
    checks.append(dict(gold_constrained_training_rows=fitted.gold_derivable, selected_counts=dict(fitted.counts)))
    return checks
