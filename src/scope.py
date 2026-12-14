"""Infer association from short chains and apply it to longer chains."""

from collections import Counter

from .data import unique_pairs
from .sparse_trace import SparseTraceLearner
from .trace import Derivation


class ScopeLearner(SparseTraceLearner):
    def _infer_infix(self, rows):
        # Two one-word operands give evidence about order without involving scope.
        short = {x: y for x, y in rows.items() if len(x) == 3 and x[0] in self.lexicon and x[2] in self.lexicon}
        rules = super()._infer_infix(short)
        return rules if rules else super()._infer_infix(rows)

    def fit(self, examples, project=True):
        rows = unique_pairs(examples)
        super().fit(rows.items(), project=project)
        evidence = Counter()
        for words, gold in rows.items():
            if sum(token in self.infix for token in words) < 2:
                continue
            left = self._fold(words, "left")
            right = self._fold(words, "right")
            if left and right and self.render(words, left.trace) != self.render(words, right.trace):
                evidence["left"] += self.render(words, left.trace) == gold
                evidence["right"] += self.render(words, right.trace) == gold
        self.association = "left" if evidence["left"] > evidence["right"] else "right"
        self.scope_evidence = dict(evidence)
        return self

    def _fold(self, words, association):
        breaks = [i for i in range(1, len(words) - 1) if words[i] in self.infix]
        if not breaks:
            return super().derive(words)
        pivot = breaks[-1] if association == "left" else breaks[0]
        a = self._fold(words[:pivot], association)
        b = self._fold(words[pivot + 1:], association)
        if a is None or b is None:
            return None
        right = tuple(i + pivot + 1 for i in b.trace)
        reverse, _ = self.infix[words[pivot]]
        trace = right + a.trace if reverse else a.trace + right
        return Derivation(trace, a.steps + b.steps + (f"scope:{association}:{words[pivot]}",))

    def predict_with_scope(self, words, association=None):
        derivation = self._fold(words, association or self.association)
        return None if derivation is None else self.render(words, derivation.trace)
