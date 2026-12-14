"""Recover repeated subphrases when few of them occur as complete commands."""

from collections import Counter, defaultdict

from .trace import TraceLearner


class SparseTraceLearner(TraceLearner):
    def fit(self, examples, project=True):
        super().fit(examples, project=project)
        if project:
            initial = len(self.templates)
            self.repeats = {**self._infer_projected_repeats(), **self.repeats}
            self._divide_repetitions()
            self.projected += len(self.templates) - initial
            self.silent = self._infer_silent_slots()
        return self

    def _infer_projected_repeats(self):
        evidence = defaultdict(Counter)
        for shape, template in self.templates.items():
            if template.conflict or len(shape) < 2 or any(x in self.infix for x in shape):
                continue
            for prefix in (True, False):
                token = shape[0] if prefix else shape[-1]
                if token is None:
                    continue
                base_shape = shape[1:] if prefix else shape[:-1]
                base = self.templates.get(base_shape)
                if base is None or base.conflict or not base.masks:
                    continue
                count, remainder = divmod(len(template.masks), len(base.masks))
                expanded = tuple(mask << int(prefix) for mask in base.masks) * count
                same = not remainder and count > 0 and all(a & b for a, b in zip(expanded, template.masks))
                evidence[(token, prefix)][count if same else 0] += 1
        out = {}
        for key, counts in evidence.items():
            if len(counts) == 1:
                count, support = next(iter(counts.items()))
                if count > 1 and support >= 2:
                    out[key] = (count, support)
        return out


def _can_cut(trace, first_slots, second_slots):
    """Can two nonempty contiguous action spans come from these slot sets?"""
    prefix_limit = next((i for i, mask in enumerate(trace) if not mask & first_slots), len(trace))
    suffix_start = len(trace)
    while suffix_start and trace[suffix_start - 1] & second_slots:
        suffix_start -= 1
    return max(1, suffix_start) <= min(len(trace) - 1, prefix_limit)


class MaskedInfixTraceLearner(SparseTraceLearner):
    """Find an execution order even when neither clause has its own template yet."""

    def _infer_infix(self, rows):
        rules = super()._infer_infix(rows)
        boundary_words = {word for command in rows for word in (command[0], command[-1])}
        excluded = set(self.lexicon).union(boundary_words, rules)
        evidence = defaultdict(Counter)
        for command, output in rows.items():
            slots = defaultdict(int)
            for i, token in enumerate(command):
                if token in self.lexicon:
                    slots[self.lexicon[token]] |= 1 << i
            trace = tuple(slots[action] for action in output)
            if not all(trace):
                continue
            for i, token in enumerate(command[1:-1], 1):
                if token in excluded or command.count(token) != 1:
                    continue
                left = (1 << i) - 1
                right = (1 << len(command)) - (1 << (i + 1))
                if not any(mask & left for mask in trace) or not any(mask & right for mask in trace):
                    continue
                evidence[token][_can_cut(trace, left, right), _can_cut(trace, right, left)] += 1

        for token, counts in evidence.items():
            for reverse in (False, True):
                supports = sum(n for flags, n in counts.items() if flags[reverse] and not flags[not reverse])
                contradictions = sum(n for flags, n in counts.items() if not flags[reverse])
                if supports >= 3 and not contradictions:
                    rules[token] = reverse, supports
        return rules
