import json
import unittest

from src.data import read_pairs, split_file
from src.scope import ScopeLearner
from src.sparse_trace import MaskedInfixTraceLearner, SparseTraceLearner
from src.trace import TraceLearner
from scope_study import make_world


class ActionTraceTests(unittest.TestCase):
    def test_constant_modifier_is_not_a_lexical_anchor(self):
        rows = [(("lo",), ("L",)), (("go",), ("G",)),
                (("go", "ve", "lo"), ("L", "G", "L", "G"))]
        fitted = TraceLearner().fit(rows)
        self.assertEqual(fitted.lexicon, {"lo": "L", "go": "G"})

    def test_rejects_different_outputs_for_same_input(self):
        with self.assertRaises(ValueError):
            TraceLearner().fit([(("word",), ("A",)), (("word",), ("B",))])

    def test_serialized_model_preserves_extrapolation(self):
        train = read_pairs(split_file("mcd1", "train"))
        model = TraceLearner().fit(train)
        restored = TraceLearner.restore(json.loads(json.dumps(model.state())))
        validation = read_pairs(split_file("mcd1", "dev"))
        self.assertTrue(all(restored.predict(x) == y for x, y in validation))
        self.assertGreater(model.projected, 0)
        unprojected = TraceLearner().fit(train, project=False)
        self.assertTrue(any(unprojected.predict(x) != y for x, y in validation))

    def test_unlicensed_symbols_are_rejected(self):
        model = TraceLearner().fit([(("go",), ("G",))])
        self.assertIsNone(model.derive(("not-in-the-lexicon",)))

    def test_infix_masks_recover_a_clause_never_observed_alone(self):
        rows = [((word,), (word.upper(),)) for word in "abcpq"]
        for first, last in (("a", "b"), ("b", "c"), ("c", "a")):
            rows.append(((first, "loop", "p", "switch", last, "loop", "q"),
                         ("Q", last.upper(), "Q", last.upper(), "P", first.upper(), "P", first.upper())))
        query = ("a", "loop", "q")
        self.assertIsNone(SparseTraceLearner().fit(rows).predict(query))
        masked = MaskedInfixTraceLearner().fit(rows)
        self.assertEqual(masked.infix["switch"], (True, 3))
        self.assertEqual(masked.predict(query), ("Q", "A", "Q", "A"))

    def test_scope_is_induced_in_both_directions(self):
        for seed, side in ((801, "left"), (802, "right")):
            _, parts = make_world(seed, side)
            rows = dict(parts)
            model = ScopeLearner().fit(rows["train"].items())
            self.assertEqual(model.association, side)
            self.assertTrue(all(model.predict_with_scope(x) == y for x, y in rows["test"].items()))


if __name__ == "__main__":
    unittest.main()
