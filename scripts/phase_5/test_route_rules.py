"""Rule support, pruning, inference, sparse features and leakage-boundary checks."""
from collections import Counter
from contextlib import closing
from itertools import combinations
import json
from pathlib import Path
import random
import runpy
import sqlite3
import tempfile
import unittest

import numpy as np

SCRIPT = Path(__file__).with_name("build_route_rules.py")
API = runpy.run_path(str(SCRIPT))


class RouteRuleChecks(unittest.TestCase):
    def test_vertical_matches_exhaustive_horizontal_reference(self):
        rng = random.Random(728)
        for _ in range(12):
            transactions = [set(rng.sample(range(1, 8), rng.randrange(1, 8))) for _ in range(25)]
            labels = [rng.randrange(3) for _ in transactions]
            masks = API["vertical"](transactions, 7)
            class_masks = API["class_masks"](labels)
            for length in (1, 2, 3):
                for items in combinations(range(1, 8), length):
                    found = API["matches"](items, masks)
                    expected = [i for i, row in enumerate(transactions) if set(items) <= row]
                    self.assertEqual(list(API["positions"](found)), expected)
                    for label in range(3):
                        self.assertEqual((found & class_masks[label]).bit_count(), sum(labels[i] == label for i in expected))

    def test_subset_confidence_pruning_preserves_improving_interaction(self):
        # Item 1: 3/4 route 1; item 2: 2/3; together: 2/2.
        transactions = [(1, 2), (1, 2), (1,), (1,), (2,)]
        labels = [1, 1, 1, 0, 0]
        masks = API["vertical"](transactions, 3)
        targets = API["class_masks"](labels)
        def stats(items):
            mask = API["matches"](items, masks)
            return mask.bit_count(), [(mask & target).bit_count() for target in targets]
        self.assertFalse(API["dominated"]((1, 2), 2, 2, 1, masks, targets, stats))
        self.assertTrue(API["dominated"]((1, 2), 1, 2, 1, masks, targets, stats))

    def test_first_match_conflict_fallback_and_sparse_alignment(self):
        transactions = [(1, 2), (2,), (3,), (1,)]
        masks = API["vertical"](transactions, 3)
        rules = [{"items": (1,), "label": 1}, {"items": (2,), "label": 2}]
        prediction, first, conflicts = API["predict"](rules, masks, 4, 0)
        self.assertEqual(prediction.tolist(), [1, 2, 0, 1])
        self.assertEqual(first.tolist(), [0, 1, -1, 0])
        self.assertEqual(conflicts, 1)
        self.assertEqual(API["indicators"](rules, masks, 4).toarray().tolist(), [[1, 1], [0, 1], [0, 0], [1, 0]])

    def test_training_cover_removes_equivalent_and_inactive_rules(self):
        masks = API["vertical"]([(1, 2), (1, 2), (3,), (4,)], 4)
        targets = API["class_masks"]([1, 1, 2, 0])
        rules = [{"items": (item,), "label": label, "confidence": confidence, "joint": joint}
                 for item, label, confidence, joint in [(1, 1, 1., 2), (2, 1, 1., 2), (1, 2, .5, 1), (3, 2, 1., 1)]]
        selected, counts = API["ordered_cover"](rules, masks, targets, 4)
        self.assertEqual([r["items"] for r in selected], [(1,), (3,)])
        self.assertEqual(counts, {"equivalent_coverage_pruned": 1, "no_new_correct_row_pruned": 1})

    def test_logic_is_field_sensitive_and_context_bins_imply_presence(self):
        vocabulary = {"prompt:w1:using": 1, "prompt:w1:answer": 2, "prompt:w2:answer using": 3,
                      "user_context:w1:using": 4, "shape:context:present": 5, "shape:context:empty": 6,
                      "shape:context_words:0": 7, "shape:context_words:1-25": 8}
        implies = API["implied_items"](vocabulary)
        for items in [(1, 3), (4, 5), (6, 7), (5, 8)]:
            self.assertTrue(API["logically_redundant"](items, implies))
        self.assertFalse(API["logically_redundant"]((3, 4), implies))

    def test_joint_support_confidence_lift_and_group_floor(self):
        # Repeated rows from one group must not satisfy a two-group floor.
        transactions = [(1,)] * 4 + [(2,)] * 2
        train = {"labels": np.array([1, 1, 1, 0, 0, 0]), "masks": API["vertical"](transactions, 2),
                 "class_masks": API["class_masks"]([1, 1, 1, 0, 0, 0]),
                 "metadata": [{"development_group_id": group} for group in ["a", "a", "a", "b", "c", "d"]]}
        config = {"min_joint_counts": [2], "min_confidences": [.7], "min_lifts": [1.1], "min_correct_groups": [2]}
        scratch = SCRIPT.resolve().parents[2] / "artifacts/arm-checks"
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            folder = Path(temporary)
            with closing(sqlite3.connect(folder / "patterns.sqlite")) as conn:
                conn.execute("CREATE TABLE patterns(a,b,c,support)")
                conn.executemany("INSERT INTO patterns VALUES(?,?,?,?)", [(1, 0, 0, 4), (2, 0, 0, 2)])
                conn.commit()
            audit = API["generate_candidates"](folder / "patterns.sqlite", train, {"prompt:w1:one": 1, "prompt:w1:two": 2}, folder / "rules.sqlite", config)
            self.assertEqual(audit["insufficient_correct_groups"], 1)
            with closing(sqlite3.connect(folder / "rules.sqlite")) as conn:
                rule = conn.execute("SELECT label,n,joint,correct_groups,confidence,lift FROM rules").fetchone()
            self.assertEqual(rule, (0, 2, 2, 2, 1., 2.))
            # Mutating an unrelated held-out structure cannot enter generation:
            self.assertNotIn("validation", API["generate_candidates"].__code__.co_varnames)

    def test_empty_model_has_valid_indicators_and_fallback(self):
        masks = API["vertical"]([(1,), (1,)], 1)
        prediction, first, conflicts = API["predict"]([], masks, 2, 1)
        self.assertEqual(prediction.tolist(), [1, 1])
        self.assertEqual(first.tolist(), [-1, -1])
        self.assertEqual(API["indicators"]([], masks, 2).shape, (2, 0))
        self.assertEqual(conflicts, 0)


if __name__ == "__main__":
    unittest.main()
