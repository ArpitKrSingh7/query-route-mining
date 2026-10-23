"""Check conjunction semantics, training-only selection, unions and sparse scaling."""
from contextlib import closing
from itertools import combinations
from pathlib import Path
import runpy
import sqlite3
import tempfile
import unittest

import numpy as np
from scipy import sparse

SCRIPT = Path(__file__).with_name("prepare_mined_features.py")
API = runpy.run_path(str(SCRIPT))


class MinedFeatureChecks(unittest.TestCase):
    def test_binary_columns_match_horizontal_and_transform_never_adds_columns(self):
        conditions = [{"items": (1, 2)}, {"items": (2, 3)}, {"items": (3,)}]
        transactions = [(1, 2), (2, 3), (1, 2, 3), (4,)]
        masks = API["vertical"](transactions, 4)
        matrix = API["binary_matrix"](conditions, masks, 4)
        expected = [[int(set(c["items"]) <= set(t)) for c in conditions] for t in transactions]
        np.testing.assert_array_equal(matrix.toarray(), expected)
        validation = API["binary_matrix"](conditions, API["vertical"]([(4,), (1, 3)], 4), 2)
        self.assertEqual(validation.shape, (2, 3))
        np.testing.assert_array_equal(validation.toarray(), [[0, 0, 0], [0, 0, 1]])

    def test_union_collapses_antecedents_and_training_equivalence(self):
        masks = API["vertical"]([(1, 2), (1, 2), (3,)], 3)
        banks = ([{"items": (1, 2), "origins": ["fim"]}],
                 [{"items": (1,), "origins": ["raw_item"]}, {"items": (1, 2), "origins": ["arm"]}, {"items": (3,), "origins": ["raw_item"]}])
        union = API["union_conditions"](banks, masks)
        self.assertEqual([tuple(c["items"]) for c in union], [(1,), (3,)])
        self.assertEqual(set(union[0]["origins"]), {"raw_item", "fim", "arm"})
        self.assertEqual(union[0]["alternatives"], [[1, 2]])

    def test_normalization_preserves_text_and_zero_rows_without_negative_values(self):
        text = sparse.csr_matrix([[.6, .8], [1., 0.]], dtype=np.float32)
        auxiliary = sparse.csr_matrix([[1., 1., 0.], [0., 0., 0.]], dtype=np.float32)
        result = API["append_auxiliary"](text, auxiliary)
        np.testing.assert_array_equal(result[:, :2].toarray(), text.toarray())
        np.testing.assert_allclose(result[:, 2:].toarray(), [[2**-.5, 2**-.5, 0.], [0., 0., 0.]], rtol=1e-6)
        self.assertTrue(sparse.isspmatrix_csr(result))
        self.assertTrue(np.all(np.isfinite(result.data)) and np.all(result.data >= 0))

    def test_fim_selection_is_frequency_ranked_and_prunes_singleton_equivalence(self):
        transactions = [(1, 2, 4), (1, 2, 4), (1, 3), (1, 3), (2, 3), (2, 3), (1, 2)]
        vocabulary = {f"prompt:w1:word{i}": i for i in range(1, 5)}
        masks = API["vertical"](transactions, 4)
        scratch = SCRIPT.resolve().parents[2] / "artifacts/ablation-checks"
        scratch.mkdir(parents=True, exist_ok=True)
        config = {"feature_counts": [2], "minimum_training_count": 2, "minimum_training_groups": 2,
                  "maximum_training_fraction": .95, "antecedent_lengths": [2, 3]}
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            database = Path(temporary) / "patterns.sqlite"
            with closing(sqlite3.connect(database)) as conn:
                conn.execute("CREATE TABLE patterns(a,b,c,support)")
                for length in (2, 3):
                    for items in combinations(range(1, 5), length):
                        count = sum(set(items) <= set(t) for t in transactions)
                        if count >= 2:
                            padded = (*items, *([0] * (3 - length)))
                            conn.execute("INSERT INTO patterns VALUES(?,?,?,?)", (*padded, count))
                conn.commit()
            selected, audit = API["select_fim"](database, masks, list(range(7)), vocabulary, config)
        self.assertEqual([tuple(c["items"]) for c in selected], [(1, 2), (1, 3)])
        self.assertEqual(audit["selected"], 2)
        self.assertEqual([c["training_count"] for c in selected], [3, 2])


if __name__ == "__main__":
    unittest.main()
