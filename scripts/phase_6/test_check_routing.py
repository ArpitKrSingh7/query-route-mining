import runpy
from pathlib import Path
import unittest

import numpy as np
from scipy import sparse

API = runpy.run_path(str(Path(__file__).with_name('check_routing.py')))


class RoutingChecks(unittest.TestCase):
    def test_absent_and_joint_conditions(self):
        text = sparse.csr_matrix([[1.], [1.], [1.]])
        result = API['append_conditions'](text, [{1, 2}, {1}, set()], [{'items': [1]}, {'items': [1, 2]}]).toarray()
        np.testing.assert_allclose(result, [[1, 2**-.5, 2**-.5], [1, 1, 0], [1, 0, 0]], rtol=1e-6)

    def test_consistently_wrong_is_not_correct(self):
        rows = [{'id': 'a', 'family_id': 'f', 'category': 'x', 'route': 'direct'},
                {'id': 'b', 'family_id': 'f', 'category': 'x', 'route': 'direct', 'compare_to': 'a', 'relation': 'same'},
                {'id': 'c', 'family_id': 'f', 'category': 'x', 'route': 'rag', 'compare_to': 'a', 'relation': 'change'}]
        summary = API['summarize'](rows, [1, 1, 2])
        self.assertEqual(summary['same']['expected_relation_observed'], 1)
        self.assertEqual(summary['same']['both_correct'], 0)
        self.assertEqual(summary['change']['both_correct'], 0)
        self.assertEqual(summary['complete_families'], 0)


if __name__ == '__main__':
    unittest.main()
