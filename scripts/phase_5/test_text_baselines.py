"""Check validation-only selection, sparse multiclass scoring and convergence handling."""
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning

SCRIPT = Path(__file__).with_name("train_text_baselines.py")
API = runpy.run_path(str(SCRIPT))
CONFIG = json.loads(SCRIPT.with_name("text_baseline_config.json").read_text(encoding="utf-8"))


class TextBaselineChecks(unittest.TestCase):
    def test_fixed_grid_has_unique_equal_family_budgets(self):
        specs = API["candidates"](CONFIG)
        self.assertEqual(len(specs), 18)
        self.assertEqual(len({s["id"] for s in specs}), 18)
        for family in CONFIG["families"]:
            self.assertEqual(sum(s["family"] == family for s in specs), 6)

    def test_selection_uses_validation_excludes_failed_and_ties_are_stable(self):
        rows = [{"id": str(c), "family": "LinearSVC", "parameters": {"C": c, "class_weight": None},
                 "status": "complete", "train": {"macro_f1": train}, "validation": {"macro_f1": val}}
                for c, train, val in [(10., 1., .7), (1., .9, .8), (.1, .85, .8)]]
        rows.append({**rows[0], "id": "failed", "status": "failed", "validation": {"macro_f1": 1.}})
        self.assertEqual(API["select_best"](rows, "LinearSVC")["parameters"]["C"], .1)
        self.assertEqual(API["select_best"](list(reversed(rows)), "LinearSVC")["id"], "0.1")
        nb = [{"id": str(alpha), "family": "ComplementNB", "parameters": {"alpha": alpha, "norm": False},
               "status": "complete", "validation": {"macro_f1": .8}} for alpha in (.1, 1., 10.)]
        self.assertEqual(API["select_best"](nb, "ComplementNB")["parameters"]["alpha"], 10.)

    def test_real_sparse_multiclass_models_agree_with_manual_linear_scores(self):
        x = sparse.csr_matrix(np.tile(np.eye(3), (6, 1)), dtype=np.float32)
        y = np.tile(np.arange(3), 6)
        for family in CONFIG["families"]:
            spec = next(s for s in API["candidates"](CONFIG) if s["family"] == family)
            model, attempts = API["fit_candidate"](spec, CONFIG, x, y)
            self.assertIsNotNone(model)
            self.assertTrue(attempts[-1]["converged"])
            coefficients = model.feature_log_prob_ if family == "ComplementNB" else model.coef_
            intercept = 0 if family == "ComplementNB" else model.intercept_
            manual = model.classes_[np.argmax(np.asarray(x @ coefficients.T) + intercept, axis=1)]
            np.testing.assert_array_equal(manual, model.predict(x))
            np.testing.assert_array_equal(model.predict(x), y)

    def test_convergence_retry_uses_only_training_and_preserves_warnings(self):
        x, y = sparse.eye(3, format="csr"), np.arange(3)
        received = []
        class MockEstimator:
            n_iter_ = np.array([1])
            def __init__(self, multiplier):
                self.multiplier = multiplier
            def fit(self, supplied_x, supplied_y):
                self_test.assertIs(supplied_x, x)
                self_test.assertIs(supplied_y, y)
                received.append(self.multiplier)
                if self.multiplier == 1:
                    warnings.warn("fixture not converged", ConvergenceWarning)
                return self
        self_test = self
        with patch.dict(API["fit_candidate"].__globals__, {"estimator": lambda spec, config, multiplier: MockEstimator(multiplier)}):
            model, attempts = API["fit_candidate"]({}, CONFIG, x, y)
        self.assertIsNotNone(model)
        self.assertEqual(received, [1, 5])
        self.assertFalse(attempts[0]["converged"])
        self.assertTrue(attempts[1]["converged"])
        self.assertEqual(attempts[0]["warnings"][0]["category"], "ConvergenceWarning")

    def test_unresolved_convergence_is_excluded(self):
        class MockEstimator:
            def fit(self, x, y):
                warnings.warn("fixture always unconverged", ConvergenceWarning)
        with patch.dict(API["fit_candidate"].__globals__, {"estimator": lambda *args: MockEstimator()}):
            model, attempts = API["fit_candidate"]({}, CONFIG, sparse.eye(3, format="csr"), np.arange(3))
        self.assertIsNone(model)
        self.assertEqual(len(attempts), 2)
        self.assertTrue(all(not a["converged"] for a in attempts))


if __name__ == "__main__":
    unittest.main()
