"""Tests for hierarchical patent classification"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy import sparse

from src.model import HierarchicalPatentClassifier, ROLES


class HierarchicalPatentClassifierTest(unittest.TestCase):
    """Check role fitting and hierarchical predictions"""
    def test_prediction_gates_roles_and_assigns_context(self):
        """Check that AI status gates roles and determines the context fallback"""
        scores = pd.DataFrame(
            {
                "ai_presence": [0.4, 0.5, 0.8],
                "core_method": [0.9, 0.1, 0.7],
                "enabler": [0.9, 0.2, 0.8],
                "embedded": [0.9, 0.3, 0.2],
                "tool": [0.9, 0.4, 0.3],
            }
        )
        model = HierarchicalPatentClassifier()
        with patch.object(model, "predict_proba", return_value=scores):
            predictions = model.predict(None)
            adjusted = model.predict(None, thresholds={"ai_presence": 0.9})

        expected = [
            [True, False, False, False, False, False],
            [False, False, False, False, False, True],
            [False, True, True, False, False, False],
        ]
        self.assertEqual(list(predictions), ["no_ai", *ROLES, "context_only"])
        self.assertEqual(predictions.to_numpy().tolist(), expected)
        self.assertTrue(adjusted["no_ai"].all())

    def test_fit_uses_only_labeled_rows_for_roles(self):
        """Check that role models fit only rows with positive AI status"""
        tfidf = sparse.eye(4, format="csr")
        labels = pd.DataFrame(
            {
                "status": ["labeled", "labeled", "not_ai", "no_ai_in_text"],
                **{role: [True, False, False, False] for role in ROLES},
            }
        )
        model = HierarchicalPatentClassifier(C={"tool": 2.0}, class_weight={"tool": "balanced"})
        with patch.object(model, "_fit_binary", wraps=model._fit_binary) as fit_binary:
            model.fit(tfidf, labels)

        self.assertEqual(fit_binary.call_args_list[0].args[1].shape, (4, 4))
        for call in fit_binary.call_args_list[1:]:
            self.assertEqual(call.args[1].shape, (2, 4))
            np.testing.assert_array_equal(call.args[2], [True, False])
        self.assertEqual(model.models_["tool"].C, 2.0)
        self.assertEqual(model.models_["tool"].class_weight, "balanced")
        self.assertEqual(model.predict_proba(tfidf).shape, (4, 5))


if __name__ == "__main__":
    unittest.main()
