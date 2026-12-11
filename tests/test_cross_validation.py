"""Tests for grouped cross-validation and its reported metrics"""

import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import cross_validation as cv


class CrossValidationTest(unittest.TestCase):
    """Check group isolation, held-out coverage and metric reporting"""
    def setUp(self):
        """Build labeled pairs of equivalent abstracts"""
        self.frame = pd.DataFrame(
            [
                {
                    "patent_id": f"{label}-{group}-{copy}",
                    "status": "not_ai" if label == "no_ai" else "labeled",
                    "abstract": (
                        f"{label}{group} device{group} system{group}"
                        if copy == 0 else f"{label}{group} DEVICE{group} SYSTEM{group}!"
                    ),
                    **{role: role == label for role in cv.ROLES},
                }
                for label in cv.LABELS
                for group in range(10)
                for copy in range(2)
            ]
        )

    def test_duplicate_and_near_duplicate_abstracts_stay_together(self):
        """Check that neither outer nor inner splits separate equivalent abstracts"""
        abstract = "A learning model selects a device based on a measured signal"
        examples = pd.Series([abstract, abstract.upper() + "!", abstract + " level"])
        groups = cv.abstract_groups(examples)
        self.assertTrue((groups == groups[0]).all())

        labels = cv.true_labels(self.frame)
        groups = cv.abstract_groups(self.frame["abstract"])
        np.testing.assert_array_equal(groups[::2], groups[1::2])
        for outer_train, outer_test in cv.grouped_splits(labels, groups, 5):
            self.assertFalse(set(groups[outer_train]) & set(groups[outer_test]))
            inner_groups = groups[outer_train]
            for train, valid in cv.grouped_splits(labels.iloc[outer_train], inner_groups, 3):
                self.assertFalse(set(inner_groups[train]) & set(inner_groups[valid]))
                self.assertFalse(set(inner_groups[valid]) & set(groups[outer_test]))

    def test_nested_predictions_cover_every_patent_once(self):
        """Check held-out coverage and fold alignment with stubbed training"""
        class Model:
            """Provide fixed scores for held-out rows"""
            def predict_proba(self, indices):
                """Return one score per target and input row"""
                return pd.DataFrame(0.6, index=range(len(indices)), columns=cv.TARGETS)

        def features(train, held_out):
            """Check split isolation and use row indices as placeholder features"""
            self.assertFalse(set(train.index) & set(held_out.index))
            return train.index, held_out.index

        assignments = self.frame[["patent_id"]].copy()
        groups = cv.abstract_groups(self.frame["abstract"])
        assignments["abstract_group"] = groups
        for fold, (_, test) in enumerate(cv.grouped_splits(cv.true_labels(self.frame), groups, 5), 1):
            assignments.loc[test, "outer_fold"] = fold

        with (
            patch.object(cv, "_fit_features", side_effect=features) as fit_features,
            patch.object(cv, "_fit_model", return_value=Model()),
        ):
            results = cv.cross_validate(self.frame, assignments.iloc[::-1])

        self.assertEqual(fit_features.call_count, 5 * (3 + 1))
        self.assertTrue(results["patent_id"].is_unique)
        self.assertEqual(results["patent_id"].tolist(), self.frame["patent_id"].tolist())
        np.testing.assert_array_equal(results["outer_fold"], assignments["outer_fold"])
        self.assertEqual(results.groupby("abstract_group")["outer_fold"].nunique().max(), 1)
        self.assertFalse(results.filter(regex=r"^(pred|prob|true)_").isna().any().any())

    def test_fold_summary_uses_unweighted_means_and_sample_deviations(self):
        """Check four perfect folds and a larger fold predicting only No AI"""
        results = pd.DataFrame([
            {
                "outer_fold": fold,
                **{f"true_{label}": label == actual for label in cv.LABELS},
                **{f"pred_{label}": label == predicted for label in cv.LABELS},
            }
            for fold in range(1, 6)
            for actual in cv.LABELS
            for predicted in ([actual] if fold < 5 else ["no_ai"] * 2)
        ])
        summary = cv.fold_summary(results)
        last_fold_scores = {
            "no_ai": (1 / 6, 1, 2 / 7),
            **{label: (0, 0, 0) for label in cv.LABELS if label != "no_ai"},
        }
        self.assertEqual(list(summary.index), [*cv.LABELS, "macro_f1"])
        for label, scores in last_fold_scores.items():
            for metric, score in zip(("precision", "recall", "f1"), scores):
                self.assertAlmostEqual(summary.loc[label, f"{metric}_mean"], (4 + score) / 5)
                self.assertAlmostEqual(summary.loc[label, f"{metric}_std"], (1 - score) / np.sqrt(5))
        macro = summary.loc["macro_f1"]
        self.assertAlmostEqual(macro["f1_mean"], (4 + 1 / 21) / 5)
        self.assertAlmostEqual(macro["f1_std"], (1 - 1 / 21) / np.sqrt(5))
        self.assertTrue(macro.drop(["f1_mean", "f1_std"]).isna().all())


if __name__ == "__main__":
    unittest.main()
