import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import cross_validation as cv


class CrossValidationTest(unittest.TestCase):
    def setUp(self):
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
        class Model:
            def predict_proba(self, indices):
                return pd.DataFrame(0.6, index=range(len(indices)), columns=cv.TARGETS)

        def features(train, held_out, use_fasttext):
            self.assertFalse(set(train.index) & set(held_out.index))
            return (train.index,), (held_out.index,)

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

if __name__ == "__main__":
    unittest.main()
