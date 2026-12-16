"""Tests for the synthetic dataset used to try the pipeline without the real data"""

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from make_synthetic_data import write_synthetic_data
from src.cross_validation import LABELS, true_labels


class SyntheticDataTest(unittest.TestCase):
    """Check that the synthetic files go through the real preparation code"""

    @classmethod
    def setUpClass(cls):
        """Write and prepare a small synthetic dataset once for all tests"""
        cls.directory = tempfile.TemporaryDirectory()
        cls.prepared = write_synthetic_data(Path(cls.directory.name), documents=300)
        cls.claims = pd.read_parquet(cls.prepared / "with_claims.parquet")
        cls.folds = pd.read_parquet(cls.prepared / "folds.parquet")

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_prepared_files_match_the_real_layout(self):
        """Check the prepared files, their columns and one row per document"""
        names = {path.name for path in self.prepared.iterdir()}
        self.assertEqual(names, {"baseline.parquet", "with_snippets.parquet",
                                 "with_claims.parquet", "folds.parquet"})
        self.assertEqual(len(self.claims), 300)
        self.assertTrue(self.claims["patent_id"].is_unique)
        self.assertIn("claims", self.claims.columns)

    def test_every_fold_has_every_category(self):
        """Check that stratified folds keep each category in each outer fold"""
        truth = true_labels(self.claims)
        folds = self.claims[["patent_id"]].merge(self.folds, on="patent_id")["outer_fold"]
        counts = truth.groupby(folds.to_numpy()).sum()
        self.assertEqual(sorted(counts.index), [1, 2, 3, 4, 5])
        self.assertTrue((counts[list(LABELS)] > 0).all().all())

    def test_ai_documents_get_claim_snippets(self):
        """Check that the AI vocabulary finds snippets in the AI claims"""
        labeled = self.claims["status"].eq("labeled")
        self.assertTrue(self.claims.loc[labeled, "claims"].ne("").all())
        self.assertTrue(self.claims.loc[self.claims["status"].eq("no_ai_in_text"), "claims"].eq("").all())


if __name__ == "__main__":
    unittest.main()
