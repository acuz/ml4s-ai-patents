"""Tests for patent text feature extraction"""

import unittest

import pandas as pd

from src.features import PatentFeatureExtractor


class PatentFeatureExtractorTest(unittest.TestCase):
    """Check field selection and training vocabulary reuse"""
    def setUp(self):
        """Build patent text with repeated terms for the TF-IDF cutoffs"""
        texts = [
            ("Neural network chip", "A neural network accelerator processes images", "training a neural network model"),
            ("Memory device", "A memory device stores data in cells", "a memory cell storing data"),
        ]
        self.frame = pd.DataFrame(texts * 6, columns=["title", "abstract", "claims"])

    def test_claims_add_their_own_columns(self):
        """Check that optional claims extend the feature matrix"""
        with_claims = PatentFeatureExtractor().fit(self.frame)
        without_claims = PatentFeatureExtractor().fit(self.frame.drop(columns="claims"))

        fields = [field for field, _ in with_claims.vectorizers_]
        self.assertEqual(fields, ["title", "abstract", "abstract", "claims", "claims"])
        self.assertNotIn("claims", [field for field, _ in without_claims.vectorizers_])
        self.assertGreater(
            with_claims.transform(self.frame).shape[1],
            without_claims.transform(self.frame).shape[1],
        )

    def test_bigrams_and_validation_rows_share_columns(self):
        """Check bigram extraction and consistent feature columns"""
        extractor = PatentFeatureExtractor().fit(self.frame)
        title_words = extractor.vectorizers_[0][1].vocabulary_
        self.assertIn("neural network", title_words)

        train = extractor.transform(self.frame)
        held_out = extractor.transform(self.frame.iloc[:3])
        empty = extractor.transform(self.frame.iloc[:0])
        self.assertEqual(held_out.shape, (3, train.shape[1]))
        self.assertEqual(empty.shape, (0, train.shape[1]))

    def test_missing_required_text_column_is_rejected(self):
        """Check that a missing abstract column raises an error"""
        with self.assertRaisesRegex(ValueError, "abstract"):
            PatentFeatureExtractor().fit(self.frame.drop(columns="abstract"))


if __name__ == "__main__":
    unittest.main()
