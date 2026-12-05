"""TF-IDF features for patent dataframes with title, abstract and optional claims columns"""

from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


TFIDF_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{1,}\b"
# Word unigrams and bigrams, so phrases such as "neural network" get their own column
WORDS = {
    "ngram_range": (1, 2),
    "min_df": 3,
    "sublinear_tf": True,
    "stop_words": "english",
    "token_pattern": TFIDF_PATTERN,
}
# Character 3 to 5 grams inside word boundaries catch spelling variants and rare terms
CHARS = {
    "analyzer": "char_wb",
    "ngram_range": (3, 5),
    "min_df": 5,
    "max_features": 30000,
    "sublinear_tf": True,
}
# One or more vectorizers per field. Claims are used only when the input has them
TFIDF_FIELDS = {
    "title": [{**WORDS, "max_features": 5000}],
    "abstract": [{**WORDS, "max_features": 30000}, CHARS],
    "claims": [{**WORDS, "max_features": 30000}, CHARS],
}
OPTIONAL_FIELDS = {"claims"}
SEED = 42


class Phase1FeatureExtractor(BaseEstimator):
    """Fit a fresh extractor on each training fold and reuse it for validation"""

    def fit(self, frame):
        """Learn the TF-IDF vocabularies of every field present in frame"""
        missing = set(TFIDF_FIELDS) - OPTIONAL_FIELDS - set(frame.columns)
        if missing:
            raise ValueError(f"Missing text columns: {sorted(missing)}")
        self.vectorizers_ = [
            (field, TfidfVectorizer(**params).fit(frame[field].fillna("")))
            for field, settings in TFIDF_FIELDS.items()
            if field in frame.columns
            for params in settings
        ]
        return self

    def transform(self, frame):
        """Return a CSR TF-IDF matrix in input row order, fields in TFIDF_FIELDS order"""
        check_is_fitted(self, attributes="vectorizers_")
        blocks = []
        for field, vectorizer in self.vectorizers_:
            texts = frame[field].fillna("")
            if len(texts):
                blocks.append(vectorizer.transform(texts))
            else:
                blocks.append(sparse.csr_matrix((0, len(vectorizer.vocabulary_))))
        return sparse.hstack(blocks, format="csr")
