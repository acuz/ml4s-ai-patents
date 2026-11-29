"""Phase 1 text features for patent dataframes with title and abstract columns"""

import re
from zlib import crc32

import numpy as np
from gensim.models import FastText
from scipy import sparse
from sklearn.base import BaseEstimator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.utils.validation import check_is_fitted


TFIDF_FIELDS = {
    "title": {"max_features": 2000, "min_df": 5},
    "abstract": {"max_features": 4000, "min_df": 10},
}
TFIDF_PATTERN = r"(?u)\b[a-zA-Z][a-zA-Z0-9-]{1,}\b"
TOKEN_RX = re.compile(r"[a-zA-Z][a-zA-Z0-9-]+")
FT_DIM = 100
SEED = 42


def _tokenize(text):
    return TOKEN_RX.findall(text.lower())


def _stable_hash(token):
    return crc32(token.encode("utf-8"))


def _field_embeddings(texts, word_vectors):
    embeddings = np.zeros((len(texts), FT_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = _tokenize(text)
        if tokens:
            embeddings[row] = np.mean([word_vectors[token] for token in tokens], axis=0)
    return embeddings


class Phase1FeatureExtractor(BaseEstimator):
    """Fit a fresh extractor on each training fold and reuse it for validation"""

    def __init__(self, *, use_fasttext=True):
        self.use_fasttext = use_fasttext

    def fit(self, frame):
        """Learn field vocabularies and a shared fastText model from frame"""
        vectorizers = {}
        sentences = []
        for field, params in TFIDF_FIELDS.items():
            texts = frame[field].fillna("")
            vectorizer = TfidfVectorizer(
                **params,
                sublinear_tf=True,
                stop_words="english",
                token_pattern=TFIDF_PATTERN,
            )
            vectorizers[field] = vectorizer.fit(texts)
            if self.use_fasttext:
                sentences.extend(tokens for tokens in map(_tokenize, texts) if tokens)

        fasttext = FastText(
            sentences=sentences,
            vector_size=FT_DIM,
            window=5,
            min_count=5,
            workers=1,
            epochs=5,
            seed=SEED,
            hashfxn=_stable_hash,
        ) if self.use_fasttext else None
        self.vectorizers_ = vectorizers
        self.fasttext_ = fasttext
        return self

    def transform(self, frame):
        """Return (CSR TF-IDF, float32 embeddings) in input row order

        Title columns precede abstract columns. Embeddings are None in TF-IDF-only mode
        """
        check_is_fitted(self, attributes=("vectorizers_", "fasttext_"))
        sparse_blocks = []
        dense_blocks = []
        for field, vectorizer in self.vectorizers_.items():
            texts = frame[field].fillna("")
            if len(texts):
                sparse_blocks.append(vectorizer.transform(texts))
            else:
                sparse_blocks.append(sparse.csr_matrix((0, len(vectorizer.vocabulary_))))
            if self.fasttext_ is not None:
                dense_blocks.append(_field_embeddings(texts, self.fasttext_.wv))
        embeddings = np.hstack(dense_blocks) if dense_blocks else None
        return sparse.hstack(sparse_blocks, format="csr"), embeddings
