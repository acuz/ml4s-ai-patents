"""Compare the feature choices made during the project on the same folds

Each setup goes through the same nested cross-validation as src.cross_validation:
same outer and inner folds, same grid of C, class weights and thresholds. Only
the feature extraction changes, from the first model (single-word TF-IDF with
fastText) to the final one. Run after python -m src.prepare_datasets:

    python compare_features.py --jobs 3

It writes the results to output/feature_comparison/ and the figure to
output/figures/feature_comparison.pdf. Saved results are reused when they cover
exactly the same documents, unless --force is given.
"""

import argparse
import re
from pathlib import Path
from zlib import crc32

import matplotlib
import matplotlib.ticker
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from src import cross_validation as cv
from src.features import SEED, TFIDF_FIELDS, WORDS

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import blended_transform_factory



# The first model: single words, small vocabularies, title and abstract only
SINGLE_WORDS = {
    "title": [{**WORDS, "ngram_range": (1, 1), "min_df": 5, "max_features": 2000}],
    "abstract": [{**WORDS, "ngram_range": (1, 1), "min_df": 10, "max_features": 4000}],
}
BIGRAMS = {
    "title": [{**WORDS, "max_features": 5000}],
    "abstract": [{**WORDS, "max_features": 40000}],
}
CLAIMS_FIELD = {
    "title": [{**WORDS, "max_features": 5000}],
    "abstract": [{**WORDS, "max_features": 30000}],
    "claims": [{**WORDS, "max_features": 30000}],
}
FINAL = TFIDF_FIELDS  # the settings of src/features.py

# name: (label, input file, TF-IDF settings or None, use fastText)
# Before the claims field existed, the claim snippets were appended to the abstract
SETUPS = {
    "fasttext": ("fastText only", "with_snippets", None, True),
    "tfidf_fasttext": ("TF-IDF words + fastText", "with_snippets", SINGLE_WORDS, True),
    "single_words": ("TF-IDF words (initial)", "with_snippets", SINGLE_WORDS, False),
    "bigrams": ("+ bigrams, larger vocab.", "with_snippets", BIGRAMS, False),
    "claims_field": ("+ separate claims field", "with_claims", CLAIMS_FIELD, False),
    "final": ("+ char. n-grams (final)", "with_claims", FINAL, False),
}

FASTTEXT_FIELDS = ("title", "abstract")
FASTTEXT_DIM = 100
TOKEN = re.compile(r"[a-zA-Z][a-zA-Z0-9-]+")


def _tokens(text):
    return TOKEN.findall(text.lower())


def _stable_hash(token):
    """Hash subwords the same way on every run and machine"""
    return crc32(token.encode("utf-8"))


def _mean_vectors(texts, vectors):
    """Average the word vectors of each document, zero when it has no words"""
    out = np.zeros((len(texts), FASTTEXT_DIM), dtype=np.float32)
    for row, text in enumerate(texts):
        tokens = _tokens(text)
        if tokens:
            out[row] = np.mean([vectors[token] for token in tokens], axis=0)
    return out


class SetupFeatures:
    """Fit TF-IDF and fastText on the training rows of one split"""

    def __init__(self, tfidf, fasttext):
        self.tfidf = tfidf
        self.fasttext = fasttext

    def fit(self, frame):
        if self.tfidf:
            self.vectorizers_ = [
                (field, TfidfVectorizer(**params).fit(frame[field].fillna("")))
                for field, settings in self.tfidf.items() for params in settings
            ]
        if self.fasttext:
            from gensim.models import FastText

            sentences = [tokens for field in FASTTEXT_FIELDS
                         for tokens in map(_tokens, frame[field].fillna("")) if tokens]
            self.model_ = FastText(
                sentences=sentences, vector_size=FASTTEXT_DIM, window=5, min_count=5,
                workers=1, epochs=5, seed=SEED, hashfxn=_stable_hash,
            )
            self.scaler_ = StandardScaler().fit(self._embeddings(frame))
        return self

    def _embeddings(self, frame):
        return np.hstack([_mean_vectors(frame[field].fillna(""), self.model_.wv)
                          for field in FASTTEXT_FIELDS])

    def transform(self, frame):
        blocks = []
        if self.tfidf:
            blocks.extend(vectorizer.transform(frame[field].fillna(""))
                          for field, vectorizer in self.vectorizers_)
        if self.fasttext:
            blocks.append(sparse.csr_matrix(self.scaler_.transform(self._embeddings(frame))))
        return sparse.hstack(blocks, format="csr")


def evaluate(name, data_dir, results_dir, force=False):
    """Run the nested cross-validation for one setup and save its predictions"""
    path = results_dir / f"{name}_oof.parquet"
    _, input_name, tfidf, fasttext = SETUPS[name]
    frame = pd.read_parquet(data_dir / f"{input_name}.parquet")
    if path.exists() and not force:
        saved = pd.read_parquet(path, columns=["patent_id"])["patent_id"]
        if set(saved) == set(frame["patent_id"]):
            return

    def fit_features(train, validation):
        features = SetupFeatures(tfidf, fasttext).fit(train)
        return features.transform(train), features.transform(validation)

    cv._fit_features = fit_features
    folds = pd.read_parquet(data_dir / "folds.parquet",
                            columns=["patent_id", "outer_fold", "abstract_group"])
    with threadpool_limits(limits=1):
        results = cv.cross_validate(frame, folds)
    results.to_parquet(path, index=False)
    print(f"{SETUPS[name][0]}: macro F1 {cv.category_metrics(results)['f1'].mean():.4f}", flush=True)


def summarize(results_dir):
    """Return pooled and per-fold macro F1 for every setup, in plotting order"""
    rows = []
    for name, (label, *_) in SETUPS.items():
        results = pd.read_parquet(results_dir / f"{name}_oof.parquet")
        folds = cv.fold_summary(results)
        per_fold = [
            cv.category_metrics(part)["f1"].mean()
            for _, part in results.groupby("outer_fold")
        ]
        rows.append({
            "setup": name, "label": label,
            "pooled_macro_f1": cv.category_metrics(results)["f1"].mean(),
            "mean_macro_f1": folds.loc["macro_f1", "f1_mean"],
            "sd_macro_f1": folds.loc["macro_f1", "f1_std"],
            **{f"fold_{fold}": score for fold, score in enumerate(per_fold, 1)},
        })
    return pd.DataFrame(rows)


def plot(summary, path):
    """Dot plot: one row per setup, hollow dots for folds and a filled dot pooled"""
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    colors = {"fasttext": "#e69f00", "tfidf_fasttext": "#e69f00", "final": "#0072b2"}
    fig, ax = plt.subplots(figsize=(3.5, 1.95), layout="constrained")
    y = np.arange(len(summary))
    fold_columns = [column for column in summary if column.startswith("fold_")]
    for row, entry in zip(y, summary.itertuples(index=False)):
        color = colors.get(entry.setup, "#56b4e9")
        folds = [getattr(entry, column) for column in fold_columns]
        ax.plot(folds, [row] * len(folds), linestyle="none", marker="o", markersize=3.5,
                markerfacecolor="none", markeredgecolor=color, markeredgewidth=0.8)
        ax.plot(entry.pooled_macro_f1, row, marker="o", markersize=5.5, color=color,
                markeredgecolor="white", markeredgewidth=0.8, zorder=3)
    labels = blended_transform_factory(ax.transAxes, ax.transData)
    for row, value in zip(y, summary["pooled_macro_f1"]):
        ax.text(1.03, row, f"{value:.3f}", transform=labels, va="center", ha="left")

    scores = summary[fold_columns].to_numpy()
    ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.05))
    ax.set(yticks=y, yticklabels=summary["label"],
           xlim=(scores.min() - 0.015, scores.max() + 0.015),
           xlabel="Macro F1", ylim=(len(summary) - 0.5, -0.5))
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="0.88", linewidth=0.5)
    ax.set_axisbelow(True)
    handles = [
        Line2D([], [], linestyle="none", marker="o", markersize=3.5, markerfacecolor="none",
               markeredgecolor="0.3", markeredgewidth=0.8, label="Outer fold"),
        Line2D([], [], linestyle="none", marker="o", markersize=5.5, color="0.3",
               label="Pooled"),
    ]
    ax.legend(handles=handles, loc="lower left", bbox_to_anchor=(0, 1), ncols=2,
              frameon=False, borderaxespad=0.2, handletextpad=0.3)
    fig.savefig(path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    """Evaluate every setup, save a summary table and draw the figure"""
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=Path("data/prepared"))
    parser.add_argument("--output-dir", type=Path, default=Path("output/feature_comparison"))
    parser.add_argument("--figure", type=Path,
                        default=Path("output/figures/feature_comparison.pdf"))
    parser.add_argument("--jobs", type=int, default=1, help="setups evaluated in parallel")
    parser.add_argument("--force", action="store_true", help="recompute saved results")
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.figure.parent.mkdir(parents=True, exist_ok=True)
    Parallel(n_jobs=args.jobs)(
        delayed(evaluate)(name, args.data_dir, args.output_dir, args.force) for name in SETUPS
    )
    summary = summarize(args.output_dir)
    summary.to_csv(args.output_dir / "summary.csv", index=False)
    plot(summary, args.figure)
    print(summary.drop(columns="setup").to_string(
        index=False, float_format=lambda value: f"{value:.3f}"))


if __name__ == "__main__":
    main()
