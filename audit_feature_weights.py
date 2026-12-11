"""Audit TF-IDF coefficients across the five saved folds"""

from pathlib import Path

import pandas as pd
from threadpoolctl import threadpool_limits

from src.cross_validation import _align_folds, _macro_f1, true_labels
from src.features import PatentFeatureExtractor
from src.model import TARGETS, HierarchicalPatentClassifier


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "prepared"
OUTPUT = ROOT / "output" / "feature_weights" / "top_feature_weights.csv"


def feature_weights(extractor, classifier):
    """Map each coefficient to its field, analyzer and n-gram"""
    features = pd.MultiIndex.from_tuples(
        [
            (field, vectorizer.analyzer, ngram)
            for field, vectorizer in extractor.vectorizers_
            for ngram in vectorizer.get_feature_names_out()
        ],
        names=["field", "analyzer", "ngram"],
    )
    return pd.DataFrame(
        {target: classifier.models_[target].coef_[0] for target in TARGETS},
        index=features,
    )


def top_weights(fold_weights):
    """Rank mean weights for features with a consistent sign across folds"""
    rows = []
    for target in TARGETS:
        # Missing features and zero weights fail both sign checks
        weights = pd.concat([fold[target] for fold in fold_weights], axis=1)
        for sign, mask in (
            ("positive", weights.gt(0).all(axis=1)),
            ("negative", weights.lt(0).all(axis=1)),
        ):
            means = weights.loc[mask].mean(axis=1)
            ranked = means.sort_index().sort_values(
                ascending=sign == "negative", kind="stable"
            ).head(20)
            for rank, ((field, analyzer, ngram), weight) in enumerate(ranked.items(), 1):
                rows.append((target, sign, rank, field, analyzer, ngram, weight))
    return pd.DataFrame(
        rows,
        columns=["classifier", "sign", "rank", "field", "analyzer", "ngram", "mean_weight"],
    )


def main():
    """Refit the saved folds and write the coefficient audit"""
    frame = pd.read_parquet(DATA / "with_claims.parquet").reset_index(drop=True)
    if "claims" not in frame:
        raise ValueError("Expected a claims column in with_claims.parquet")
    assignments = _align_folds(frame, pd.read_parquet(DATA / "folds.parquet"))
    thresholds = dict.fromkeys(TARGETS, 0.30)
    fold_weights = []
    predictions = []

    with threadpool_limits(limits=1):
        for fold in range(1, 6):
            held_out = assignments["outer_fold"].eq(fold)
            train, test = frame.loc[~held_out], frame.loc[held_out]
            extractor = PatentFeatureExtractor().fit(train)
            classifier = HierarchicalPatentClassifier(
                C=dict.fromkeys(TARGETS, 10.0),
                class_weight=dict.fromkeys(TARGETS, "balanced"),
            ).fit(extractor.transform(train), train)
            fold_weights.append(feature_weights(extractor, classifier))
            predicted = classifier.predict(extractor.transform(test), thresholds=thresholds)
            predictions.append(predicted.set_axis(test.index))

    pooled = pd.concat(predictions).reindex(frame.index)
    score = _macro_f1(true_labels(frame), pooled)
    print(f"Pooled macro F1 at 0.30: {score:.3f} (expected 0.696)")

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    top_weights(fold_weights).to_csv(OUTPUT, index=False)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
