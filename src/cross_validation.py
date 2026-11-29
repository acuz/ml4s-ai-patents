"""Run grouped nested cross-validation with python -m src.cross_validation"""

import argparse
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .features import Phase1FeatureExtractor, SEED
from .model import HierarchicalPatentClassifier, ROLES, TARGETS


LABELS = ("no_ai", *ROLES, "context_only")
MODEL_GRID = tuple(product((0.1, 1.0, 10.0), (None, "balanced")))
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)


def abstract_groups(abstracts):
    """Group normalized duplicates and connected pairs with cosine >= 0.90"""
    normalized = abstracts.fillna("").str.lower().str.replace(
        r"[^\w]+", " ", regex=True
    ).str.strip()
    codes, unique = pd.factorize(normalized)
    parents = list(range(len(unique)))

    def root(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    if any(unique):
        counts = CountVectorizer(analyzer="char_wb", ngram_range=(4, 4)).fit_transform(
            unique
        )
        vectors = normalize(counts.astype(np.float32))
        for start in range(0, len(unique), 128):
            similarities = (vectors[start:start + 128] @ vectors.T).tocoo()
            matches = (similarities.data >= 0.90) & (
                similarities.row + start < similarities.col
            )
            rows = similarities.row[matches] + start
            for left, right in zip(rows, similarities.col[matches]):
                parents[root(right)] = root(left)
    return np.array([root(code) for code in codes])


def true_labels(frame):
    has_ai = frame["status"].eq("labeled")
    labels = frame[list(ROLES)].astype(bool).where(has_ai, False, axis=0)
    labels["no_ai"] = ~has_ai
    labels["context_only"] = has_ai & ~labels[list(ROLES)].any(axis=1)
    return labels[list(LABELS)]


def grouped_splits(labels, groups, n_splits):
    """Use each row's rarest positive label as its stratification target"""
    label_order = labels.sum().sort_values(kind="stable").index
    strata = labels[label_order].idxmax(axis=1)
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    return splitter.split(labels, strata, groups)


def _fit_features(train, validation):
    extractor = Phase1FeatureExtractor().fit(train)
    return extractor.transform(train), extractor.transform(validation)


def _fit_model(features, labels, C, class_weight):
    return HierarchicalPatentClassifier(
        C=dict.fromkeys(TARGETS, C),
        class_weight=dict.fromkeys(TARGETS, class_weight),
    ).fit(*features, labels)


def _predict(scores, threshold):
    return HierarchicalPatentClassifier.labels_from_proba(
        scores, dict.fromkeys(TARGETS, threshold)
    )


def _macro_f1(truth, predictions):
    return f1_score(truth, predictions, average="macro", zero_division=0)


def _select_parameters(frame, truth, groups):
    inner_scores = {
        params: pd.DataFrame(index=range(len(frame)), columns=TARGETS, dtype=float)
        for params in MODEL_GRID
    }
    for train_idx, valid_idx in grouped_splits(truth, groups, n_splits=3):
        train, valid = frame.iloc[train_idx], frame.iloc[valid_idx]
        train_features, valid_features = _fit_features(train, valid)
        for params, scores in inner_scores.items():
            model = _fit_model(train_features, train, *params)
            scores.iloc[valid_idx] = model.predict_proba(*valid_features).to_numpy()

    params, threshold = max(
        product(MODEL_GRID, THRESHOLDS),
        key=lambda candidate: _macro_f1(
            truth, _predict(inner_scores[candidate[0]], candidate[1])
        ),
    )
    C, class_weight = params
    return C, class_weight, threshold


def cross_validate(frame):
    """Return one held-out prediction per patent in original row order"""
    frame = frame.reset_index(drop=True)
    groups = abstract_groups(frame["abstract"])
    truth = true_labels(frame)
    results = []
    for fold, (train_idx, test_idx) in enumerate(grouped_splits(truth, groups, 5), 1):
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        C, class_weight, threshold = _select_parameters(
            train, truth.iloc[train_idx], groups[train_idx]
        )
        train_features, test_features = _fit_features(train, test)
        model = _fit_model(train_features, train, C, class_weight)
        scores = model.predict_proba(*test_features).set_axis(test_idx)
        predictions = _predict(scores, threshold)
        result = pd.concat(
            [
                test[["patent_id"]],
                truth.iloc[test_idx].add_prefix("true_"),
                predictions.add_prefix("pred_"),
                scores.add_prefix("prob_"),
            ],
            axis=1,
        )
        results.append(result.assign(
            outer_fold=fold, abstract_group=groups[test_idx], C=C,
            class_weight=class_weight, threshold=threshold,
        ))
        score = _macro_f1(truth.iloc[test_idx], predictions)
        print(f"Fold {fold} ({len(test)} patents) macro F1 {score:.4f}", flush=True)
    return pd.concat(results).sort_index()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("output/ai_patents_2022_2025_labeled.parquet")
    )
    parser.add_argument(
        "--output", type=Path, default=Path("output/phase1_oof_predictions.parquet")
    )
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    with threadpool_limits(limits=1):
        results = cross_validate(frame)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    results.to_parquet(args.output, index=False)
    score = _macro_f1(
        results[[f"true_{label}" for label in LABELS]],
        results[[f"pred_{label}" for label in LABELS]],
    )
    print(f"Out-of-fold macro F1 {score:.4f} over {len(results)} patents")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
