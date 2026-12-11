"""Run grouped nested cross-validation with python -m src.cross_validation"""

import argparse
import json
import platform
from importlib.metadata import distributions
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits

from .features import PatentFeatureExtractor, SEED
from .model import HierarchicalPatentClassifier, ROLES, TARGETS


LABELS = ("no_ai", *ROLES, "context_only")
MODEL_GRID = tuple(product((0.1, 1.0, 10.0), (None, "balanced")))
THRESHOLDS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
CHOICES = tuple((*params, threshold) for params, threshold in product(MODEL_GRID, THRESHOLDS))


def abstract_groups(abstracts):
    """Group normalized duplicates and connected pairs with cosine >= 0.90"""
    normalized = abstracts.fillna("").str.lower().str.replace(
        r"[^\w]+", " ", regex=True
    ).str.strip()
    codes, unique = pd.factorize(normalized)
    parents = list(range(len(unique)))

    def root(index):
        """Find the representative of an abstract group and compress the path"""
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
    """Derive evaluation categories from the annotated AI status and roles"""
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
    """Fit the text vocabulary on training rows and transform both splits"""
    extractor = PatentFeatureExtractor().fit(train)
    return extractor.transform(train), extractor.transform(validation)


def _fit_model(features, labels, config):
    """Fit one hierarchical classifier with the selected per-target settings"""
    return HierarchicalPatentClassifier(
        C={target: choice[0] for target, choice in config.items()},
        class_weight={target: choice[1] for target, choice in config.items()},
    ).fit(features, labels)


def _predict(scores, config):
    """Apply the selected thresholds to the hierarchical scores"""
    thresholds = {target: choice[2] for target, choice in config.items()}
    return HierarchicalPatentClassifier.labels_from_proba(scores, thresholds)


def _macro_f1(truth, predictions):
    """Average F1 across categories with zero for undefined scores"""
    return f1_score(truth, predictions, average="macro", zero_division=0)


def _shared_search(inner_scores, truth):
    """Select the shared settings with the highest inner-fold macro F1"""
    choice = max(
        CHOICES,
        key=lambda choice: _macro_f1(
            truth, _predict(inner_scores[choice[:2]], dict.fromkeys(TARGETS, choice))
        ),
    )
    return dict.fromkeys(TARGETS, choice)


def _select_parameters(frame, truth, groups):
    """Tune shared settings using grouped inner-fold predictions"""
    inner_scores = {
        params: pd.DataFrame(index=range(len(frame)), columns=TARGETS, dtype=float)
        for params in MODEL_GRID
    }
    for train_idx, valid_idx in grouped_splits(truth, groups, n_splits=3):
        train, valid = frame.iloc[train_idx], frame.iloc[valid_idx]
        train_features, valid_features = _fit_features(train, valid)
        for params, scores in inner_scores.items():
            config = dict.fromkeys(TARGETS, (*params, 0.5))
            model = _fit_model(train_features, train, config)
            scores.iloc[valid_idx] = model.predict_proba(valid_features).to_numpy()
    return _shared_search(inner_scores, truth)


def _align_folds(frame, assignments):
    """Validate saved fold assignments and align them to the input patent order"""
    columns = ["patent_id", "outer_fold", "abstract_group"]
    assignments = assignments[columns]
    if not frame["patent_id"].is_unique or not assignments["patent_id"].is_unique:
        raise ValueError("Patent IDs must be unique in both inputs")
    aligned = frame[["patent_id"]].merge(
        assignments, on="patent_id", how="left", validate="one_to_one"
    )
    if len(assignments) != len(frame) or aligned[columns].isna().any().any():
        raise ValueError("Saved fold assignments must cover exactly the input patents")
    if set(aligned["outer_fold"]) != set(range(1, 6)):
        raise ValueError("Expected five saved outer folds numbered 1 through 5")
    if aligned.groupby("abstract_group")["outer_fold"].nunique().gt(1).any():
        raise ValueError("An abstract group spans multiple saved outer folds")
    return aligned


def cross_validate(frame, assignments):
    """Return one prediction per patent using the saved outer fold assignments"""
    frame = frame.reset_index(drop=True)
    assignments = _align_folds(frame, assignments)
    groups = assignments["abstract_group"].to_numpy()
    truth = true_labels(frame)
    results = []
    for fold in range(1, 6):
        held_out = assignments["outer_fold"].to_numpy() == fold
        train_idx, test_idx = np.flatnonzero(~held_out), np.flatnonzero(held_out)
        train, test = frame.iloc[train_idx], frame.iloc[test_idx]
        config = _select_parameters(train, truth.iloc[train_idx], groups[train_idx])
        train_features, test_features = _fit_features(train, test)
        model = _fit_model(train_features, train, config)
        scores = model.predict_proba(test_features).set_axis(test_idx)
        predictions = _predict(scores, config)
        parameters = {
            f"{name}_{target}": value
            for target, choice in config.items()
            for name, value in zip(("C", "class_weight", "threshold"), choice)
        }
        result = pd.concat(
            [
                assignments.iloc[test_idx],
                truth.iloc[test_idx].add_prefix("true_"),
                predictions.add_prefix("pred_"),
                scores.add_prefix("prob_"),
            ],
            axis=1,
        )
        results.append(result.assign(**parameters))
        score = _macro_f1(truth.iloc[test_idx], predictions)
        print(f"Fold {fold} ({len(test)} patents) macro F1 {score:.4f}", flush=True)
    return pd.concat(results).sort_index()


def category_metrics(results):
    """Compute pooled metrics for each category from held-out predictions"""
    truth = results[[f"true_{label}" for label in LABELS]]
    predictions = results[[f"pred_{label}" for label in LABELS]]
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predictions, average=None, zero_division=0
    )
    return pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(LABELS, name="category"),
    )


def fold_summary(results):
    """Summarize category metrics and macro F1 across outer folds"""
    fold_metrics = []
    for _, fold_results in results.groupby("outer_fold"):
        metrics = category_metrics(fold_results)[["precision", "recall", "f1"]]
        metrics.loc["macro_f1", "f1"] = metrics["f1"].mean()
        fold_metrics.append(metrics)

    by_category = pd.concat(fold_metrics).groupby(level="category", sort=False)
    return by_category.mean().add_suffix("_mean").join(
        by_category.std(ddof=1).add_suffix("_std")
    )


def main():
    """Run grouped cross-validation and write predictions and metrics"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path, default=Path("output/ai_patents_2022_2025_labeled.parquet")
    )
    parser.add_argument(
        "--folds", type=Path, default=Path("output/phase1_oof_predictions.parquet")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    frame = pd.read_parquet(args.input)
    assignments = pd.read_parquet(args.folds, columns=["patent_id", "outer_fold", "abstract_group"])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    versions = {
        "python": platform.python_version(),
        "packages": {dist.metadata["Name"]: dist.version for dist in distributions()},
    }
    name = "tfidf_claims" if "claims" in frame.columns else "tfidf"
    prefix = args.output_dir / f"phase1_{name}_shared"
    predictions_path = prefix.with_name(f"{prefix.name}_oof.parquet")
    metrics_path = prefix.with_name(f"{prefix.name}_metrics.csv")
    fold_summary_path = prefix.with_name(f"{prefix.name}_fold_summary.csv")
    versions_path = prefix.with_name(f"{prefix.name}_versions.json")
    inputs = {args.input.resolve(), args.folds.resolve()}
    output_paths = (predictions_path, metrics_path, versions_path, fold_summary_path)
    if any(path.resolve() in inputs for path in output_paths):
        raise ValueError("Outputs must be separate from the inputs")

    print("Evaluating TF-IDF features with shared tuning", flush=True)
    with threadpool_limits(limits=1):
        results = cross_validate(frame, assignments)
    results.to_parquet(predictions_path, index=False)
    metrics = category_metrics(results)
    metrics.to_csv(metrics_path)
    summary = fold_summary(results)
    summary.to_csv(fold_summary_path, na_rep="")
    versions_path.write_text(
        json.dumps(versions, indent=2, sort_keys=True) + "\n", encoding="ascii"
    )
    print(metrics.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"Pooled out-of-fold macro F1 {metrics['f1'].mean():.4f}")
    macro = summary.loc["macro_f1"]
    print(f"Mean fold macro F1 {macro['f1_mean']:.4f} (sample SD {macro['f1_std']:.4f})")


if __name__ == "__main__":
    main()
