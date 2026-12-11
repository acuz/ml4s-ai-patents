"""Evaluate the most frequent training label combination on each saved fold"""

from pathlib import Path

import pandas as pd

from src.cross_validation import _align_folds, category_metrics, fold_summary, true_labels


def main():
    """Report pooled and fold-level metrics for the majority baseline"""
    data_dir = Path("data/prepared")
    frame = pd.read_parquet(data_dir / "baseline.parquet")
    assignments = _align_folds(frame, pd.read_parquet(data_dir / "folds.parquet"))
    truth = true_labels(frame).reset_index(drop=True)
    predictions = pd.DataFrame(False, index=truth.index, columns=truth.columns)

    for fold in range(1, 6):
        held_out = assignments["outer_fold"].eq(fold)
        # Break ties in label order for reproducible predictions
        most_frequent = truth.loc[~held_out].value_counts().sort_index().idxmax()
        predictions.loc[held_out, :] = most_frequent

    results = assignments.join([truth.add_prefix("true_"), predictions.add_prefix("pred_")])
    metrics = category_metrics(results)
    summary = fold_summary(results)
    macro = summary.loc["macro_f1"]
    output_dir = Path("output/evaluation/majority_baseline")
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output_dir / "metrics.csv")
    summary.to_csv(output_dir / "fold_summary.csv")
    print(metrics.to_string(float_format=lambda value: f"{value:.4f}"))
    print(f"Pooled out-of-fold macro F1 {metrics['f1'].mean():.4f}")
    print(f"Mean fold macro F1 {macro['f1_mean']:.4f} (sample SD {macro['f1_std']:.4f})")


if __name__ == "__main__":
    main()
