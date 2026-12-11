"""Plot the saved evaluation results and feature weights as vector PDFs"""

from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

from src.cross_validation import LABELS, category_metrics
from src.model import TARGETS

matplotlib.use("Agg")
import matplotlib.pyplot as plt


OUTPUT = Path(__file__).resolve().parent / "output"
EVALUATION = OUTPUT / "evaluation"
FIGURES = OUTPUT / "figures"
CATEGORY_NAMES = ("No AI", "Core method", "Enabler", "Embedded", "Tool", "Context only")
MODEL_NAMES = ("Majority baseline", "Titles + abstracts", "Titles + abstracts + claims")


def load_metrics():
    """Check that the plotted scores come from the same documents and folds"""
    baseline = EVALUATION / "baseline" / "tfidf_shared"
    claims = EVALUATION / "with_claims" / "tfidf_claims_shared"
    if not claims.with_name("tfidf_claims_shared_oof.parquet").is_file():
        claims = OUTPUT / "phase2" / "with_claims" / "phase1_tfidf_claims_shared"

    runs = [
        pd.read_parquet(prefix.with_name(f"{prefix.name}_oof.parquet"))
        .set_index("patent_id", verify_integrity=True)
        .sort_index()
        for prefix in (baseline, claims)
    ]
    baseline_run, claims_run = runs
    truth_columns = [f"true_{label}" for label in LABELS]
    check_columns = ["outer_fold", "abstract_group", *truth_columns]
    if len(baseline_run) != 14_679 or baseline_run.index.hasnans:
        raise ValueError("Expected 14,679 unique patent IDs")
    pd.testing.assert_frame_equal(
        baseline_run[check_columns], claims_run[check_columns], check_dtype=False,
        obj="Labels and fold assignments by patent ID",
    )

    # Reconstruct majority predictions to verify the saved metrics on these IDs
    truth = baseline_run[truth_columns]
    folds = baseline_run["outer_fold"]
    majority = baseline_run[["outer_fold", *truth_columns]].copy()
    predictions = pd.DataFrame(False, index=truth.index, columns=LABELS)
    for fold in sorted(folds.unique()):
        held_out = folds.eq(fold)
        predictions.loc[held_out, :] = truth.loc[~held_out].value_counts().sort_index().idxmax()
    majority = majority.join(predictions.add_prefix("pred_"))

    paths = [EVALUATION / "majority_baseline" / "metrics.csv"]
    paths.extend(prefix.with_name(f"{prefix.name}_metrics.csv") for prefix in (baseline, claims))
    metrics = []
    for path, run in zip(paths, (majority, *runs)):
        computed = category_metrics(run)
        saved = pd.read_csv(path, index_col="category").loc[list(LABELS), computed.columns]
        if not np.allclose(saved, computed, rtol=0, atol=1e-12):
            raise ValueError(f"Saved metrics disagree with predictions for {path}")
        metrics.append(saved)
    return metrics


def plot_category_f1(metrics):
    """Compare pooled category F1 across the three models"""
    fig, ax = plt.subplots(figsize=(7.1, 2.65), layout="constrained")
    x = np.arange(len(LABELS))
    width = 0.24
    for offset, name, scores, color, hatch in zip(
        (-1, 0, 1), MODEL_NAMES, metrics, ("#bdbdbd", "#56b4e9", "#0072b2"), ("//", "", "")
    ):
        ax.bar(x + offset * width, scores["f1"], width, label=name,
               color=color, edgecolor="black", linewidth=0.5, hatch=hatch)
    ax.set(xticks=x, xticklabels=CATEGORY_NAMES, ylabel="Pooled F1", ylim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.14), ncols=3, frameon=False)
    ax.grid(axis="y", color="0.88", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "category_f1.pdf")
    plt.close(fig)


def plot_feature_weights():
    """Show the strongest positive and negative feature for each classifier"""
    weights = pd.read_csv(OUTPUT / "feature_weights" / "top_feature_weights.csv",
                          keep_default_na=False)
    selected = weights.loc[weights["rank"].eq(1)].set_index(["classifier", "sign"])
    rows = selected.loc[[(target, sign) for target in TARGETS
                         for sign in ("positive", "negative")]].reset_index()
    classifier_names = dict(zip(TARGETS, ("AI presence", *CATEGORY_NAMES[1:5])))
    labels = [
        f"{classifier_names[row.classifier]}  |  {row.field}  |  {row.ngram!r}"
        for row in rows.itertuples(index=False)
    ]
    fig, ax = plt.subplots(figsize=(7.1, 3.35), layout="constrained")
    y = np.arange(len(rows))
    ax.barh(y, rows["mean_weight"], color=rows["sign"].map(
        {"positive": "#0072b2", "negative": "#d55e00"}), height=0.7)
    ax.set(yticks=y, yticklabels=labels, xlabel="Mean logistic regression coefficient")
    ax.invert_yaxis()
    ax.axvline(0, color="0.2", linewidth=0.7)
    ax.grid(axis="x", color="0.88", linewidth=0.5)
    ax.set_axisbelow(True)
    fig.savefig(FIGURES / "feature_coefficients.pdf")
    plt.close(fig)


def main():
    """Validate the inputs and write both report figures"""
    metrics = load_metrics()
    FIGURES.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "serif", "font.size": 8, "pdf.fonttype": 42,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    plot_category_f1(metrics)
    plot_feature_weights()


if __name__ == "__main__":
    main()
