"""Predict AI roles on a random sample of 2025 grants"""

import argparse
from pathlib import Path

import duckdb
import pandas as pd
from threadpoolctl import threadpool_limits

from .cross_validation import LABELS
from .features import Phase1FeatureExtractor
from .model import TARGETS, HierarchicalPatentClassifier
from .prepare_phase2 import _claim_snippets


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output" / "predictions_2025"
SEED = 42


def sample_grants(data_dir, sample_size):
    with duckdb.connect() as con:
        grants = con.execute(
            """
            SELECT patent_id::VARCHAR AS patent_id, patent_date AS grant_date,
                   patent_title AS title
            FROM read_parquet(?)
            WHERE TRY_CAST(patent_date AS DATE) >= DATE '2025-01-01'
              AND TRY_CAST(patent_date AS DATE) < DATE '2026-01-01'
            ORDER BY patent_id::VARCHAR
            """,
            [str(data_dir / "patents.parquet")],
        ).df()
        if not grants["patent_id"].is_unique or grants["patent_id"].isna().any():
            raise ValueError("Expected one row per 2025 grant with a patent ID")
        if not 1 <= sample_size <= len(grants):
            raise ValueError(f"Sample size must be between 1 and {len(grants):,}")

        sample = grants.sample(n=sample_size, random_state=SEED).reset_index(drop=True)
        con.register("sample_ids", sample[["patent_id"]])
        abstracts = con.execute(
            """
            SELECT s.patent_id, a.patent_abstract AS abstract
            FROM read_parquet(?) AS a
            JOIN sample_ids AS s ON a.patent_id::VARCHAR = s.patent_id
            """,
            [str(data_dir / "abstracts.parquet")],
        ).df()
        claims = con.execute(
            """
            SELECT s.patent_id, c.claim_text
            FROM read_parquet(?) AS c
            JOIN sample_ids AS s ON c.patent_id::VARCHAR = s.patent_id
            WHERE c.claim_text IS NOT NULL
            ORDER BY s.patent_id, TRY_CAST(c.claim_sequence AS BIGINT), c.claim_text
            """,
            [str(data_dir / "claims.parquet")],
        ).df()

    # Scan each raw claim once, including the first independent claim
    snippets = claims.groupby("patent_id")["claim_text"].agg(
        lambda texts: "\n".join(dict.fromkeys(
            snippet for text in texts for snippet in _claim_snippets(text)
        ))
    )
    sample = sample.merge(abstracts, on="patent_id", how="left", validate="one_to_one")
    sample["claims"] = sample["patent_id"].map(snippets).fillna("")
    return sample


def training_rows():
    frame = pd.read_parquet(ROOT / "data" / "phase2" / "with_claims.parquet")
    years = pd.read_parquet(
        ROOT / "data" / "labels_claims.parquet", columns=["doc_id", "year"]
    ).rename(columns={"doc_id": "patent_id"})
    frame["patent_id"] = frame["patent_id"].astype("string")
    years["patent_id"] = years["patent_id"].astype("string")
    frame = frame.merge(years, on="patent_id", how="left", validate="one_to_one")
    if frame["year"].isna().any():
        raise ValueError("Every training patent must have a label year")
    return frame.loc[frame["year"].lt(2025)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sample-size", type=int, required=True)
    args = parser.parse_args()

    sample = sample_grants(args.data_dir, args.sample_size)
    train = training_rows()
    with threadpool_limits(limits=1):
        extractor = Phase1FeatureExtractor().fit(train)
        model = HierarchicalPatentClassifier(
            C=dict.fromkeys(TARGETS, 10.0),
            class_weight=dict.fromkeys(TARGETS, "balanced"),
        ).fit(extractor.transform(train), train)
        predictions = model.predict(
            extractor.transform(sample), thresholds=dict.fromkeys(TARGETS, 0.30)
        )

    counts = predictions[list(LABELS)].sum()
    summary = pd.DataFrame({
        "role": ["No AI", "Core method", "Enabler", "Embedded", "Tool", "Context only"],
        "predicted_count": counts.to_numpy(),
        "percent_of_sample": (100 * counts / len(sample)).to_numpy(),
    })
    OUTPUT.mkdir(parents=True, exist_ok=True)
    sample[["patent_id", "grant_date", "title"]].join(predictions).to_parquet(
        OUTPUT / "predictions.parquet", index=False
    )
    summary.to_csv(OUTPUT / "role_summary.csv", index=False)
    print(f"Saved predicted counts and percentages for {len(sample):,} grants to {OUTPUT}")


if __name__ == "__main__":
    main()
