"""Write the labeled patent table as CSV; list columns become '; '-separated text.

Run from the repository root:  python export_csv.py
"""
from pathlib import Path

import pandas as pd

SOURCE = Path("output/ai_patents_2022_2025_labeled.parquet")
TARGET = SOURCE.with_suffix(".csv")
LIST_COLUMNS = ["cpc_codes", "classes", "ai_terms", "labels", "ai_mentions"]

df = pd.read_parquet(SOURCE)
for col in LIST_COLUMNS:
    df[col] = df[col].apply("; ".join)
df.to_csv(TARGET, index=False, encoding="utf-8-sig")  # utf-8-sig so Excel reads accents and symbols correctly

print(f"{len(df)} rows and {df.shape[1]} columns written to {TARGET}")
