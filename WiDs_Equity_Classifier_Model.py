import pandas as pd
import numpy as np

# ==================================================
# STEP 0: File path
# ==================================================

FILE_PATH = "WiDs_Equity_Classifier _Dataset.xlsx"

# ==================================================
# STEP 1: Load raw Sheet2
# ==================================================

df_raw = pd.read_excel(
    FILE_PATH,
    sheet_name="Sheet2",
    header=None
)

# ==================================================
# STEP 2: Set header row
# ==================================================

h = 0  # confirmed header row

df_full = df_raw.iloc[h + 1:].copy()
df_full.columns = df_raw.iloc[h]
df_full.reset_index(drop=True, inplace=True)

# ==================================================
# STEP 3: Save raw snapshot
# ==================================================

df_full.to_csv("raw_equity_dataset_before_cleaning.csv", index=False)

# ==================================================
# STEP 4: Rename identifier columns
# ==================================================

df_full = df_full.rename(columns={
    "Unnamed: 0": "company_name",
    "Unnamed: 1": "industry",
    "Unnamed: 2": "isin",
    "Unnamed: 3": "symbol"
})

# ==================================================
# STEP 5: Create metadata
# ==================================================

metadata = pd.DataFrame({
    "column_name": df_full.columns,
    "category": "",
    "suspected_meaning": "",
    "use_as_feature": False,
    "notes": ""
})

# ==================================================
# STEP 6: Mark identifiers
# ==================================================

for col in ["company_name", "industry", "isin", "symbol"]:
    metadata.loc[
        metadata["column_name"] == col,
        ["category", "suspected_meaning", "use_as_feature"]
    ] = ["identifier", "Company identifier", False]

# ==================================================
# STEP 7: Detect DATE columns by content (FIXED)
# ==================================================

for col in df_full.columns:

    if metadata.loc[metadata["column_name"] == col, "category"].values[0] == "identifier":
        continue

    sample = df_full[col].dropna().astype(str).head(20)
    if sample.empty:
        continue

    parsed = sample.apply(lambda x: pd.to_datetime(x, errors="coerce", dayfirst=True))
    if parsed.notna().mean() > 0.7:
        metadata.loc[
            metadata["column_name"] == col,
            ["category", "suspected_meaning", "use_as_feature"]
        ] = ["date", "Reporting date", False]

# ==================================================
# STEP 8: Default remaining columns
# ==================================================

metadata.loc[metadata["category"] == "", "category"] = "unknown"
metadata.loc[metadata["suspected_meaning"] == "", "suspected_meaning"] = "To be identified"
metadata.loc[metadata["notes"] == "", "notes"] = "Requires financial interpretation"

# ==================================================
# STEP 9: Convert UNKNOWN columns to numeric
# ==================================================

df_numeric = df_full.copy()

for col in df_numeric.columns:
    if metadata.loc[metadata["column_name"] == col, "category"].values[0] == "unknown":
        df_numeric[col] = pd.to_numeric(df_numeric[col], errors="coerce")

# ==================================================
# STEP 10: Mark numeric financial columns
# ==================================================

for col in df_numeric.columns:
    if pd.api.types.is_numeric_dtype(df_numeric[col]):
        if metadata.loc[metadata["column_name"] == col, "category"].values[0] == "unknown":
            metadata.loc[
                metadata["column_name"] == col,
                ["category", "suspected_meaning"]
            ] = ["numeric_financial", "Numeric financial variable"]

# ==================================================
# STEP 11: Missingness audit
# ==================================================

numeric_cols = metadata.loc[
    metadata["category"] == "numeric_financial",
    "column_name"
].tolist()

missing_ratio = df_numeric[numeric_cols].isna().mean()
high_missing = missing_ratio[missing_ratio > 0.4].index.tolist()

metadata.loc[
    metadata["column_name"].isin(high_missing),
    "notes"
] += " | High missingness, review derivability"

# ==================================================
# STEP 12: Create working dataset
# ==================================================

safe_cols = [c for c in numeric_cols if c not in high_missing]
df_working = df_numeric[safe_cols].copy()
df_working = df_working.fillna(df_working.median())

# ==================================================
# STEP 13: Save core outputs
# ==================================================

df_working.to_csv("equity_working_dataset_core.csv", index=False)
metadata.to_csv("column_metadata_FINAL.csv", index=False)

# ==================================================
# STEP 14: Probable CMIE column definitions
# ==================================================

cmie_cols = [c for c in df_full.columns if isinstance(c, str) and c.startswith("CMIE Expr")]

rows = []
for col in cmie_cols:
    s = pd.to_numeric(df_full[col], errors="coerce").dropna()
    if s.empty:
        continue

    rows.append({
        "column_name": col,
        "mean": s.mean(),
        "std": s.std(),
        "min": s.min(),
        "max": s.max(),
        "neg_fraction": (s < 0).mean()
    })

stats_df = pd.DataFrame(rows)
stats_df["magnitude_rank"] = stats_df["mean"].abs().rank(ascending=False)

def infer(row):
    if row["max"] <= 120 and row["min"] >= -120:
        return "ratio_metric"
    if row["neg_fraction"] > 0.05:
        return "flow_variable"
    return "stock_variable"

stats_df["inferred_category"] = stats_df.apply(infer, axis=1)
stats_df["confidence"] = stats_df["inferred_category"].map(
    {"ratio_metric": "high", "flow_variable": "medium", "stock_variable": "high"}
)

stats_df.sort_values("magnitude_rank", inplace=True)
stats_df.to_csv("cmie_expr_probable_definitions.csv", index=False)

# ==================================================
# STEP 15: Auto-generated rename map
# ==================================================

rename_map = {}
counters = {"stock_variable": 1, "flow_variable": 1, "ratio_metric": 1}

for _, row in stats_df.iterrows():
    cat = row["inferred_category"]
    name = f"{cat.split('_')[0]}_metric_{counters[cat]}"
    rename_map[row["column_name"]] = name
    counters[cat] += 1

df_model = df_numeric.rename(columns=rename_map)
df_model.to_csv("equity_model_dataset_renamed.csv", index=False)

for k, v in rename_map.items():
    metadata.loc[metadata["column_name"] == k, "suspected_meaning"] = v
    metadata.loc[metadata["column_name"] == k, "notes"] += " | Auto-renamed"

metadata.to_csv("column_metadata_RENAMED.csv", index=False)

print("PIPELINE COMPLETED SUCCESSFULLY")