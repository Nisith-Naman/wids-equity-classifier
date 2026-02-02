import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, precision_score
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# ==================================================
# STEP 1: Load dataset
# ==================================================

df = pd.read_csv("equity_model_dataset_renamed.csv")

print("Dataset shape:", df.shape)

# ==================================================
# STEP 2: Define RELAXED target variable (CRITICAL FIX)
# ==================================================

flow_like_cols = [c for c in df.columns if ("flow" in c.lower() or "profit" in c.lower())]
ratio_like_cols = [c for c in df.columns if "ratio" in c.lower()]

if len(flow_like_cols) == 0:
    raise ValueError("No flow/profit-like columns found.")

if len(ratio_like_cols) == 0:
    raise ValueError("No ratio-like columns found.")

flow_col = flow_like_cols[0]
ratio_col = ratio_like_cols[0]

print(f"Using flow/profit proxy: {flow_col}")
print(f"Using ratio proxy: {ratio_col}")

# 🔴 RELAXED target (OR instead of AND)
df["target"] = (
    (df[flow_col] > 0) |
    (df[ratio_col] > 0)
).astype(int)

print("\nTarget distribution:")
print(df["target"].value_counts(normalize=True))

# ==================================================
# STEP 3: Numeric features only
# ==================================================

X = df.drop(columns=["target"])
X = X.select_dtypes(include=[np.number])
y = df["target"]

print("\nNumber of numeric features:", X.shape[1])

# ==================================================
# STEP 4: Train-test split
# ==================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# ==================================================
# STEP 5: Logistic Regression (ASYMMETRIC LOSS)
# ==================================================

log_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", LogisticRegression(
        max_iter=2000,
        class_weight={0: 1, 1: 2}   # false positives punished more
    ))
])

log_pipeline.fit(X_train, y_train)
y_pred_log = log_pipeline.predict(X_test)

print("\n================ Logistic Regression ================")
print(classification_report(y_test, y_pred_log))
print("Precision (Investable):",
      precision_score(y_test, y_pred_log))

# ==================================================
# STEP 6: Random Forest (ASYMMETRIC LOSS)
# ==================================================

rf_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight={0: 1, 1: 2}
    ))
])

rf_pipeline.fit(X_train, y_train)
y_pred_rf = rf_pipeline.predict(X_test)

print("\n================ Random Forest ================")
print(classification_report(y_test, y_pred_rf))
print("Precision (Investable):",
      precision_score(y_test, y_pred_rf))

# ==================================================
# STEP 7: Feature importance (interpretability)
# ==================================================

# ==================================================
# STEP 7: Feature importance (PIPELINE-AWARE FIX)
# ==================================================

# Get trained model and imputer
rf_model = rf_pipeline.named_steps["model"]
imputer = rf_pipeline.named_steps["imputer"]

# Columns that survived imputation
valid_feature_mask = ~np.isnan(imputer.statistics_)
valid_feature_names = X.columns[valid_feature_mask]

feature_importance = pd.Series(
    rf_model.feature_importances_,
    index=valid_feature_names
).sort_values(ascending=False)

print("\nTop 10 most important features:")
print(feature_importance.head(10))
