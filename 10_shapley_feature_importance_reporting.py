#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Generic SHAP / Shapley-style feature-importance reporting utility.

This script trains a simple reference model on an already-extracted public or
reviewer-access feature table and exports feature-importance rankings. If the
`shap` package is available, SHAP values are used. Otherwise, the script falls
back to sklearn permutation importance.

This is a reporting/reference utility only. It does not contain protected feature
extraction, the locked REALM ensemble, production calibrators, or deployment code.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def get_feature_columns(df: pd.DataFrame, y_col: str, exclude_cols: List[str]) -> List[str]:
    exclude = set(exclude_cols + [y_col])
    features = []
    for col in df.columns:
        if col in exclude:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            features.append(col)
    if not features:
        raise ValueError("No numeric feature columns found for SHAP/importance reporting")
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--plot-output", type=Path, default=None)
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--exclude-cols", default="patient_id,split", help="Comma-separated columns to exclude")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = read_table(args.input)
    exclude_cols = [x.strip() for x in args.exclude_cols.split(",") if x.strip()]
    feature_cols = get_feature_columns(data, args.y_col, exclude_cols)
    X = data[feature_cols]
    y = data[args.y_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, stratify=y, random_state=args.seed)
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestClassifier(n_estimators=100, random_state=args.seed, class_weight="balanced")),
    ])
    model.fit(X_train, y_train)

    method = "permutation_importance"
    importance_values = None
    try:
        import shap  # type: ignore

        transformed = model.named_steps["imputer"].transform(X_test)
        rf = model.named_steps["rf"]
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(transformed)
        if isinstance(shap_values, list):
            values = shap_values[1] if len(shap_values) > 1 else shap_values[0]
        else:
            values = shap_values
        values = np.asarray(values)
        # Some SHAP versions return (n_samples, n_features, n_classes).
        # For binary classification, use the positive-class slice when present.
        if values.ndim == 3 and values.shape[-1] >= 2:
            values = values[:, :, 1]
        importance_values = np.asarray(np.abs(values).mean(axis=0)).reshape(-1)
        method = "mean_abs_shap"
    except Exception as exc:
        print(f"SHAP unavailable or failed ({exc}); using permutation importance fallback.")
        perm = permutation_importance(model, X_test, y_test, n_repeats=20, random_state=args.seed, scoring="roc_auc")
        importance_values = np.asarray(perm.importances_mean).reshape(-1)

    out = pd.DataFrame({"feature": feature_cols, "importance": importance_values, "method": method})
    out = out.sort_values("importance", ascending=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote feature-importance report to {args.output}")

    if args.plot_output is not None:
        try:
            import matplotlib.pyplot as plt
            top = out.head(20).iloc[::-1]
            plt.figure(figsize=(8, max(4, 0.3 * len(top))))
            plt.barh(top["feature"], top["importance"])
            plt.xlabel(method)
            plt.tight_layout()
            args.plot_output.parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(args.plot_output, dpi=200)
            plt.close()
            print(f"Wrote plot to {args.plot_output}")
        except Exception as exc:
            print(f"Plot skipped: {exc}")


if __name__ == "__main__":
    main()
