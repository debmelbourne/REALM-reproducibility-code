#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Complementary base-learner reference implementation.

This script trains two simple learners on an already-extracted table and averages their probabilities. It illustrates
how complementary learners can be evaluated (without releasing the locked REALM
model integration, production ensemble, calibrators, thresholds, or protected
preprocessing and deployment codes).This file describes the complementary base-learner strategy at a high level.
The package does not include any example feature table or precomputed predictions;
users must supply their own approved public or reviewer-access input file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def feature_columns(df: pd.DataFrame, y_col: str, group_col: str, split_col: str | None) -> List[str]:
    excluded = {y_col, group_col}
    if split_col:
        excluded.add(split_col)
    cols = [col for col in df.columns if col not in excluded and pd.api.types.is_numeric_dtype(df[col])]
    if not cols:
        raise ValueError("No numeric features available for base-learner reference script")
    return cols


def split_indices(df: pd.DataFrame, y_col: str, group_col: str, test_size: float, seed: int):
    if group_col in df.columns:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        return next(splitter.split(df, df[y_col], groups=df[group_col]))
    return train_test_split(np.arange(len(df)), test_size=test_size, stratify=df[y_col], random_state=seed)


def auc(y, score) -> float:
    return float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else float("nan")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--metrics-output", required=True, type=Path)
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--group-col", default="patient_id")
    parser.add_argument("--split-col", default=None)
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = read_table(args.input)
    features = feature_columns(df, args.y_col, args.group_col, args.split_col)
    train_idx, test_idx = split_indices(df, args.y_col, args.group_col, args.test_size, args.seed)

    train = df.iloc[train_idx].copy()
    test = df.iloc[test_idx].copy()
    X_train, y_train = train[features], train[args.y_col].astype(int)
    X_test, y_test = test[features], test[args.y_col].astype(int)

    learners = {
        "logistic": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "random_forest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(n_estimators=200, random_state=args.seed, class_weight="balanced")),
        ]),
    }

    predictions = pd.DataFrame({
        "patient_id": test[args.group_col].values if args.group_col in test.columns else test.index.astype(str),
        "y_true": y_test.values,
        "split": "test",
    })
    metrics = {"n_train": int(len(train)), "n_test": int(len(test)), "features": features, "model_note": "Public release reference only; not the production REALM ensemble."}
    score_cols = []
    for name, model in learners.items():
        model.fit(X_train, y_train)
        score = model.predict_proba(X_test)[:, 1]
        col = f"{name}_score"
        predictions[col] = score
        score_cols.append(col)
        metrics[f"{name}_auc"] = auc(y_test.values, score)

    predictions["ensemble_mean_score"] = predictions[score_cols].mean(axis=1)
    predictions["y_score"] = predictions["ensemble_mean_score"]
    metrics["ensemble_mean_auc"] = auc(y_test.values, predictions["ensemble_mean_score"].values)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output, index=False)
    args.metrics_output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Wrote reference-script predictions to {args.output}")
    print(f"Wrote reference-script metrics to {args.metrics_output}")


if __name__ == "__main__":
    main()
