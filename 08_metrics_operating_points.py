#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Evaluation metrics and operating-point helper for user-supplied public or reviewer-access predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def metrics_at_threshold(y_true: np.ndarray, y_score: np.ndarray, threshold: float) -> Dict[str, float]:
    y_pred = (y_score >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "sensitivity": safe_div(tp, tp + fn),
        "specificity": safe_div(tn, tn + fp),
        "ppv": safe_div(tp, tp + fp),
        "npv": safe_div(tn, tn + fn),
        "false_positive_rate": safe_div(fp, fp + tn),
    }


def bootstrap_auc_ci(y_true: np.ndarray, y_score: np.ndarray, n_bootstraps: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    scores: List[float] = []
    n = len(y_true)
    for _ in range(n_bootstraps):
        idx = rng.integers(0, n, size=n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        scores.append(float(roc_auc_score(y_true[idx], y_score[idx])))
    if not scores:
        return {"auc_bootstrap_mean": float("nan"), "auc_ci_low": float("nan"), "auc_ci_high": float("nan")}
    return {
        "auc_bootstrap_mean": float(np.mean(scores)),
        "auc_ci_low": float(np.percentile(scores, 2.5)),
        "auc_ci_high": float(np.percentile(scores, 97.5)),
    }


def tpr_at_fixed_fpr(y_true: np.ndarray, y_score: np.ndarray, targets: List[float]) -> Dict[str, float]:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    out = {}
    for target in targets:
        eligible = np.where(fpr <= target)[0]
        value = float(np.max(tpr[eligible])) if eligible.size else float("nan")
        out[f"tpr_at_fpr_{target:.2f}"] = value
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--score-col", default="y_score")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--n-bootstraps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = read_table(args.input)
    y_true = pd.to_numeric(data[args.y_col], errors="coerce").to_numpy(dtype=int)
    y_score = pd.to_numeric(data[args.score_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(y_score)
    y_true = y_true[valid]
    y_score = y_score[valid]

    result: Dict[str, object] = {
        "n": int(len(y_true)),
        "n_positive": int((y_true == 1).sum()),
        "n_negative": int((y_true == 0).sum()),
        "auc": float(roc_auc_score(y_true, y_score)) if len(np.unique(y_true)) == 2 else float("nan"),
    }
    result.update(bootstrap_auc_ci(y_true, y_score, args.n_bootstraps, args.seed))
    result["metrics_at_threshold"] = metrics_at_threshold(y_true, y_score, args.threshold)
    result.update(tpr_at_fixed_fpr(y_true, y_score, [0.05, 0.10, 0.15, 0.20]))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote metrics summary to {args.output}")


if __name__ == "__main__":
    main()
