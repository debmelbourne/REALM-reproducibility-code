#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Overfitting, leakage, shuffled-label, and permutation checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def read_table(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def auc_or_nan(y: np.ndarray, score: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, score))


def split_overlap(data: pd.DataFrame, group_col: str, split_col: str) -> Dict[str, object]:
    if group_col not in data.columns or split_col not in data.columns:
        return {"available": False, "reason": f"Need columns {group_col} and {split_col}"}
    splits = sorted(data[split_col].dropna().unique().tolist())
    groups_by_split = {str(s): set(data.loc[data[split_col] == s, group_col].astype(str)) for s in splits}
    overlaps = []
    for i, a in enumerate(splits):
        for b in splits[i + 1:]:
            overlap = sorted(groups_by_split[str(a)].intersection(groups_by_split[str(b)]))
            overlaps.append({"split_a": str(a), "split_b": str(b), "n_overlap": len(overlap), "overlap_examples": overlap[:10]})
    return {"available": True, "overlaps": overlaps, "no_overlap": all(item["n_overlap"] == 0 for item in overlaps)}


def shuffled_auc(y: np.ndarray, score: np.ndarray, n_repeats: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    aucs: List[float] = []
    for _ in range(n_repeats):
        shuffled = rng.permutation(y)
        aucs.append(auc_or_nan(shuffled, score))
    aucs_arr = np.asarray([x for x in aucs if np.isfinite(x)])
    return {
        "n_repeats": int(n_repeats),
        "mean_shuffled_auc": float(np.mean(aucs_arr)) if aucs_arr.size else float("nan"),
        "sd_shuffled_auc": float(np.std(aucs_arr, ddof=1)) if aucs_arr.size > 1 else float("nan"),
        "p95_shuffled_auc": float(np.percentile(aucs_arr, 95)) if aucs_arr.size else float("nan"),
    }


def permutation_p_value(y: np.ndarray, score: np.ndarray, observed_auc: float, n_repeats: int, seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed + 1)
    perm_aucs = []
    for _ in range(n_repeats):
        perm_aucs.append(auc_or_nan(rng.permutation(y), score))
    arr = np.asarray([x for x in perm_aucs if np.isfinite(x)])
    if not arr.size or not np.isfinite(observed_auc):
        return {"permutation_p_value_auc_ge_observed": float("nan")}
    return {
        "permutation_mean_auc": float(np.mean(arr)),
        "permutation_p_value_auc_ge_observed": float((np.sum(arr >= observed_auc) + 1) / (len(arr) + 1)),
    }


def split_auc_summary(data: pd.DataFrame, y_col: str, score_col: str, split_col: str) -> List[dict]:
    if split_col not in data.columns:
        return []
    rows = []
    for split, group in data.groupby(split_col):
        y = pd.to_numeric(group[y_col], errors="coerce").to_numpy(dtype=int)
        score = pd.to_numeric(group[score_col], errors="coerce").to_numpy(dtype=float)
        rows.append({"split": str(split), "n": int(len(group)), "auc": auc_or_nan(y, score)})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--score-col", default="y_score")
    parser.add_argument("--group-col", default="patient_id")
    parser.add_argument("--split-col", default="split")
    parser.add_argument("--n-repeats", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data = read_table(args.input)
    y = pd.to_numeric(data[args.y_col], errors="coerce").to_numpy(dtype=int)
    score = pd.to_numeric(data[args.score_col], errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(score)
    y = y[valid]
    score = score[valid]
    observed = auc_or_nan(y, score)

    result = {
        "n": int(len(y)),
        "observed_auc": observed,
        "split_group_overlap": split_overlap(data, args.group_col, args.split_col),
        "split_auc_summary": split_auc_summary(data, args.y_col, args.score_col, args.split_col),
        "shuffled_label_auc": shuffled_auc(y, score, args.n_repeats, args.seed),
        "permutation_test": permutation_p_value(y, score, observed, args.n_repeats, args.seed),
        "interpretation": "Shuffled-label/permutation AUC values should be near 0.5 if there is no leakage signal in the fixed scores.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote leakage/overfitting checks to {args.output}")


if __name__ == "__main__":
    main()
