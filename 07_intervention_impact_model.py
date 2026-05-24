#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Counterfactual intervention-impact modelling from patient-level alerts.

The script compares clinician-triggered intervention with REALM alert status using
patient-level outputs. It implements transparent summary logic only and does not
include production model internals.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def safe_div(num: float, den: float) -> float:
    return float(num / den) if den else float("nan")


def binary_metrics(y_true: pd.Series, y_pred: pd.Series, prefix: str) -> Dict[str, float]:
    y = y_true.astype(int)
    p = y_pred.astype(int)
    tp = int(((p == 1) & (y == 1)).sum())
    fp = int(((p == 1) & (y == 0)).sum())
    tn = int(((p == 0) & (y == 0)).sum())
    fn = int(((p == 0) & (y == 1)).sum())
    return {
        f"{prefix}_tp": tp,
        f"{prefix}_fp": fp,
        f"{prefix}_tn": tn,
        f"{prefix}_fn": fn,
        f"{prefix}_sensitivity": safe_div(tp, tp + fn),
        f"{prefix}_specificity": safe_div(tn, tn + fp),
        f"{prefix}_false_positive_rate": safe_div(fp, fp + tn),
        f"{prefix}_ppv": safe_div(tp, tp + fp),
        f"{prefix}_npv": safe_div(tn, tn + fn),
    }


def summarise(data: pd.DataFrame, y_col: str, clinician_col: str, alert_col: str, operative_col: str | None) -> pd.DataFrame:
    if y_col not in data.columns or clinician_col not in data.columns or alert_col not in data.columns:
        raise ValueError(f"Required columns not found. Need {y_col}, {clinician_col}, {alert_col}. Available: {list(data.columns)}")

    y = data[y_col].astype(int)
    clinician = data[clinician_col].astype(int)
    realm = data[alert_col].astype(int)

    row: Dict[str, float | int | str] = {"n_patients": int(len(data)), "alert_column": alert_col}
    row.update(binary_metrics(y, clinician, "clinician"))
    row.update(binary_metrics(y, realm, "realm"))

    row["observed_false_positive_interventions"] = int(((clinician == 1) & (y == 0)).sum())
    row["observed_true_positive_interventions"] = int(((clinician == 1) & (y == 1)).sum())
    row["potentially_avoidable_false_positive_interventions"] = int(((clinician == 1) & (y == 0) & (realm == 0)).sum())
    row["retained_true_positive_interventions"] = int(((clinician == 1) & (y == 1) & (realm == 1)).sum())
    row["additional_asphyxia_detected"] = int(((clinician == 0) & (y == 1) & (realm == 1)).sum())
    row["potentially_missed_asphyxia"] = int(((y == 1) & (realm == 0)).sum())
    row["net_change_in_false_positive_alert_pathways_vs_clinician"] = int(row["realm_fp"] - row["clinician_fp"])

    out = pd.DataFrame([row])

    if operative_col and operative_col in data.columns:
        op_rows = []
        for mode, g in data.groupby(operative_col, dropna=False):
            yy = g[y_col].astype(int)
            cc = g[clinician_col].astype(int)
            rr = g[alert_col].astype(int)
            op_rows.append({
                "operative_mode": mode,
                "n": len(g),
                "clinician_fp": int(((cc == 1) & (yy == 0)).sum()),
                "realm_fp": int(((rr == 1) & (yy == 0)).sum()),
                "potentially_avoidable_fp": int(((cc == 1) & (yy == 0) & (rr == 0)).sum()),
                "additional_detected": int(((cc == 0) & (yy == 1) & (rr == 1)).sum()),
            })
        op_df = pd.DataFrame(op_rows)
        # Flatten operative rows as semicolon summaries to keep a single output file.
        out["operative_mode_summary"] = op_df.to_json(orient="records")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--y-col", default="y_true")
    parser.add_argument("--clinician-col", default="clinician_intervention")
    parser.add_argument("--alert-col", default="any_crossing_alert")
    parser.add_argument("--operative-col", default="operative_mode")
    args = parser.parse_args()

    data = read_table(args.input)
    out = summarise(data, args.y_col, args.clinician_col, args.alert_col, args.operative_col)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote intervention-impact summary to {args.output}")


if __name__ == "__main__":
    main()
