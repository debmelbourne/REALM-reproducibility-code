#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Convert 30-second risk streams into patient-level alerts and lead times.

This script operates on precomputed risk scores. It does not contain protected REALM
model code, feature extraction, calibration, or deployment internals.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def first_sustained_time(times: np.ndarray, above: np.ndarray, required_seconds: float, step_seconds: float) -> Optional[float]:
    required_points = max(1, int(np.ceil(required_seconds / step_seconds)))
    count = 0
    start_time: Optional[float] = None
    for t, flag in zip(times, above):
        if flag:
            if count == 0:
                start_time = float(t)
            count += 1
            if count >= required_points:
                return start_time
        else:
            count = 0
            start_time = None
    return None


def aggregate_alerts(
    data: pd.DataFrame,
    patient_col: str,
    time_col: str,
    risk_col: str,
    birth_time_col: str,
    threshold: float,
    step_seconds: float,
) -> pd.DataFrame:
    rows = []
    carry_cols = [col for col in ["cohort", "y_true", "clinician_intervention", "operative_mode"] if col in data.columns]
    for patient_id, group in data.groupby(patient_col, sort=False):
        group = group.sort_values(time_col)
        times = pd.to_numeric(group[time_col], errors="coerce").to_numpy(dtype=float)
        risks = pd.to_numeric(group[risk_col], errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(times) & np.isfinite(risks)
        times = times[valid]
        risks = risks[valid]
        if times.size == 0:
            continue
        above = risks >= threshold
        any_alert = bool(above.any())
        first_alert_time = float(times[np.argmax(above)]) if any_alert else np.nan
        sustained_5 = first_sustained_time(times, above, 5 * 60, step_seconds)
        sustained_10 = first_sustained_time(times, above, 10 * 60, step_seconds)
        birth_time = pd.to_numeric(group[birth_time_col], errors="coerce").dropna()
        birth_time_value = float(birth_time.iloc[0]) if not birth_time.empty else np.nan
        row = {
            "patient_id": patient_id,
            "threshold": threshold,
            "max_risk": float(np.nanmax(risks)),
            "any_crossing_alert": int(any_alert),
            "first_alert_time_sec": first_alert_time,
            "sustained_5min_alert": int(sustained_5 is not None),
            "first_sustained_5min_time_sec": sustained_5 if sustained_5 is not None else np.nan,
            "sustained_10min_alert": int(sustained_10 is not None),
            "first_sustained_10min_time_sec": sustained_10 if sustained_10 is not None else np.nan,
            "birth_time_sec": birth_time_value,
            "lead_time_sec": birth_time_value - first_alert_time if any_alert and np.isfinite(birth_time_value) else np.nan,
            "lead_time_min": (birth_time_value - first_alert_time) / 60.0 if any_alert and np.isfinite(birth_time_value) else np.nan,
            "n_timepoints": int(times.size),
        }
        for col in carry_cols:
            vals = group[col].dropna()
            row[col] = vals.iloc[0] if not vals.empty else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--patient-col", default="patient_id")
    parser.add_argument("--time-col", default="time_sec")
    parser.add_argument("--risk-col", default="risk_score")
    parser.add_argument("--birth-time-col", default="birth_time_sec")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--step-seconds", type=float, default=30.0)
    args = parser.parse_args()

    data = read_table(args.input)
    required = [args.patient_col, args.time_col, args.risk_col, args.birth_time_col]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Available columns: {list(data.columns)}")
    out = aggregate_alerts(data, args.patient_col, args.time_col, args.risk_col, args.birth_time_col, args.threshold, args.step_seconds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote patient-level alerts for {len(out)} patients to {args.output}")


if __name__ == "__main__":
    main()
