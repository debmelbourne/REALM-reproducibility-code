#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Calculate FHR dropout / signal-quality summaries for public CTU/extracted data.

Dropout is defined here as samples that are missing, non-finite, or equal to a specified
sentinel value such as 0. This transparent calculation is intended for public CTU-UHB
or user-supplied public data and is not a protected REALM preprocessing pipeline.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any, List

import numpy as np
import pandas as pd


NUMERIC_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?|nan|NaN|None|null")


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def parse_signal(value: Any) -> List[float]:
    if value is None or pd.isna(value):
        return []
    if isinstance(value, (list, tuple, np.ndarray)):
        return [float(x) if x is not None else math.nan for x in value]
    text = str(value).strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [float(x) if x is not None else math.nan for x in parsed]
    except Exception:
        pass
    out: List[float] = []
    for token in NUMERIC_PATTERN.findall(text):
        if token.lower() in {"nan", "none", "null"}:
            out.append(math.nan)
        else:
            try:
                out.append(float(token))
            except ValueError:
                out.append(math.nan)
    return out


def dropout_summary(signal: List[float], dropout_value: float, sample_rate_hz: float) -> dict:
    arr = np.asarray(signal, dtype=float)
    n = int(arr.size)
    if n == 0:
        return {
            "n_samples": 0,
            "valid_sample_count": 0,
            "dropout_sample_count": 0,
            "dropout_percentage": np.nan,
            "usable_minutes": 0.0,
        }
    finite = np.isfinite(arr)
    dropout_mask = (~finite) | (arr == dropout_value)
    valid_count = int((~dropout_mask).sum())
    dropout_count = int(dropout_mask.sum())
    return {
        "n_samples": n,
        "valid_sample_count": valid_count,
        "dropout_sample_count": dropout_count,
        "dropout_percentage": 100.0 * dropout_count / n,
        "usable_minutes": valid_count / sample_rate_hz / 60.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--fhr-column", default="fhr_signal")
    parser.add_argument("--record-id-column", default="record_name")
    parser.add_argument("--dropout-value", type=float, default=0.0)
    parser.add_argument("--sample-rate-hz", type=float, default=4.0)
    parser.add_argument("--high-dropout-threshold", type=float, default=90.0, help="High dropout flag threshold in percent")
    parser.add_argument("--min-usable-minutes", type=float, default=15.0)
    args = parser.parse_args()

    data = read_table(args.input)
    if args.fhr_column not in data.columns:
        raise ValueError(f"FHR column '{args.fhr_column}' not found. Columns: {list(data.columns)}")
    if args.record_id_column not in data.columns:
        data[args.record_id_column] = range(1, len(data) + 1)

    rows = []
    for _, row in data.iterrows():
        signal = parse_signal(row[args.fhr_column])
        stats = dropout_summary(signal, args.dropout_value, args.sample_rate_hz)
        stats["record_id"] = row[args.record_id_column]
        stats["high_dropout_flag"] = bool(pd.notna(stats["dropout_percentage"]) and stats["dropout_percentage"] > args.high_dropout_threshold)
        stats["meets_min_usable_duration"] = bool(stats["usable_minutes"] >= args.min_usable_minutes)
        rows.append(stats)

    out = pd.DataFrame(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)
    print(f"Wrote dropout summary for {len(out)} records to {args.output}")


if __name__ == "__main__":
    main()
