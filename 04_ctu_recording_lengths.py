#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Calculate CTU/public FHR recording durations from sample counts.

Duration is calculated as:
    duration_minutes = number_of_FHR_samples / sample_rate_hz / 60

The FHR signal can be stored as a JSON list, Python-like list string, or comma-separated string.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, List

import pandas as pd


NUMERIC_PATTERN = re.compile(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def count_numeric_samples(value: Any) -> int:
    if value is None or pd.isna(value):
        return 0
    if isinstance(value, (list, tuple)):
        return len(value)
    text = str(value).strip()
    if not text:
        return 0
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return len(parsed)
    except Exception:
        pass
    return len(NUMERIC_PATTERN.findall(text))


def summarise(record_level: pd.DataFrame) -> pd.DataFrame:
    duration = record_level["duration_minutes"]
    samples = record_level["fhr_sample_count"]
    summary = {
        "n_records": len(record_level),
        "mean_sample_count": samples.mean(),
        "sd_sample_count": samples.std(ddof=1),
        "median_sample_count": samples.median(),
        "q1_sample_count": samples.quantile(0.25),
        "q3_sample_count": samples.quantile(0.75),
        "mean_duration_minutes": duration.mean(),
        "sd_duration_minutes": duration.std(ddof=1),
        "median_duration_minutes": duration.median(),
        "q1_duration_minutes": duration.quantile(0.25),
        "q3_duration_minutes": duration.quantile(0.75),
        "min_duration_minutes": duration.min(),
        "max_duration_minutes": duration.max(),
    }
    return pd.DataFrame([summary])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="CSV/XLSX/Parquet with one row per recording")
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--fhr-column", default="fhr_signal")
    parser.add_argument("--record-id-column", default="record_name")
    parser.add_argument("--sample-rate-hz", type=float, default=4.0)
    args = parser.parse_args()

    data = read_table(args.input)
    if args.fhr_column not in data.columns:
        raise ValueError(f"FHR column '{args.fhr_column}' not found. Columns: {list(data.columns)}")
    if args.record_id_column not in data.columns:
        data[args.record_id_column] = range(1, len(data) + 1)

    records: List[dict] = []
    for _, row in data.iterrows():
        sample_count = count_numeric_samples(row[args.fhr_column])
        duration_seconds = sample_count / args.sample_rate_hz
        records.append({
            "record_id": row[args.record_id_column],
            "fhr_sample_count": sample_count,
            "duration_seconds": duration_seconds,
            "duration_minutes": duration_seconds / 60.0,
            "sample_rate_hz": args.sample_rate_hz,
            "stored_fhr_character_count": len(str(row[args.fhr_column])),
            "reaches_excel_cell_limit": len(str(row[args.fhr_column])) >= 32767,
        })

    record_level = pd.DataFrame(records)
    summary = summarise(record_level)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    record_path = args.output_dir / "recording_lengths_by_record.csv"
    summary_path = args.output_dir / "recording_length_summary.csv"
    record_level.to_csv(record_path, index=False)
    summary.to_csv(summary_path, index=False)
    print(f"Wrote {record_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
