#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Extract FHR signals from public CTU-UHB WFDB records.

The script writes one row per record with an FHR vector serialized as JSON.
It is intended for public CTU-UHB data and does not implement protected REALM
preprocessing, proprietary signal fusion, or Australian vendor extraction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Optional

import numpy as np
import pandas as pd


def choose_channel(signal_names: List[str], requested_channel: Optional[str]) -> int:
    names_lower = [str(name).lower() for name in signal_names]
    if requested_channel:
        requested = requested_channel.lower()
        for idx, name in enumerate(names_lower):
            if requested == name or requested in name:
                return idx
        raise ValueError(f"Requested channel '{requested_channel}' not found. Available channels: {signal_names}")
    for candidate in ["fhr", "fhr1", "fetal"]:
        for idx, name in enumerate(names_lower):
            if candidate in name:
                return idx
    return 0


def extract_records(input_dir: Path, channel: Optional[str], max_records: Optional[int]) -> pd.DataFrame:
    try:
        import wfdb  # type: ignore
    except ImportError as exc:
        raise ImportError("wfdb is required for CTU-UHB WFDB extraction. Install with `pip install wfdb`.") from exc

    record_stems = sorted(path.stem for path in input_dir.glob("*.hea"))
    if max_records is not None:
        record_stems = record_stems[:max_records]
    if not record_stems:
        raise FileNotFoundError(f"No .hea files found in {input_dir}")

    rows = []
    for stem in record_stems:
        record_path = input_dir / stem
        try:
            record = wfdb.rdrecord(str(record_path))
            channel_index = choose_channel(list(record.sig_name), channel)
            signal = np.asarray(record.p_signal[:, channel_index], dtype=float)
            rows.append({
                "record_name": stem,
                "fhr_channel_index": channel_index,
                "fhr_channel_name": record.sig_name[channel_index],
                "sample_rate_hz": float(record.fs),
                "n_samples": int(signal.size),
                "fhr_signal": json.dumps(signal.tolist()),
            })
            print(f"Processed {stem}")
        except Exception as exc:  # keep processing remaining public records
            rows.append({"record_name": stem, "error": str(exc)})
            print(f"Error processing {stem}: {exc}")
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Folder containing CTU-UHB WFDB .hea/.dat records")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV, Parquet, or XLSX file")
    parser.add_argument("--channel", default=None, help="Optional FHR channel name or substring; default chooses first FHR-like channel")
    parser.add_argument("--max-records", type=int, default=None, help="Optional limit for testing")
    args = parser.parse_args()

    df = extract_records(args.input_dir, args.channel, args.max_records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    suffix = args.output.suffix.lower()
    if suffix == ".parquet":
        df.to_parquet(args.output, index=False)
    elif suffix in {".xlsx", ".xls"}:
        df.to_excel(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)
    print(f"Wrote {len(df)} rows to {args.output}")


if __name__ == "__main__":
    main()
