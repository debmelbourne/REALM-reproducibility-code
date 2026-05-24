#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Extract public CTU-UHB clinical metadata from WFDB header comments.

This script is a public-data helper. It reads `.hea` files and extracts lines
beginning with `#`, following the common CTU-UHB/WFDB convention that clinical
metadata are stored in header comments.

It does not contain Australian hospital-system extraction code, vendor-specific
private extraction logic, or protected REALM preprocessing components.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List

import pandas as pd


def clean_key(raw_key: str) -> str:
    key = raw_key.strip().replace(".", "")
    key = re.sub(r"[()/:;,-]+", "_", key)
    key = re.sub(r"\s+", "_", key)
    key = re.sub(r"_+", "_", key)
    return key.strip("_") or "metadata"


def parse_header_comments(header_path: Path) -> Dict[str, str]:
    metadata: Dict[str, str] = {"record_name": header_path.stem}
    with header_path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("#"):
                continue
            text = line[1:].strip()
            if not text:
                continue
            # Most CTU header comments are of form: "Key value".
            parts = text.split(None, 1)
            if len(parts) == 1:
                metadata[clean_key(parts[0])] = ""
            else:
                key, value = parts
                metadata[clean_key(key)] = value.strip()
    return metadata


def extract_metadata(input_dir: Path) -> pd.DataFrame:
    header_files: List[Path] = sorted(input_dir.glob("*.hea"))
    if not header_files:
        raise FileNotFoundError(f"No .hea files found in {input_dir}")
    rows = [parse_header_comments(path) for path in header_files]
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", required=True, type=Path, help="Folder containing CTU-UHB .hea files")
    parser.add_argument("--output", required=True, type=Path, help="Output CSV or XLSX file")
    args = parser.parse_args()

    df = extract_metadata(args.input_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in {".xlsx", ".xls"}:
        df.to_excel(args.output, index=False)
    else:
        df.to_csv(args.output, index=False)
    print(f"Extracted {len(df)} records to {args.output}")


if __name__ == "__main__":
    main()
