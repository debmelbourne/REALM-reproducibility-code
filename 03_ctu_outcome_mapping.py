#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Map public European/CTU-UHB fields to a constrained asphyxia outcome.

Default positive rule:
- 5-minute Apgar score < 5, OR
- umbilical arterial pH < 7.00, OR
- base excess <= -12 mmol/L, OR
- base deficit >= 12 mmol/L where a base-deficit field is supplied.

This script is for the public CTU-UHB / European dataset workflow. It is not the
Australian Delphi adjudication pipeline and does not use restricted Australian data.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable, Optional

import numpy as np
import pandas as pd


APGAR5_ALIASES = ["apgar5", "apgar_5", "apgar_5min", "apgar5min", "apgar_score_5min", "apgar_score_5"]
PH_ALIASES = ["ph", "arterial_ph", "ph_arterial", "umbilical_arterial_ph", "cord_ph", "pH"]
BASE_EXCESS_ALIASES = ["base_excess", "be", "baseexcess", "base_excess_mmol_l"]
BASE_DEFICIT_ALIASES = ["base_deficit", "bd", "bdecf", "base_deficit_mmol_l", "basedeficit"]


def read_table(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def normalise_name(name: str) -> str:
    return str(name).strip().lower().replace(" ", "_").replace("-", "_").replace(".", "_")


def find_column(df: pd.DataFrame, aliases: Iterable[str], explicit: Optional[str] = None) -> Optional[str]:
    if explicit and explicit in df.columns:
        return explicit
    normalised = {normalise_name(col): col for col in df.columns}
    for alias in aliases:
        key = normalise_name(alias)
        if key in normalised:
            return normalised[key]
    return None


def numeric_series(df: pd.DataFrame, col: Optional[str]) -> pd.Series:
    if col is None:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def map_outcome(
    df: pd.DataFrame,
    apgar5_col: Optional[str],
    ph_col: Optional[str],
    base_excess_col: Optional[str],
    base_deficit_col: Optional[str],
) -> pd.DataFrame:
    apgar5 = numeric_series(df, apgar5_col)
    ph = numeric_series(df, ph_col)
    base_excess = numeric_series(df, base_excess_col)
    base_deficit = numeric_series(df, base_deficit_col)

    apgar_rule = apgar5 < 5
    ph_rule = ph < 7.00
    be_rule = base_excess <= -12
    bd_rule = base_deficit >= 12

    outcome = (apgar_rule.fillna(False) | ph_rule.fillna(False) | be_rule.fillna(False) | bd_rule.fillna(False)).astype(int)

    out = df.copy()
    out["ctu_outcome_asphyxia"] = outcome
    out["ctu_outcome_reason"] = [
        ";".join(reason for reason, flag in [
            ("apgar5_lt_5", bool(a)),
            ("ph_lt_7_00", bool(p)),
            ("base_excess_le_minus_12", bool(be)),
            ("base_deficit_ge_12", bool(bd)),
        ] if flag) or "negative_or_unavailable"
        for a, p, be, bd in zip(apgar_rule.fillna(False), ph_rule.fillna(False), be_rule.fillna(False), bd_rule.fillna(False))
    ]
    out["mapping_apgar5_column"] = apgar5_col or "not_found"
    out["mapping_ph_column"] = ph_col or "not_found"
    out["mapping_base_excess_column"] = base_excess_col or "not_found"
    out["mapping_base_deficit_column"] = base_deficit_col or "not_found"
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--apgar5-col", default=None)
    parser.add_argument("--ph-col", default=None)
    parser.add_argument("--base-excess-col", default=None)
    parser.add_argument("--base-deficit-col", default=None)
    args = parser.parse_args()

    df = read_table(args.input)
    apgar5_col = find_column(df, APGAR5_ALIASES, args.apgar5_col)
    ph_col = find_column(df, PH_ALIASES, args.ph_col)
    base_excess_col = find_column(df, BASE_EXCESS_ALIASES, args.base_excess_col)
    base_deficit_col = find_column(df, BASE_DEFICIT_ALIASES, args.base_deficit_col)

    out = map_outcome(df, apgar5_col, ph_col, base_excess_col, base_deficit_col)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.suffix.lower() in {".xlsx", ".xls"}:
        out.to_excel(args.output, index=False)
    else:
        out.to_csv(args.output, index=False)
    print(f"Mapped CTU outcome for {len(out)} rows. Positives: {int(out['ctu_outcome_asphyxia'].sum())}. Output: {args.output}")


if __name__ == "__main__":
    main()
