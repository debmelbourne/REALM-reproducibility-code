#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-3-Clause
"""Write a reproducibility manifest for public release runs."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
import time
from pathlib import Path
from typing import Dict, List


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--inputs", nargs="*", default=[], help="Optional input files to hash")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    packages = [
        "numpy", "pandas", "scipy", "scikit-learn", "matplotlib", "openpyxl", "joblib", "wfdb", "shap", "psutil"
    ]
    manifest: Dict[str, object] = {
        "created_unix_time": time.time(),
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "python_version": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "machine": platform.machine(),
        "hostname_redacted": socket.gethostname().split(".")[0][:12],
        "command_line": sys.argv,
        "random_seed": args.seed,
        "package_versions": {pkg: package_version(pkg) for pkg in packages},
        "environment_note": "Public/reviewer support package only; not production REALM deployment manifest.",
    }
    input_hashes: List[dict] = []
    for raw in args.inputs:
        path = Path(raw)
        if path.exists() and path.is_file():
            input_hashes.append({"file": path.name, "sha256": sha256_file(path), "size_bytes": path.stat().st_size})
    manifest["input_hashes"] = input_hashes

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote manifest to {args.out}")


if __name__ == "__main__":
    main()
