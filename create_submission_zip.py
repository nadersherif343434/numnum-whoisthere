"""Creates an optimized submission ZIP strictly under 50 MB.

Explicitly excludes:
  - All datasets (data/, dataset/, datasets/, *.csv, *.npz, *.idx*-ubyte, *.gz)
  - All downloaded/trained model files (models/, weights/, checkpoints/, *.joblib, *.h5, *.keras, *.pt, *.pth, *.onnx, *.pb, *.ckpt, *.safetensors, *.pkl)
  - Dependencies, VCS & caches (node_modules/, .git/, venv/, .venv/, __pycache__/, .next/, dist/, build/, .cache/, *.zip)
"""
from __future__ import annotations

import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT_ZIP = ROOT / "NumNum_Liquid_Glass_Studio_Submission.zip"

EXCLUDED_DIRS = {
    ".git",
    "__pycache__",
    "node_modules",
    "venv",
    ".venv",
    ".next",
    "dist",
    "build",
    ".cache",
    "data",
    "dataset",
    "datasets",
    "models",
    "weights",
    "checkpoints",
    "artifacts_quick",
}

EXCLUDED_EXTS = {
    ".zip",
    ".pyc",
    ".pyo",
    ".csv",
    ".npz",
    ".joblib",
    ".h5",
    ".keras",
    ".pt",
    ".pth",
    ".onnx",
    ".pb",
    ".ckpt",
    ".safetensors",
    ".pkl",
    ".gz",
    ".env",
}

EXCLUDED_NAME_SUBSTRINGS = ("idx1-ubyte", "idx3-ubyte")


def should_exclude(path: Path) -> bool:
    rel_parts = set(path.relative_to(ROOT).parts[:-1])
    if rel_parts & EXCLUDED_DIRS:
        return True
    name_low = path.name.lower()
    if path.suffix.lower() in EXCLUDED_EXTS:
        return True
    if any(tok in name_low for tok in EXCLUDED_NAME_SUBSTRINGS):
        return True
    if name_low in {".ds_store", "thumbs.db", "static_bundle.json"}:
        return True
    return False


def main() -> None:
    if OUT_ZIP.exists():
        OUT_ZIP.unlink()

    included = 0
    with zipfile.ZipFile(OUT_ZIP, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for dirpath, dirnames, filenames in os.walk(ROOT):
            dirnames[:] = [d for d in dirnames if d not in EXCLUDED_DIRS]
            for fn in filenames:
                fp = Path(dirpath) / fn
                if fp == OUT_ZIP or should_exclude(fp):
                    continue
                zf.write(fp, arcname=fp.relative_to(ROOT))
                included += 1

    size_mb = OUT_ZIP.stat().st_size / (1024 * 1024)
    print(f"ZIP CREATED: {OUT_ZIP}")
    print(f"FILES INCLUDED: {included}")
    print(f"FINAL SIZE: {size_mb:.2f} MB (limit: 50.00 MB)")
    assert size_mb < 50.0, f"ZIP exceeded 50 MB: {size_mb:.2f} MB"
    print("STATUS: VERIFIED UNDER 50 MB")


if __name__ == "__main__":
    main()
