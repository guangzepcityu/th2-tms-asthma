from __future__ import annotations

import json
import hashlib
import platform
import sys
from importlib import metadata
from pathlib import Path

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "config" / "datasets.yml"


DIRS = [
    "data_raw/geo",
    "data_raw/literature_gene_sets",
    "data_processed/expression",
    "data_processed/metadata",
    "data_processed/annotations",
    "data_processed/single_cell",
    "results/tables",
    "results/figures",
    "results/models",
    "results/qc",
    "results/enrichment",
    "logs",
    "manuscript",
]


def ensure_dirs() -> None:
    for rel in DIRS:
        (PROJECT_ROOT / rel).mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    with CONFIG_PATH.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def core_bulk_accessions() -> list[str]:
    return list(load_config()["core_bulk_datasets"].keys())


def single_cell_accessions() -> list[str]:
    return list(load_config()["single_cell_datasets"].keys())


def all_core_accessions() -> list[str]:
    return core_bulk_accessions() + single_cell_accessions()


def write_package_versions(path: Path) -> None:
    packages = [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "statsmodels",
        "matplotlib",
        "seaborn",
        "GEOparse",
        "mygene",
        "gseapy",
        "upsetplot",
    ]
    rows = []
    for package in packages:
        try:
            version = metadata.version(package)
        except metadata.PackageNotFoundError:
            version = "not_installed"
        rows.append({"package": package, "version": version})
    pd.DataFrame(rows).to_csv(path, index=False)


def write_session_info(path: Path) -> None:
    info = {
        "python": sys.version,
        "executable": sys.executable,
        "platform": platform.platform(),
        "project_root": str(PROJECT_ROOT),
    }
    path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def safe_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: Path, expected_sha256: str) -> str:
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ValueError(
            f"SHA256 mismatch for {path}: expected {expected_sha256}, got {actual}"
        )
    return actual


def update_file_manifest(records: list[dict], path: Path | None = None) -> None:
    manifest = path or (PROJECT_ROOT / "results/qc/download_file_manifest.csv")
    new = pd.DataFrame(records)
    if manifest.exists():
        old = pd.read_csv(manifest)
        if {"path", "sha256"}.issubset(old.columns) and {"path", "sha256"}.issubset(new.columns):
            old = old[~old["path"].astype(str).isin(new["path"].astype(str))]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values("path").to_csv(manifest, index=False)
