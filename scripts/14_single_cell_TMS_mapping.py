from __future__ import annotations

import gzip
import shutil
from pathlib import Path
from urllib.request import urlretrieve

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse, stats

from common import PROJECT_ROOT, ensure_dirs, sha256_file, update_file_manifest, verify_sha256


URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE193nnn/GSE193816/suppl/GSE193816_AEC_data.h5ad.gz"
GZ_PATH = PROJECT_ROOT / "data_raw/geo/GSE193816/GSE193816_AEC_data.h5ad.gz"
H5AD_PATH = PROJECT_ROOT / "data_processed/single_cell/GSE193816_AEC_data.h5ad"
GZ_SHA256 = "a1bffcbc9f6556bfe2d5eaec44a3ece41424a61f63a58d2c5ce02b2686bbcfb2"
H5AD_SHA256 = "942a09395b3281db8be626557ed91fea08bbee2ff735b8c94eb464272378fe80"


def download_and_unzip() -> None:
    GZ_PATH.parent.mkdir(parents=True, exist_ok=True)
    H5AD_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not GZ_PATH.exists():
        print(f"Downloading {URL}")
        urlretrieve(URL, GZ_PATH)
    with gzip.open(GZ_PATH, "rb") as src:
        src.read(1024)
    gz_sha256 = verify_sha256(GZ_PATH, GZ_SHA256)
    manifest_records = [
        {
            "dataset": "GSE193816",
            "file_type": "supplementary_aec_h5ad_gzip",
            "url": URL,
            "path": str(GZ_PATH),
            "size_bytes": GZ_PATH.stat().st_size,
            "sha256": gz_sha256,
            "integrity_note": "expected sha256 verified; gzip header/read check passed",
        }
    ]
    if not H5AD_PATH.exists():
        print(f"Decompressing {GZ_PATH}")
        with gzip.open(GZ_PATH, "rb") as src, H5AD_PATH.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    h5ad_sha256 = verify_sha256(H5AD_PATH, H5AD_SHA256)
    manifest_records.append(
        {
            "dataset": "GSE193816",
            "file_type": "decompressed_aec_h5ad",
            "url": URL,
            "path": str(H5AD_PATH),
            "size_bytes": H5AD_PATH.stat().st_size,
            "sha256": h5ad_sha256,
            "integrity_note": "expected sha256 verified after decompression",
        }
    )
    update_file_manifest(manifest_records)


def get_matrix(adata: ad.AnnData, genes: list[str]) -> pd.DataFrame:
    var_names = pd.Index([str(x).upper() for x in adata.var_names])
    available = [g for g in genes if g in set(var_names)]
    idx = [var_names.get_loc(g) for g in available]
    X = adata[:, idx].X
    if sparse.issparse(X):
        X = X.toarray()
    df = pd.DataFrame(X, columns=available, index=adata.obs_names)
    return df


def zscore_columns(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean(axis=0)) / df.std(axis=0).replace(0, np.nan)


def choose_celltype_column(obs: pd.DataFrame) -> str:
    candidates = [
        "cell_type",
        "celltype",
        "cell type",
        "CellType",
        "annotation",
        "annotations",
        "subcluster",
        "leiden",
    ]
    lower = {c.lower(): c for c in obs.columns}
    for c in candidates:
        if c.lower() in lower:
            return lower[c.lower()]
    for c in obs.columns:
        if "cell" in c.lower() and ("type" in c.lower() or "annotation" in c.lower()):
            return c
    return obs.columns[0]


def main() -> None:
    ensure_dirs()
    download_and_unzip()
    adata = ad.read_h5ad(H5AD_PATH)
    sig = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")
    sig["gene_symbol"] = sig["gene_symbol"].str.upper()
    expr = get_matrix(adata, sig["gene_symbol"].tolist())
    z = zscore_columns(expr)
    up = sig.loc[sig["direction"] == "up", "gene_symbol"].tolist()
    down = sig.loc[sig["direction"] == "down", "gene_symbol"].tolist()
    up = [g for g in up if g in z.columns]
    down = [g for g in down if g in z.columns]
    if up and down:
        score = z[up].mean(axis=1) - z[down].mean(axis=1)
    else:
        score = z.mean(axis=1)

    obs = adata.obs.copy()
    obs["TMS"] = score.reindex(obs.index)
    celltype_col = choose_celltype_column(obs)
    obs["chosen_celltype"] = obs[celltype_col].astype(str)

    celltype_summary = (
        obs.groupby("chosen_celltype")["TMS"]
        .agg(["count", "median", "mean"])
        .sort_values("median", ascending=False)
        .reset_index()
    )
    celltype_summary.to_csv(PROJECT_ROOT / "results/tables/GSE193816_TMS_by_celltype.csv", index=False)

    gene_summary = []
    for gene in expr.columns:
        tmp = obs[["chosen_celltype"]].copy()
        tmp[gene] = expr[gene].to_numpy()
        med = tmp.groupby("chosen_celltype")[gene].median().reset_index()
        med["gene_symbol"] = gene
        gene_summary.append(med.rename(columns={gene: "median_expression"}))
    pd.concat(gene_summary, ignore_index=True).to_csv(
        PROJECT_ROOT / "results/tables/GSE193816_signature_gene_expression_by_celltype.csv",
        index=False,
    )

    metadata = pd.DataFrame(
        {
            "n_cells": [adata.n_obs],
            "n_genes": [adata.n_vars],
            "celltype_column_used": [celltype_col],
            "signature_genes_available": [";".join(expr.columns)],
            "signature_genes_missing": [";".join(sorted(set(sig["gene_symbol"]) - set(expr.columns)))],
        }
    )
    metadata.to_csv(PROJECT_ROOT / "results/qc/GSE193816_single_cell_summary.csv", index=False)

    print(metadata.to_string(index=False))
    print(celltype_summary.head(20).to_string(index=False))


if __name__ == "__main__":
    main()
