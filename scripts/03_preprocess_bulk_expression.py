from __future__ import annotations

import argparse
import gzip
from urllib.request import urlretrieve
import re
from pathlib import Path

import GEOparse
import mygene
import numpy as np
import pandas as pd

from common import (
    PROJECT_ROOT,
    core_bulk_accessions,
    ensure_dirs,
    update_file_manifest,
    verify_sha256,
)


SYMBOL_COLUMNS = [
    "Gene Symbol",
    "GENE_SYMBOL",
    "Gene symbol",
    "gene_symbol",
    "Symbol",
    "SYMBOL",
    "gene_assignment",
]

ENTREZ_COLUMNS = ["ENTREZ_GENE_ID", "Entrez Gene", "ENTREZID", "Gene ID", "GENE_ID", "SPOT_ID"]
GSE152004_URL = "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE152nnn/GSE152004/suppl/GSE152004_695_expr_norm.txt.gz"
GSE152004_SHA256 = "bd28c0c5776020504c538a7d3d8dfe49414ab45162c51ca1c4dd77fd1c7d5b11"


def update_summary(path: Path, rows: list[dict], key: str = "accession") -> None:
    new = pd.DataFrame(rows)
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old[key].astype(str).isin(new[key].astype(str))]
        new = pd.concat([old, new], ignore_index=True)
    new.sort_values(key).to_csv(path, index=False)


def find_soft(accession: str) -> Path:
    folder = PROJECT_ROOT / "data_raw" / "geo" / accession
    matches = sorted(folder.glob("*family.soft.gz")) + sorted(folder.glob("*.soft.gz"))
    if not matches:
        raise FileNotFoundError(f"No SOFT file found for {accession} in {folder}")
    return matches[0]


def first_nonempty_symbol(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text in {"---", "NA", "nan"}:
        return None
    parts = re.split(r"\s*///\s*|\s*//\s*|\s*;\s*|\s*,\s*", text)
    for part in parts:
        token = part.strip()
        if token and re.match(r"^[A-Za-z0-9_.-]+$", token):
            return token.upper()
    return None


def map_entrez_to_symbol(ids: list[str]) -> dict[str, str]:
    mg = mygene.MyGeneInfo()
    query_ids = sorted({str(x).strip() for x in ids if str(x).strip() and str(x) != "nan"})
    if not query_ids:
        return {}
    result = mg.querymany(query_ids, scopes="entrezgene", fields="symbol", species="human", as_dataframe=True)
    mapping = {}
    if isinstance(result, pd.DataFrame) and "symbol" in result.columns:
        for idx, row in result.iterrows():
            if pd.notna(row.get("symbol")):
                mapping[str(idx)] = str(row["symbol"]).upper()
    return mapping


def platform_annotation(gse) -> pd.DataFrame:
    if not gse.gpls:
        raise ValueError("No platform annotation embedded in GSE object")
    gpl = next(iter(gse.gpls.values()))
    table = gpl.table.copy()
    if "ID" not in table.columns:
        table = table.reset_index().rename(columns={"index": "ID"})
    table["probe_id"] = table["ID"].astype(str)

    symbol_col = next((c for c in SYMBOL_COLUMNS if c in table.columns), None)
    entrez_col = next((c for c in ENTREZ_COLUMNS if c in table.columns), None)

    if symbol_col:
        table["gene_symbol"] = table[symbol_col].map(first_nonempty_symbol)
    elif entrez_col:
        raw_ids = table[entrez_col].astype(str).map(lambda x: re.split(r"\s*///\s*|\s*;\s*|\s*,\s*", x)[0])
        mapping = map_entrez_to_symbol(raw_ids.tolist())
        table["gene_symbol"] = raw_ids.map(mapping)
    else:
        possible = ", ".join(table.columns[:25])
        raise ValueError(f"No gene symbol or Entrez annotation column found. First columns: {possible}")

    return table[["probe_id", "gene_symbol"]].dropna().drop_duplicates()


def expression_matrix(gse) -> pd.DataFrame:
    expr = gse.pivot_samples("VALUE")
    expr.index = expr.index.astype(str)
    expr = expr.apply(pd.to_numeric, errors="coerce")
    values = expr.to_numpy(dtype=float)
    if np.nanpercentile(values, 99) > 100:
        expr = np.log2(expr + 1)
    return expr


def preprocess(accession: str) -> dict:
    if accession == "GSE152004":
        return preprocess_gse152004()
    gse = GEOparse.get_GEO(filepath=str(find_soft(accession)))
    expr = expression_matrix(gse)
    annot = platform_annotation(gse)
    merged = expr.merge(annot, left_index=True, right_on="probe_id", how="inner")
    gene_expr = (
        merged.drop(columns=["probe_id"])
        .groupby("gene_symbol", as_index=True)
        .mean(numeric_only=True)
        .sort_index()
    )
    out = PROJECT_ROOT / f"data_processed/expression/{accession}_gene_expression.csv"
    gene_expr.to_csv(out)
    return {
        "accession": accession,
        "n_samples": gene_expr.shape[1],
        "n_genes": gene_expr.shape[0],
        "n_probes_input": expr.shape[0],
        "n_annotated_probes": annot["probe_id"].nunique(),
        "output": str(out),
    }


def preprocess_gse152004() -> dict:
    accession = "GSE152004"
    path = PROJECT_ROOT / "data_raw/geo/GSE152004/GSE152004_695_expr_norm.txt.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        urlretrieve(GSE152004_URL, path)
    with gzip.open(path, "rb") as handle:
        handle.read(1024)
    file_sha256 = verify_sha256(path, GSE152004_SHA256)
    update_file_manifest(
        [
            {
                "dataset": accession,
                "file_type": "supplementary_normalized_expression",
                "url": GSE152004_URL,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": file_sha256,
                "integrity_note": "expected sha256 verified; gzip header/read check passed",
            }
        ]
    )

    expr = pd.read_csv(path, sep="\t", index_col=0)
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr.index = expr.index.astype(str).str.upper()
    expr = expr.groupby(expr.index).mean(numeric_only=True)
    if np.nanpercentile(expr.to_numpy(dtype=float), 99) > 100:
        expr = np.log2(expr + 1)

    meta_path = PROJECT_ROOT / "data_processed/metadata/GSE152004_metadata.csv"
    if meta_path.exists():
        meta = pd.read_csv(meta_path)
        title_to_gsm = dict(zip(meta["title"].astype(str), meta["sample_id"].astype(str)))
        expr = expr.rename(columns={c: title_to_gsm.get(str(c), c) for c in expr.columns})

    out = PROJECT_ROOT / f"data_processed/expression/{accession}_gene_expression.csv"
    expr.to_csv(out)
    return {
        "accession": accession,
        "n_samples": expr.shape[1],
        "n_genes": expr.shape[0],
        "n_probes_input": expr.shape[0],
        "n_annotated_probes": expr.shape[0],
        "output": str(out),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="*", default=core_bulk_accessions())
    args = parser.parse_args()

    ensure_dirs()
    rows = []
    for accession in args.datasets:
        print(f"Preprocessing expression for {accession}")
        rows.append(preprocess(accession))
    update_summary(PROJECT_ROOT / "results/qc/expression_preprocessing_summary.csv", rows)
    print("Wrote gene-level expression matrices")


if __name__ == "__main__":
    main()
