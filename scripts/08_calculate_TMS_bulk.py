from __future__ import annotations

import numpy as np
import pandas as pd

from common import PROJECT_ROOT, core_bulk_accessions, ensure_dirs, load_config


def zscore_by_gene(expr: pd.DataFrame) -> pd.DataFrame:
    return expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1).replace(0, np.nan), axis=0)


def score_dataset(accession: str, signature: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{accession}_gene_expression.csv", index_col=0)
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{accession}_metadata.csv")
    expr.index = expr.index.str.upper()
    sig = signature.copy()
    sig["gene_symbol"] = sig["gene_symbol"].str.upper()
    available = sig[sig["gene_symbol"].isin(expr.index)].copy()
    z = zscore_by_gene(expr.loc[available["gene_symbol"]])
    up_genes = available.loc[available["direction"] == "up", "gene_symbol"].tolist()
    down_genes = available.loc[available["direction"] == "down", "gene_symbol"].tolist()
    if up_genes and down_genes:
        tms = z.loc[up_genes].mean(axis=0) - z.loc[down_genes].mean(axis=0)
    else:
        tms = z.mean(axis=0)
    out = meta[["accession", "sample_id", "title", "inferred_group", "inferred_type2_label"]].copy()
    out = out[out["sample_id"].isin(tms.index)]
    out["TMS"] = out["sample_id"].map(tms)
    out["n_signature_genes_available"] = len(available)
    out["signature_completeness"] = len(available) / len(sig)
    info = {
        "accession": accession,
        "n_signature_genes": len(sig),
        "n_available": len(available),
        "signature_completeness": len(available) / len(sig),
        "signature_completeness_flag": "complete" if len(available) == len(sig) else ("partial_acceptable" if len(available) / len(sig) >= 0.8 else "partial_low"),
        "available_genes": ";".join(available["gene_symbol"]),
        "missing_genes": ";".join(sorted(set(sig["gene_symbol"]) - set(available["gene_symbol"]))),
    }
    return out, info


def main() -> None:
    ensure_dirs()
    signature = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")
    config = load_config()["core_bulk_datasets"]
    all_scores = []
    availability = []
    for accession in core_bulk_accessions():
        scores, info = score_dataset(accession, signature)
        info["dataset_role"] = config[accession]["role"]
        scores["dataset_role"] = config[accession]["role"]
        all_scores.append(scores)
        availability.append(info)
    pd.concat(all_scores, ignore_index=True).to_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv", index=False)
    pd.DataFrame(availability).to_csv(PROJECT_ROOT / "results/tables/TMS_available_signature_genes_by_dataset.csv", index=False)
    print(pd.DataFrame(availability).to_string(index=False))


if __name__ == "__main__":
    main()
