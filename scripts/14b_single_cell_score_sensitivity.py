from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from common import PROJECT_ROOT, ensure_dirs


H5AD_PATH = PROJECT_ROOT / "data_processed/single_cell/GSE193816_AEC_data.h5ad"

SCORES = {
    "selected_TMS": None,
    "classical_type2": ["POSTN", "CLCA1", "SERPINB2"],
    "mucus_goblet": ["MUC5AC", "MUC5B", "MUC2", "SPDEF", "FOXA3", "AGR2", "TFF2", "TFF3", "FCGBP"],
    "type2_mucus_curated": [
        "POSTN",
        "CLCA1",
        "SERPINB2",
        "ALOX15",
        "CCL26",
        "MUC5AC",
        "MUC5B",
        "SPDEF",
        "AGR2",
        "TFF3",
        "FCGBP",
        "NOS2",
    ],
}


def choose_celltype_column(obs: pd.DataFrame) -> str:
    if "annotation" in obs.columns:
        return "annotation"
    for c in obs.columns:
        if "cell" in c.lower() and ("type" in c.lower() or "annotation" in c.lower()):
            return c
    return obs.columns[0]


def matrix_for_genes(adata: ad.AnnData, genes: list[str]) -> pd.DataFrame:
    var_names = pd.Index([str(x).upper() for x in adata.var_names])
    available = [g for g in genes if g in set(var_names)]
    idx = [var_names.get_loc(g) for g in available]
    X = adata[:, idx].X
    if sparse.issparse(X):
        X = X.toarray()
    return pd.DataFrame(X, columns=available, index=adata.obs_names)


def zscore_columns(df: pd.DataFrame) -> pd.DataFrame:
    return (df - df.mean(axis=0)) / df.std(axis=0).replace(0, np.nan)


def main() -> None:
    ensure_dirs()
    adata = ad.read_h5ad(H5AD_PATH)
    obs = adata.obs.copy()
    obs["chosen_celltype"] = obs[choose_celltype_column(obs)].astype(str)

    selected = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")
    SCORES["selected_TMS"] = selected["gene_symbol"].str.upper().tolist()

    availability_rows = []
    summary_rows = []
    per_cell = obs[["chosen_celltype"]].copy()

    for score_name, genes in SCORES.items():
        genes = [g.upper() for g in genes]
        expr = matrix_for_genes(adata, genes)
        score = zscore_columns(expr).mean(axis=1)
        per_cell[score_name] = score
        availability_rows.append(
            {
                "score_name": score_name,
                "n_genes_defined": len(genes),
                "n_genes_available": expr.shape[1],
                "available_genes": ";".join(expr.columns),
                "missing_genes": ";".join(sorted(set(genes) - set(expr.columns))),
            }
        )
        tmp = (
            per_cell.groupby("chosen_celltype")[score_name]
            .agg(["count", "median", "mean"])
            .sort_values("median", ascending=False)
            .reset_index()
        )
        tmp.insert(0, "score_name", score_name)
        summary_rows.append(tmp)

    pd.DataFrame(availability_rows).to_csv(
        PROJECT_ROOT / "results/tables/GSE193816_score_sensitivity_gene_availability.csv",
        index=False,
    )
    summary = pd.concat(summary_rows, ignore_index=True)
    summary.to_csv(PROJECT_ROOT / "results/tables/GSE193816_score_sensitivity_by_celltype.csv", index=False)
    per_cell.to_csv(PROJECT_ROOT / "results/tables/GSE193816_per_cell_score_sensitivity.csv")
    for score_name in SCORES:
        print("\n==", score_name, "==")
        print(summary[summary["score_name"] == score_name].head(10).to_string(index=False))


if __name__ == "__main__":
    main()
