from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import PROJECT_ROOT, ensure_dirs


DISCOVERY = "GSE43696"

LOCAL_GENE_SETS = {
    "TMS_final_signature": ["DUOX1", "BPIFB1", "CEACAM6", "CST1", "NOS2", "IL13RA2"],
    "classical_type2_epithelial": ["POSTN", "CLCA1", "SERPINB2"],
    "IL4_IL13_STAT6_axis": ["IL4R", "IL13RA1", "IL13RA2", "STAT6", "POSTN", "CLCA1", "SERPINB2", "CCL26"],
    "goblet_mucus_program": ["MUC5AC", "MUC5B", "MUC2", "SPDEF", "FOXA3", "AGR2", "TFF2", "TFF3", "FCGBP", "CST1"],
    "secretory_epithelial_immunity": ["BPIFB1", "BPIFA1", "PIGR", "LTF", "LCN2", "CEACAM5", "CEACAM6"],
    "epithelial_redox_nitric_oxide": ["DUOX1", "DUOX2", "NOS2", "CYBA", "NOX1", "SOD2", "GPX2"],
    "epithelial_remodeling_barrier": ["CDHR3", "COL17A1", "MUC1", "MUC4", "KRT8", "KRT18", "EPCAM"],
}


def high_low_ttest(expr: pd.DataFrame, scores: pd.DataFrame) -> pd.DataFrame:
    ds_scores = scores[scores["accession"] == DISCOVERY].copy()
    threshold = ds_scores["TMS"].median()
    high_ids = ds_scores.loc[ds_scores["TMS"] >= threshold, "sample_id"].tolist()
    low_ids = ds_scores.loc[ds_scores["TMS"] < threshold, "sample_id"].tolist()
    high_ids = [x for x in high_ids if x in expr.columns]
    low_ids = [x for x in low_ids if x in expr.columns]
    stat, pval = stats.ttest_ind(expr[high_ids].T, expr[low_ids].T, equal_var=False, nan_policy="omit")
    out = pd.DataFrame(
        {
            "gene_symbol": expr.index,
            "mean_high_TMS": expr[high_ids].mean(axis=1).to_numpy(),
            "mean_low_TMS": expr[low_ids].mean(axis=1).to_numpy(),
            "t_stat": stat,
            "p_value": pval,
            "n_high": len(high_ids),
            "n_low": len(low_ids),
        }
    )
    out["delta_high_low"] = out["mean_high_TMS"] - out["mean_low_TMS"]
    out["adj_p_value"] = multipletests(out["p_value"].fillna(1), method="fdr_bh")[1]
    return out.sort_values("t_stat", ascending=False)


def ora(de: pd.DataFrame, universe: set[str]) -> pd.DataFrame:
    top = set(de.loc[(de["p_value"] < 0.05) & (de["delta_high_low"] > 0), "gene_symbol"].str.upper())
    rows = []
    for name, genes in LOCAL_GENE_SETS.items():
        geneset = set(g.upper() for g in genes) & universe
        if not geneset:
            continue
        overlap = top & geneset
        p = stats.hypergeom.sf(len(overlap) - 1, len(universe), len(geneset), len(top)) if top else 1.0
        ranked = de[de["gene_symbol"].str.upper().isin(geneset)]
        rows.append(
            {
                "gene_set": name,
                "n_gene_set_in_universe": len(geneset),
                "n_top_up_genes": len(top),
                "n_overlap": len(overlap),
                "overlap_genes": ";".join(sorted(overlap)),
                "hypergeom_p_value": p,
                "mean_t_stat": ranked["t_stat"].mean(),
                "median_delta_high_low": ranked["delta_high_low"].median(),
            }
        )
    out = pd.DataFrame(rows)
    out["hypergeom_adj_p_value"] = multipletests(out["hypergeom_p_value"].fillna(1), method="fdr_bh")[1]
    return out.sort_values(["hypergeom_adj_p_value", "mean_t_stat"], ascending=[True, False])


def main() -> None:
    ensure_dirs()
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{DISCOVERY}_gene_expression.csv", index_col=0)
    expr.index = expr.index.str.upper()
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    de = high_low_ttest(expr, scores)
    de.to_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_vs_low_TMS_gene_statistics.csv", index=False)
    enrichment = ora(de, set(expr.index.str.upper()))
    enrichment.to_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment.csv", index=False)
    print(enrichment.to_string(index=False))


if __name__ == "__main__":
    main()
