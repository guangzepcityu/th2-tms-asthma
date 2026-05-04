from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import PROJECT_ROOT, core_bulk_accessions, ensure_dirs, load_config
from scripts_compat import EXPECTED_DOWNLOAD_HASHES  # noqa: F401  # keeps script numbering audit-friendly imports stable


STABILITY_THRESHOLD = 0.70
DISCOVERY = "GSE43696"
PRIMARY_COMPARISONS = {
    "GSE43696": ("severe_asthma", "mild_moderate_asthma"),
    "GSE63142": ("severe_asthma", "mild_moderate_asthma"),
    "GSE76226": ("severe_asthma", "mild_moderate_asthma"),
    "GSE41861": ("severe_asthma", "mild_moderate_asthma"),
    "GSE67472": ("type2_high", "type2_low"),
    "GSE4302": ("asthma_unspecified", "control"),
    "GSE152004": ("asthma_unspecified", "control"),
}
LOCAL_GENE_SETS = {
    "classical_type2_epithelial": ["POSTN", "CLCA1", "SERPINB2"],
    "IL4_IL13_STAT6_axis": ["IL4R", "IL13RA1", "IL13RA2", "STAT6", "POSTN", "CLCA1", "SERPINB2", "CCL26"],
    "goblet_mucus_program": ["MUC5AC", "MUC5B", "MUC2", "SPDEF", "FOXA3", "AGR2", "TFF2", "TFF3", "FCGBP", "CST1"],
    "secretory_epithelial_immunity": ["BPIFB1", "BPIFA1", "PIGR", "LTF", "LCN2", "CEACAM5", "CEACAM6"],
    "epithelial_redox_nitric_oxide": ["DUOX1", "DUOX2", "NOS2", "CYBA", "NOX1", "SOD2", "GPX2"],
    "epithelial_remodeling_barrier": ["CDHR3", "COL17A1", "MUC1", "MUC4", "KRT8", "KRT18", "EPCAM"],
}


def zscore_by_gene(expr: pd.DataFrame) -> pd.DataFrame:
    return expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1).replace(0, np.nan), axis=0)


def strict_signature() -> pd.DataFrame:
    selection = pd.read_csv(PROJECT_ROOT / "results/tables/signature_gene_selection_frequency.csv")
    strict = selection[(selection["log2FC"] > 0) & (selection["selection_frequency"] >= STABILITY_THRESHOLD)].copy()
    strict = strict.sort_values(["selection_frequency", "priority_score"], ascending=[False, False])
    strict["sensitivity_strategy"] = f"upregulated genes with selection_frequency >= {STABILITY_THRESHOLD:.2f}"
    return strict[
        [
            "gene_symbol",
            "sensitivity_strategy",
            "selection_frequency",
            "mean_l1_coefficient",
            "log2FC",
            "p_value",
            "adj_p_value",
        ]
    ]


def score_dataset(accession: str, genes: list[str]) -> tuple[pd.DataFrame, dict]:
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{accession}_gene_expression.csv", index_col=0)
    expr.index = expr.index.str.upper()
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{accession}_metadata.csv")
    available = [gene for gene in genes if gene in expr.index]
    z = zscore_by_gene(expr.loc[available])
    score = z.mean(axis=0)
    out = meta[["accession", "sample_id", "title", "inferred_group", "inferred_type2_label"]].copy()
    out = out[out["sample_id"].isin(score.index)].copy()
    out["strict_TMS"] = out["sample_id"].map(score)
    out["n_strict_genes_available"] = len(available)
    out["strict_signature_completeness"] = len(available) / len(genes) if genes else 0
    info = {
        "accession": accession,
        "n_strict_genes": len(genes),
        "n_available": len(available),
        "strict_signature_completeness": len(available) / len(genes) if genes else 0,
        "available_genes": ";".join(available),
        "missing_genes": ";".join(sorted(set(genes) - set(available))),
    }
    return out, info


def strict_validation(strict: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    genes = strict["gene_symbol"].str.upper().tolist()
    config = load_config()["core_bulk_datasets"]
    score_rows = []
    availability_rows = []
    test_rows = []
    for accession in core_bulk_accessions():
        scores, info = score_dataset(accession, genes)
        role = config[accession]["role"]
        scores["dataset_role"] = role
        info["dataset_role"] = role
        score_rows.append(scores)
        availability_rows.append(info)
        group_a, group_b = PRIMARY_COMPARISONS[accession]
        a = scores.loc[scores["inferred_group"] == group_a, "strict_TMS"].dropna()
        b = scores.loc[scores["inferred_group"] == group_b, "strict_TMS"].dropna()
        if len(a) < 3 or len(b) < 3:
            continue
        p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
        test_rows.append(
            {
                "accession": accession,
                "dataset_role": role,
                "comparison": f"{group_a}_vs_{group_b}",
                "group_a": group_a,
                "group_b": group_b,
                "n_a": len(a),
                "n_b": len(b),
                "median_a": a.median(),
                "median_b": b.median(),
                "delta_median": a.median() - b.median(),
                "p_value": p,
                "n_strict_genes_available": info["n_available"],
                "strict_signature_completeness": info["strict_signature_completeness"],
            }
        )
    return pd.concat(score_rows, ignore_index=True), pd.DataFrame(availability_rows), pd.DataFrame(test_rows)


def non_circular_enrichment(signature_genes: set[str]) -> pd.DataFrame:
    de = pd.read_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_vs_low_TMS_gene_statistics.csv")
    de["gene_symbol"] = de["gene_symbol"].str.upper()
    universe = set(de["gene_symbol"]) - signature_genes
    top = set(de.loc[(de["p_value"] < 0.05) & (de["delta_high_low"] > 0), "gene_symbol"]) - signature_genes
    rows = []
    for name, genes in LOCAL_GENE_SETS.items():
        geneset = (set(g.upper() for g in genes) - signature_genes) & universe
        overlap = top & geneset
        p = stats.hypergeom.sf(len(overlap) - 1, len(universe), len(geneset), len(top)) if top and geneset else 1.0
        ranked = de[de["gene_symbol"].isin(geneset)]
        rows.append(
            {
                "gene_set": name,
                "n_gene_set_in_non_tms_universe": len(geneset),
                "n_top_up_non_tms_genes": len(top),
                "n_overlap": len(overlap),
                "overlap_genes": ";".join(sorted(overlap)),
                "hypergeom_p_value": p,
                "mean_t_stat": ranked["t_stat"].mean(),
                "median_delta_high_low": ranked["delta_high_low"].median(),
                "excluded_tms_genes": ";".join(sorted(signature_genes)),
            }
        )
    out = pd.DataFrame(rows)
    out["hypergeom_adj_p_value"] = multipletests(out["hypergeom_p_value"].fillna(1), method="fdr_bh")[1]
    return out.sort_values(["hypergeom_adj_p_value", "mean_t_stat"], ascending=[True, False])


def main() -> None:
    ensure_dirs()
    strict = strict_signature()
    strict.to_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_signature_genes.csv", index=False)
    scores, availability, tests = strict_validation(strict)
    scores.to_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_scores_all_bulk_cohorts.csv", index=False)
    availability.to_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_available_genes_by_dataset.csv", index=False)
    tests.to_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_primary_tests.csv", index=False)

    final = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")
    signature_genes = set(final["gene_symbol"].str.upper())
    enrichment = non_circular_enrichment(signature_genes)
    enrichment.to_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment_non_circular.csv", index=False)

    print("Strict stability signature:")
    print(strict.to_string(index=False))
    print("\nStrict stability primary tests:")
    print(tests.to_string(index=False))
    print("\nNon-circular enrichment:")
    print(enrichment.to_string(index=False))


if __name__ == "__main__":
    main()
