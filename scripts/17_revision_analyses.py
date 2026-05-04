"""
Revision analyses for Frontiers in Immunology manuscript.
Performs: R1) TMS incremental value beyond classical type-2 score (residual analysis),
          R4) Multiple-testing adjustment (Benjamini-Hochberg FDR) across validation contrasts.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from common import PROJECT_ROOT, core_bulk_accessions, ensure_dirs, load_config


CLASSICAL_GENES = ["POSTN", "CLCA1", "SERPINB2"]
TMS_GENES = ["DUOX1", "BPIFB1", "CEACAM6", "CST1", "NOS2", "IL13RA2"]


def zscore_by_gene(expr: pd.DataFrame) -> pd.DataFrame:
    return expr.sub(expr.mean(axis=1), axis=0).div(expr.std(axis=1).replace(0, np.nan), axis=0)


def compute_classical_score(expr: pd.DataFrame) -> pd.Series:
    """Compute the classical POSTN/CLCA1/SERPINB2 type-2 score per sample."""
    available = [g for g in CLASSICAL_GENES if g in expr.index]
    if not available:
        return pd.Series(dtype=float)
    z = zscore_by_gene(expr.loc[available])
    return z.mean(axis=0)


def compute_bh_adjusted_pvalues() -> pd.DataFrame:
    """R4: Apply Benjamini-Hochberg FDR correction across primary validation contrasts."""
    tests = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_validation_group_tests.csv")
    primary = tests[tests["comparison"].isin([
        "severe_asthma_vs_mild_moderate_asthma",
        "type2_high_vs_type2_low",
        "asthma_unspecified_vs_control",
    ])].copy()
    primary = primary.sort_values("p_value")
    _, adj_p, _, _ = multipletests(primary["p_value"].values, method="fdr_bh")
    primary["bh_adj_p_value"] = adj_p
    primary["fdr_significant_0.05"] = adj_p < 0.05
    primary["bh_adj_p_value_secondary"] = np.nan

    # Also compute BH across all 13 validation tests (primary + secondary)
    _, adj_all, _, _ = multipletests(tests["p_value"].values, method="fdr_bh")
    tests = tests.copy()
    tests["bh_adj_p_value_all_tests"] = adj_all
    tests["fdr_significant_0.05_all"] = adj_all < 0.05

    out = primary.merge(
        tests[["accession", "comparison", "bh_adj_p_value_all_tests", "fdr_significant_0.05_all"]],
        on=["accession", "comparison"], how="left"
    )
    cols = [
        "accession", "comparison", "group_a", "group_b",
        "n_a", "n_b", "delta_median", "p_value",
        "bh_adj_p_value", "fdr_significant_0.05",
        "bh_adj_p_value_all_tests", "fdr_significant_0.05_all",
        "n_signature_genes_available", "signature_completeness_flag",
    ]
    return out[[c for c in cols if c in out.columns]]


def incremental_value_analysis() -> tuple[pd.DataFrame, pd.DataFrame]:
    """R1: Test whether TMS adds explanatory value beyond the classical type-2 score.

    For each cohort with the primary validation contrast:
    1. Compute classical type-2 score
    2. Residualize TMS on classical score via linear regression
    3. Test whether residualized TMS retains group discrimination
    """
    config = load_config()
    tms = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")

    primary_contrasts = {
        "GSE63142": ("severe_asthma", "mild_moderate_asthma"),
        "GSE76226": ("severe_asthma", "mild_moderate_asthma"),
        "GSE41861": ("severe_asthma", "mild_moderate_asthma"),
        "GSE67472": ("type2_high", "type2_low"),
        "GSE4302": ("asthma_unspecified", "control"),
        "GSE152004": ("asthma_unspecified", "control"),
    }

    comparison_rows = []
    residual_rows = []

    for accession, (group_a, group_b) in primary_contrasts.items():
        expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{accession}_gene_expression.csv", index_col=0)
        expr.index = expr.index.str.upper()
        classical = compute_classical_score(expr)

        cohort_tms = tms[tms["accession"] == accession].copy()
        cohort_tms["classical_type2"] = cohort_tms["sample_id"].map(classical)
        valid = cohort_tms[["TMS", "classical_type2", "inferred_group"]].dropna()

        # Head-to-head comparison of TMS vs classical score
        for label, score_col in [("TMS", "TMS"), ("classical_type2", "classical_type2")]:
            a = valid.loc[valid["inferred_group"] == group_a, score_col].dropna()
            b = valid.loc[valid["inferred_group"] == group_b, score_col].dropna()
            if len(a) < 3 or len(b) < 3:
                continue
            p = stats.mannwhitneyu(a, b, alternative="two-sided").pvalue
            comparison_rows.append({
                "accession": accession,
                "comparison": f"{group_a}_vs_{group_b}",
                "score_type": label,
                "group_a": group_a,
                "group_b": group_b,
                "n_a": len(a),
                "n_b": len(b),
                "median_a": a.median(),
                "median_b": b.median(),
                "delta_median": a.median() - b.median(),
                "p_value": p,
            })

        # Residual analysis: TMS ~ classical_type2 → test residual
        if len(valid) < 10:
            continue
        slope, intercept, r_value, _, _ = stats.linregress(valid["classical_type2"], valid["TMS"])
        valid["TMS_residual"] = valid["TMS"] - (slope * valid["classical_type2"] + intercept)

        a_resid = valid.loc[valid["inferred_group"] == group_a, "TMS_residual"].dropna()
        b_resid = valid.loc[valid["inferred_group"] == group_b, "TMS_residual"].dropna()
        if len(a_resid) < 3 or len(b_resid) < 3:
            continue

        resid_p = stats.mannwhitneyu(a_resid, b_resid, alternative="two-sided").pvalue
        residual_rows.append({
            "accession": accession,
            "comparison": f"{group_a}_vs_{group_b}",
            "n": len(valid),
            "tms_classical_pearson_r": r_value,
            "tms_classical_r_squared": r_value ** 2,
            "tms_classical_spearman_rho": stats.spearmanr(valid["TMS"], valid["classical_type2"])[0],
            "residual_median_a": a_resid.median(),
            "residual_median_b": b_resid.median(),
            "residual_delta_median": a_resid.median() - b_resid.median(),
            "residual_p_value": resid_p,
            "lost_significance": "yes" if resid_p > 0.05 else "no",
        })

    return pd.DataFrame(comparison_rows), pd.DataFrame(residual_rows)


def report_fallback_disclosure() -> dict:
    """R3: Audit the fallback candidate selection rule.

    Returns the key numbers needed for Methods disclosure.
    """
    candidates = pd.read_csv(PROJECT_ROOT / "results/tables/GSE43696_candidate_genes_DEG_correlation.csv")
    selection = pd.read_csv(PROJECT_ROOT / "results/tables/signature_gene_selection_frequency.csv")
    final = pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")

    n_total_prior = len(candidates)
    n_pass_nominal = int(candidates["passes_nominal"].sum())
    n_pass_nominal_up = int(((candidates["passes_nominal"]) & (candidates["log2FC"] > 0)).sum())
    fallback_triggered = n_pass_nominal < 8
    n_fallback_pool = min(20, n_total_prior) if fallback_triggered else n_pass_nominal

    final_genes = final["gene_symbol"].tolist()
    gene_passes = {}
    for gene in final_genes:
        row = candidates[candidates["gene_symbol"] == gene]
        gene_passes[gene] = bool(row["passes_nominal"].values[0]) if len(row) else None

    # 50% threshold binding check
    up_selected = selection[(selection["log2FC"] > 0) & (selection["selection_frequency"] > 0)]
    n_above_50 = int((up_selected["selection_frequency"] >= 0.50).sum())
    n_below_50 = int((up_selected["selection_frequency"] < 0.50).sum())
    threshold_binding = "binding" if n_below_50 > 0 else "non-binding"

    return {
        "n_total_prior_pool_genes": n_total_prior,
        "n_pass_nominal_filter": n_pass_nominal,
        "n_pass_nominal_upregulated": n_pass_nominal_up,
        "fallback_triggered": fallback_triggered,
        "fallback_pool_size": n_fallback_pool,
        "n_final_tms_genes": len(final_genes),
        "tms_genes_pass_nominal": gene_passes,
        "n_upregulated_l1_selected": len(up_selected),
        "n_upregulated_above_50pct": n_above_50,
        "n_upregulated_below_50pct": n_below_50,
        "threshold_50pct_binding": threshold_binding,
        "final_gene_selection_frequencies": {
            row["gene_symbol"]: row["selection_frequency"]
            for _, row in selection[selection["gene_symbol"].isin(final_genes)].iterrows()
        },
    }


def main() -> None:
    ensure_dirs()

    # R4: FDR correction
    bh_table = compute_bh_adjusted_pvalues()
    bh_table.to_csv(PROJECT_ROOT / "results/tables/TMS_validation_bh_adjusted_pvalues.csv", index=False)
    print("=== R4: Benjamini-Hochberg adjusted p-values (primary 7 contrasts) ===")
    print(bh_table.to_string(index=False))

    # R1: Incremental value analysis
    comparison, residual = incremental_value_analysis()
    comparison.to_csv(PROJECT_ROOT / "results/tables/TMS_vs_classical_head_to_head.csv", index=False)
    residual.to_csv(PROJECT_ROOT / "results/tables/TMS_residualized_on_classical.csv", index=False)
    print("\n=== R1a: TMS vs Classical head-to-head comparison ===")
    print(comparison.to_string(index=False))
    print("\n=== R1b: TMS residualized on classical type-2 score ===")
    print(residual.to_string(index=False))

    # R3: Fallback disclosure audit
    audit = report_fallback_disclosure()
    print("\n=== R3: Fallback disclosure audit ===")
    for k, v in audit.items():
        print(f"  {k}: {v}")

    # Summary for manuscript
    print("\n=== Manuscript language ===")
    print(f"Of {audit['n_total_prior_pool_genes']} prior-pool genes, "
          f"{audit['n_pass_nominal_filter']} passed the nominal filter "
          f"(p < 0.05 and |log2FC| > 0.25) in the severe vs. mild/moderate contrast. "
          f"Of these, {audit['n_pass_nominal_upregulated']} were upregulated. "
          f"Because fewer than 8 candidates passed the nominal filter, "
          f"the L1 stability selection candidate pool was expanded to the top {audit['fallback_pool_size']} "
          f"genes ranked by priority score.")
    print(f"Among the {audit['n_final_tms_genes']} final TMS genes, "
          f"{sum(audit['tms_genes_pass_nominal'].values())} passed the nominal filter: "
          f"{', '.join(g for g, p in audit['tms_genes_pass_nominal'].items() if p)}.")
    print(f"Of {audit['n_upregulated_l1_selected']} upregulated L1-selected genes, "
          f"{audit['n_upregulated_above_50pct']} exceeded the 50% selection-frequency threshold; "
          f"{audit['n_upregulated_below_50pct']} fell below it, "
          f"so the 50% threshold was {audit['threshold_50pct_binding']}.")
    freqs = audit['final_gene_selection_frequencies']
    print(f"Final TMS gene selection frequencies: "
          f"{', '.join(f'{g}: {f:.3f}' for g, f in freqs.items())}.")

    # BH key finding
    significant = bh_table[bh_table["fdr_significant_0.05"]]
    print(f"\nFDR < 0.05 (BH across 7 primary contrasts): ")
    for _, row in significant.iterrows():
        print(f"  {row['accession']} {row['comparison']}: raw p={row['p_value']:.2e}, "
              f"BH adjusted p={row['bh_adj_p_value']:.3f}")


if __name__ == "__main__":
    main()
