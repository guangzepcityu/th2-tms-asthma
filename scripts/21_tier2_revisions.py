"""
Tier 2 Editorial Revisions Script
R7: Control-only z-scoring sensitivity analysis in GSE63142
R8: Co-expression heatmaps for TMS gene module coherence
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TMS_GENES = ["DUOX1", "BPIFB1", "CEACAM6", "CST1", "NOS2", "IL13RA2"]
COMPLETE_BRONCHIAL = ["GSE43696", "GSE63142", "GSE67472", "GSE4302"]


def clip_neg(x: np.ndarray) -> np.ndarray:
    """Clip negative values to 0 for log2 expression."""
    return np.clip(x, 0, None)


def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Cliff's delta effect size."""
    n_x, n_y = len(x), len(y)
    greater = (x[:, None] > y[None, :]).sum()
    less = (x[:, None] < y[None, :]).sum()
    return (greater - less) / (n_x * n_y)


def compute_tms(expr: pd.DataFrame, genes: list[str], ref_mean=None, ref_std=None) -> pd.Series:
    """Compute TMS score: z-score each gene, then average across genes.
    
    If ref_mean and ref_std are provided, z-score using reference group parameters.
    Otherwise, z-score across all provided samples.
    """
    available = [g for g in genes if g in expr.index]
    if len(available) < 3:
        return pd.Series(np.nan, index=expr.columns)
    
    sub = expr.loc[available]
    if ref_mean is not None and ref_std is not None:
        # Control-only z-scoring
        ref_std_safe = ref_std.replace(0, np.nan)
        z = (sub[expr.columns] - ref_mean[available].values[:, None]) / ref_std_safe[available].values[:, None]
    else:
        # Standard across-all-samples z-scoring
        z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    
    return z.mean(axis=0)


def r7_control_only_zscore() -> None:
    """R7: Control-only z-scoring sensitivity analysis in GSE63142.
    
    Compare severe-vs-mild/moderate TMS discrimination using:
    (a) Standard z-scoring across all samples (current approach)
    (b) Z-scoring using mean/std from mild/moderate (reference) group only
    """
    print("=" * 70)
    print("R7: Control-only z-scoring sensitivity analysis (GSE63142)")
    print("=" * 70)
    
    # Load data
    acc = "GSE63142"
    expr = pd.read_csv(PROJECT_ROOT / f"data_processed/expression/{acc}_gene_expression.csv", index_col=0)
    expr.index = expr.index.str.upper()
    
    meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{acc}_metadata.csv")
    
    # Identify severe and mild/moderate samples
    severe = meta[meta["inferred_group"] == "severe_asthma"]["sample_id"].tolist()
    mildmod = meta[meta["inferred_group"] == "mild_moderate_asthma"]["sample_id"].tolist()
    
    if not severe or not mildmod:
        print(f"ERROR: Missing groups in {acc}. severe={len(severe)}, mildmod={len(mildmod)}")
        return
    
    severe_expr = expr[severe]
    mildmod_expr = expr[mildmod]
    
    # (a) Standard z-scoring across all samples
    standard_expr = pd.concat([severe_expr, mildmod_expr], axis=1)
    tms_standard = compute_tms(standard_expr, TMS_GENES)
    
    # (b) Control-only z-scoring: use mild/moderate as reference
    ref_mean = mildmod_expr.mean(axis=1)
    ref_std = mildmod_expr.std(axis=1)
    
    tms_control_ref_severe = compute_tms(severe_expr, TMS_GENES, ref_mean, ref_std)
    tms_control_ref_mildmod = compute_tms(mildmod_expr, TMS_GENES, ref_mean, ref_std)
    
    # Results
    rows = []
    
    # Standard approach
    delta_std = cliff_delta(
        tms_standard[severe].dropna().values,
        tms_standard[mildmod].dropna().values
    )
    u_std, p_std = stats.mannwhitneyu(
        tms_standard[severe].dropna(), 
        tms_standard[mildmod].dropna(), 
        alternative="two-sided"
    )
    
    rows.append({
        "Method": "Standard (all-sample z-scoring)",
        "n_severe": len(severe),
        "n_mildmod": len(mildmod),
        "TMS_severe_mean": tms_standard[severe].mean(),
        "TMS_severe_sd": tms_standard[severe].std(),
        "TMS_mildmod_mean": tms_standard[mildmod].mean(),
        "TMS_mildmod_sd": tms_standard[mildmod].std(),
        "Cliffs_delta": delta_std,
        "MannWhitney_U_p": p_std,
        "n_TMS_genes": len([g for g in TMS_GENES if g in expr.index]),
    })
    
    # Control-only approach
    tms_ref = pd.concat([tms_control_ref_severe, tms_control_ref_mildmod])
    delta_ref = cliff_delta(
        tms_control_ref_severe.dropna().values,
        tms_control_ref_mildmod.dropna().values
    )
    u_ref, p_ref = stats.mannwhitneyu(
        tms_control_ref_severe.dropna(),
        tms_control_ref_mildmod.dropna(),
        alternative="two-sided"
    )
    
    rows.append({
        "Method": "Control-only (mild/mod reference z-scoring)",
        "n_severe": len(severe),
        "n_mildmod": len(mildmod),
        "TMS_severe_mean": tms_control_ref_severe.mean(),
        "TMS_severe_sd": tms_control_ref_severe.std(),
        "TMS_mildmod_mean": tms_control_ref_mildmod.mean(),
        "TMS_mildmod_sd": tms_control_ref_mildmod.std(),
        "Cliffs_delta": delta_ref,
        "MannWhitney_U_p": p_ref,
        "n_TMS_genes": len([g for g in TMS_GENES if g in expr.index]),
    })
    
    out = pd.DataFrame(rows)
    out.to_csv(PROJECT_ROOT / "results/tables/R7_control_only_zscore_GSE63142.csv", index=False)
    
    print(f"\nGSE63142 sample counts: severe={len(severe)}, mild/moderate={len(mildmod)}")
    print(f"Available TMS genes: {len([g for g in TMS_GENES if g in expr.index])}/6")
    print()
    print(out.to_string(index=False))
    print()
    print(f"Standard approach: Cliff's δ = {delta_std:.4f}, p = {p_std:.2e}")
    print(f"Control-only approach: Cliff's δ = {delta_ref:.4f}, p = {p_ref:.2e}")
    
    # Also compute per-gene fold change of control-only vs standard approach
    available_genes = [g for g in TMS_GENES if g in expr.index]
    gene_rows = []
    for gene in available_genes:
        expr_gene = standard_expr.loc[gene]
        gene_rows.append({
            "gene": gene,
            "severe_mean_all_z": float(((expr_gene[severe] - expr_gene.mean()) / expr_gene.std()).mean()),
            "mildmod_mean_all_z": float(((expr_gene[mildmod] - expr_gene.mean()) / expr_gene.std()).mean()),
            "severe_mean_ref_z": float((((expr_gene[severe] - ref_mean[gene]) / ref_std[gene]) if ref_std[gene] != 0 else np.nan).mean()),
            "mildmod_mean_ref_z": float((((expr_gene[mildmod] - ref_mean[gene]) / ref_std[gene]) if ref_std[gene] != 0 else np.nan).mean()),
        })
    
    print("\nPer-gene z-score comparison (severe mean):")
    for gr in gene_rows:
        print(f"  {gr['gene']}: all-sample z = {gr['severe_mean_all_z']:.3f}, ref-only z = {gr['severe_mean_ref_z']:.3f}")
    
    print("\n✓ R7 complete. Saved to results/tables/R7_control_only_zscore_GSE63142.csv")


def r8_coexpression_heatmaps() -> None:
    """R8: Pairwise Spearman correlation among TMS genes in complete-signature cohorts."""
    print("\n" + "=" * 70)
    print("R8: Pairwise co-expression of TMS genes across bronchial cohorts")
    print("=" * 70)
    
    all_rows = []
    
    for acc in COMPLETE_BRONCHIAL:
        expr_path = PROJECT_ROOT / f"data_processed/expression/{acc}_gene_expression.csv"
        if not expr_path.exists():
            print(f"  {acc}: expression file not found, skipping")
            continue
        
        expr = pd.read_csv(expr_path, index_col=0)
        expr.index = expr.index.str.upper()
        
        available = [g for g in TMS_GENES if g in expr.index]
        if len(available) < 3:
            print(f"  {acc}: only {len(available)}/6 genes available, skipping")
            continue
        
        sub = expr.loc[available]
        n_samples = sub.shape[1]
        
        corr = sub.T.corr(method="spearman")
        
        # Store correlation matrix
        corr_out = corr.copy()
        corr_out.index.name = "gene"
        corr_out.to_csv(PROJECT_ROOT / f"results/tables/R8_TMS_coexpression_{acc}.csv")
        
        # Extract pairwise rho and p for each pair
        for i, g1 in enumerate(available):
            for j, g2 in enumerate(available):
                if i >= j:
                    continue
                rho, p = stats.spearmanr(sub.loc[g1], sub.loc[g2])
                all_rows.append({
                    "accession": acc,
                    "gene1": g1,
                    "gene2": g2,
                    "spearman_rho": rho,
                    "p_value": p,
                    "n_samples": n_samples,
                })
        
        # Summary stats
        upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        mean_corr = upper_tri.stack().mean()
        median_corr = upper_tri.stack().median()
        min_corr = upper_tri.stack().min()
        max_corr = upper_tri.stack().max()
        
        print(f"  {acc} (n={n_samples}, {len(available)}/6 genes):")
        print(f"    Mean pairwise ρ = {mean_corr:.3f}, Median = {median_corr:.3f}")
        print(f"    Range: [{min_corr:.3f}, {max_corr:.3f}]")
    
    out = pd.DataFrame(all_rows)
    out.to_csv(PROJECT_ROOT / "results/tables/R8_TMS_pairwise_coexpression.csv", index=False)
    
    # Meta-analysis summary
    print("\n  Meta-cohort summary (mean ρ across cohorts):")
    summary = out.groupby(["gene1", "gene2"])["spearman_rho"].agg(["mean", "std", "count"]).round(4)
    summary = summary.sort_values("mean", ascending=False)
    print(summary.to_string())
    
    print("\n✓ R8 complete. Saved to results/tables/R8_TMS_pairwise_coexpression.csv")


def main() -> None:
    r7_control_only_zscore()
    r8_coexpression_heatmaps()


if __name__ == "__main__":
    main()
