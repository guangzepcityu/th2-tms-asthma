"""
Tier 3 Revisions - R12: Benchmark TMS against Poole et al. 2014 15-gene T2 score
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

TMS_GENES = ["DUOX1", "BPIFB1", "CEACAM6", "CST1", "NOS2", "IL13RA2"]
CLASSICAL = ["POSTN", "CLCA1", "SERPINB2"]

# Poole et al. 2014 JACI 15-gene nasal T2 score
POOLE_T2 = [
    "CLCA1", "POSTN", "SERPINB2",  # classical type-2 (also Woodruff 3-gene)
    "CPA3", "IL1RL1", "CCL26", "ALOX15",
    "CST1", "TPSB2", "IL13RA2",
    "PDE7A", "DPP4", "FKBP5", "SERPINB10", "MS4A2",
]

CORE_BRONCHIAL = ["GSE43696", "GSE63142", "GSE67472", "GSE4302"]
CORE_NASAL = ["GSE152004"]


def cliff_delta(x: np.ndarray, y: np.ndarray) -> float:
    n_x, n_y = len(x), len(y)
    greater = (x[:, None] > y[None, :]).sum()
    less = (x[:, None] < y[None, :]).sum()
    return (greater - less) / (n_x * n_y)


def compute_score(expr: pd.DataFrame, genes: list[str]) -> pd.Series:
    """Compute z-scored mean score for gene list."""
    available = [g for g in genes if g in expr.index]
    if len(available) < 3:
        return pd.Series(np.nan, index=expr.columns), available
    sub = expr.loc[available]
    z = sub.sub(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
    return z.mean(axis=0), available


def main() -> None:
    print("=" * 70)
    print("R12: Head-to-head benchmark — TMS vs Poole et al. 2014 15-gene T2 score")
    print("=" * 70)
    
    # Load existing TMS scores
    tms_all = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    
    # Gene overlap analysis
    tms_set = set(TMS_GENES)
    poole_set = set(POOLE_T2)
    classical_set = set(CLASSICAL)
    
    print(f"\nGene set overlap:")
    print(f"  TMS ∩ Classical: {tms_set & classical_set} (0 genes)")
    print(f"  TMS ∩ Poole: {tms_set & poole_set} ({len(tms_set & poole_set)} genes)")
    print(f"  Classical ∩ Poole: {classical_set & poole_set} ({len(classical_set & poole_set)} genes)")
    print(f"  TMS unique: {tms_set - poole_set}")
    print(f"  Poole unique (beyond TMS + Classical): {poole_set - tms_set - classical_set}")
    
    # Compute Poole scores in all cohorts
    all_poole = []
    corr_rows = []
    effect_rows = []
    
    all_accessions = CORE_BRONCHIAL + CORE_NASAL + ["GSE76226", "GSE41861"]
    
    for acc in all_accessions:
        expr_path = PROJECT_ROOT / f"data_processed/expression/{acc}_gene_expression.csv"
        if not expr_path.exists():
            print(f"  {acc}: expression file not found, skipping")
            continue
        
        expr = pd.read_csv(expr_path, index_col=0)
        expr.index = expr.index.str.upper()
        
        poole_score, poole_avail = compute_score(expr, POOLE_T2)
        
        # Store scores
        for sid in poole_score.index:
            all_poole.append({
                "accession": acc,
                "sample_id": sid,
                "poole_T2_score": poole_score[sid] if not pd.isna(poole_score[sid]) else np.nan,
            })
        
        # Correlation with TMS
        tms_acc = tms_all[tms_all["accession"] == acc].set_index("sample_id")
        common = poole_score.dropna().index.intersection(tms_acc.index)
        
        if len(common) >= 10:
            rho, p = stats.spearmanr(poole_score[common], tms_acc.loc[common, "TMS"])
            corr_rows.append({
                "accession": acc,
                "n_poole_genes": len(poole_avail),
                "n_samples": len(common),
                "spearman_rho_TMS_vs_Poole": rho,
                "p_value": p,
            })
            print(f"  {acc}: Poole ({len(poole_avail)}/15 genes, n={len(common)}), ρ with TMS = {rho:.3f} (p={p:.2e})")
        
        # Per-contrast effect size comparison
        meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{acc}_metadata.csv")
        
        contrasts = []
        if "inferred_group" in meta.columns:
            # Severity contrast
            severe = meta[meta["inferred_group"] == "severe_asthma"]["sample_id"].tolist()
            mildmod = meta[meta["inferred_group"] == "mild_moderate_asthma"]["sample_id"].tolist()
            if severe and mildmod:
                contrasts.append(("severe_vs_mildmod", severe, mildmod))
            # Asthma vs control
            asthma = meta[meta["inferred_group"].str.contains("asthma", na=False)]["sample_id"].tolist()
            control = meta[meta["inferred_group"] == "control"]["sample_id"].tolist()
            if asthma and control:
                contrasts.append(("asthma_vs_control", asthma, control))
        
        if "inferred_type2_label" in meta.columns:
            t2h = meta[meta["inferred_type2_label"] == "type_2_high"]["sample_id"].tolist()
            t2l = meta[meta["inferred_type2_label"] == "type_2_low"]["sample_id"].tolist()
            if t2h and t2l:
                contrasts.append(("t2h_vs_t2l", t2h, t2l))
        
        for cname, g1_ids, g2_ids in contrasts:
            g1_ids = [s for s in g1_ids if s in poole_score.index and not pd.isna(poole_score[s]) and s in tms_acc.index]
            g2_ids = [s for s in g2_ids if s in poole_score.index and not pd.isna(poole_score[s]) and s in tms_acc.index]
            
            if len(g1_ids) < 5 or len(g2_ids) < 5:
                continue
            
            # Poole effect
            d_poole = cliff_delta(poole_score[g1_ids].values, poole_score[g2_ids].values)
            _, p_poole = stats.mannwhitneyu(poole_score[g1_ids], poole_score[g2_ids], alternative="two-sided")
            
            # TMS effect
            d_tms = cliff_delta(tms_acc.loc[g1_ids, "TMS"].values, tms_acc.loc[g2_ids, "TMS"].values)
            _, p_tms = stats.mannwhitneyu(tms_acc.loc[g1_ids, "TMS"], tms_acc.loc[g2_ids, "TMS"], alternative="two-sided")
            
            effect_rows.append({
                "accession": acc,
                "contrast": cname,
                "n_g1": len(g1_ids),
                "n_g2": len(g2_ids),
                "TMS_cliffs_delta": d_tms,
                "TMS_p_value": p_tms,
                "Poole_cliffs_delta": d_poole,
                "Poole_p_value": p_poole,
            })
    
    # Save results
    pd.DataFrame(all_poole).to_csv(
        PROJECT_ROOT / "results/tables/R12_Poole_T2_scores_all_cohorts.csv", index=False
    )
    pd.DataFrame(corr_rows).to_csv(
        PROJECT_ROOT / "results/tables/R12_TMS_vs_Poole_correlations.csv", index=False
    )
    eff_out = pd.DataFrame(effect_rows)
    eff_out.to_csv(
        PROJECT_ROOT / "results/tables/R12_head_to_head_effect_sizes.csv", index=False
    )
    
    print(f"\n--- Head-to-head effect size comparison ---")
    print(eff_out.to_string(index=False))
    
    # Residual analysis: TMS ~ Poole score
    print(f"\n--- Residual analysis (TMS residualized on Poole score) ---")
    residual_rows = []
    for acc in all_accessions:
        tms_acc = tms_all[tms_all["accession"] == acc].set_index("sample_id")
        poole_acc = pd.DataFrame(all_poole)
        poole_acc = poole_acc[poole_acc["accession"] == acc].set_index("sample_id")
        common = tms_acc.index.intersection(poole_acc.index)
        if len(common) < 10:
            continue
        tms_v = tms_acc.loc[common, "TMS"]
        poole_v = poole_acc.loc[common, "poole_T2_score"]
        # Residualize
        from scipy import stats as sp_stats
        slope, intercept, r_val, p_val, std_err = sp_stats.linregress(poole_v, tms_v)
        residual = tms_v - (slope * poole_v + intercept)
        
        meta = pd.read_csv(PROJECT_ROOT / f"data_processed/metadata/{acc}_metadata.csv")
        
        for cname, g1_label, g2_label in [
            ("severe_vs_mildmod", "severe_asthma", "mild_moderate_asthma"),
            ("asthma_vs_control", None, "control"),
        ]:
            if g1_label:
                g1_ids = meta[meta["inferred_group"] == g1_label]["sample_id"].tolist()
            else:
                g1_ids = meta[meta["inferred_group"].str.contains("asthma", na=False)]["sample_id"].tolist()
            g2_ids = meta[meta["inferred_group"] == g2_label]["sample_id"].tolist()
            
            g1_ids = [s for s in g1_ids if s in residual.index and not pd.isna(residual[s])]
            g2_ids = [s for s in g2_ids if s in residual.index and not pd.isna(residual[s])]
            
            if len(g1_ids) < 5 or len(g2_ids) < 5:
                continue
            
            d = cliff_delta(residual[g1_ids].values, residual[g2_ids].values)
            _, p = stats.mannwhitneyu(residual[g1_ids], residual[g2_ids], alternative="two-sided")
            
            residual_rows.append({
                "accession": acc,
                "contrast": cname,
                "n_g1": len(g1_ids),
                "n_g2": len(g2_ids),
                "TMS_vs_Poole_r2": r_val ** 2,
                "residual_cliffs_delta": d,
                "residual_p_value": p,
            })
    
    res_out = pd.DataFrame(residual_rows)
    res_out.to_csv(
        PROJECT_ROOT / "results/tables/R12_TMS_residual_on_Poole.csv", index=False
    )
    print(res_out.to_string(index=False))
    
    print("\n✓ R12 benchmark complete.")


if __name__ == "__main__":
    main()
