#!/usr/bin/env python3
"""
Tier 1 Editorial Revisions — Post-Review Analyses
R1: Permutation-based null calibration of stability selection frequencies
R2: TAC-stratified / T2-stratified analysis in GSE76226
R4: Gene-level decomposition of nasal TMS signal in GSE152004
"""
import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import os, warnings
warnings.filterwarnings('ignore')

ROOT = '/data2/panguangze/th2'
EXPR_DIR = os.path.join(ROOT, 'data_processed/expression')
META_DIR = os.path.join(ROOT, 'data_processed/metadata')
RESULTS_DIR = os.path.join(ROOT, 'results/tables')
os.makedirs(RESULTS_DIR, exist_ok=True)

DISCOVERY = 'GSE43696'
RANDOM_STATE = 20260503
TMS_GENES = ['DUOX1', 'BPIFB1', 'CEACAM6', 'CST1', 'NOS2', 'IL13RA2']
CLASSICAL_GENES = ['POSTN', 'CLCA1', 'SERPINB2']
N_PERM = 1000  # Number of permutations for null calibration

# ============================================================
# R1: Permutation-based null calibration of stability selection
# ============================================================
def r1_null_calibration():
    """Shuffle severity labels, repeat stability selection, build null distribution."""
    print("=" * 60)
    print("R1: Null calibration of stability selection frequencies")
    print("=" * 60)
    
    expr = pd.read_csv(f'{EXPR_DIR}/{DISCOVERY}_gene_expression.csv', index_col=0)
    meta = pd.read_csv(f'{META_DIR}/{DISCOVERY}_metadata.csv')
    candidates = pd.read_csv(f'{RESULTS_DIR}/{DISCOVERY}_candidate_genes_DEG_correlation.csv')
    
    selected_pool = candidates.loc[candidates["passes_nominal"], "gene_symbol"].tolist()
    if len(selected_pool) < 8:
        selected_pool = candidates.head(min(20, len(candidates)))["gene_symbol"].tolist()
    
    asthma_meta = meta[meta["inferred_group"].isin(["mild_moderate_asthma", "severe_asthma"])].copy()
    sample_ids = [x for x in asthma_meta["sample_id"] if x in expr.columns]
    genes = [g for g in selected_pool if g in expr.index]
    X = expr.loc[genes, sample_ids].T
    y_true = asthma_meta.set_index("sample_id").loc[sample_ids, "inferred_group"].eq("severe_asthma").astype(int)
    
    # First, compute observed frequencies (one clean run)
    splitter_obs = StratifiedShuffleSplit(n_splits=200, test_size=0.25, random_state=RANDOM_STATE)
    obs_counts = pd.Series(0, index=genes, dtype=float)
    for train_idx, _ in splitter_obs.split(X, y_true):
        model = make_pipeline(StandardScaler(),
            LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                              class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000))
        model.fit(X.iloc[train_idx], y_true.iloc[train_idx])
        coef = pd.Series(model.named_steps["logisticregression"].coef_[0], index=genes)
        obs_counts.loc[coef.abs() > 1e-8] += 1
    obs_freq = obs_counts / 200
    
    # Permutation: shuffle labels, repeat
    null_freqs = {g: [] for g in genes}
    rng = np.random.RandomState(RANDOM_STATE + 1)
    
    for perm_i in range(N_PERM):
        y_perm = pd.Series(rng.permutation(y_true.values), index=y_true.index)
        perm_counts = pd.Series(0, index=genes, dtype=float)
        splitter = StratifiedShuffleSplit(n_splits=200, test_size=0.25, random_state=RANDOM_STATE)
        for train_idx, _ in splitter.split(X, y_perm):
            model = make_pipeline(StandardScaler(),
                LogisticRegression(penalty="l1", solver="liblinear", C=0.5,
                                  class_weight="balanced", random_state=RANDOM_STATE, max_iter=1000))
            model.fit(X.iloc[train_idx], y_perm.iloc[train_idx])
            coef = pd.Series(model.named_steps["logisticregression"].coef_[0], index=genes)
            perm_counts.loc[coef.abs() > 1e-8] += 1
        freq = perm_counts / 200
        for g in genes:
            null_freqs[g].append(freq[g])
        if (perm_i + 1) % 200 == 0:
            print(f"  Permutation {perm_i + 1}/{N_PERM} complete")
    
    # Compile results
    rows = []
    for g in genes:
        null_arr = np.array(null_freqs[g])
        rows.append({
            'gene_symbol': g,
            'observed_frequency': round(obs_freq[g], 4),
            'null_mean': round(null_arr.mean(), 4),
            'null_median': round(np.median(null_arr), 4),
            'null_p95': round(np.percentile(null_arr, 95), 4),
            'null_p99': round(np.percentile(null_arr, 99), 4),
            'null_max': round(null_arr.max(), 4),
            'p_empirical': round((null_arr >= obs_freq[g]).mean(), 4),
            'exceeds_p95': obs_freq[g] > np.percentile(null_arr, 95),
            'exceeds_p99': obs_freq[g] > np.percentile(null_arr, 99),
        })
    
    null_df = pd.DataFrame(rows).sort_values('observed_frequency', ascending=False)
    null_df.to_csv(f'{RESULTS_DIR}/R1_null_calibration_stability_selection.csv', index=False)
    print("\nNull calibration results:")
    print(null_df.to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/R1_null_calibration_stability_selection.csv")
    
    # Summary for manuscript
    n_exceed_p95 = null_df['exceeds_p95'].sum()
    n_exceed_p99 = null_df['exceeds_p99'].sum()
    print(f"\nSummary: {n_exceed_p95}/{len(null_df)} genes exceed null p95; {n_exceed_p99}/{len(null_df)} exceed null p99")
    
    return null_df

# ============================================================
# R2: TAC-stratified / T2-stratified analysis in GSE76226
# ============================================================
def r2_tac_analysis():
    """
    TAC labels from Kuo et al. 2017 Supplementary Table E1 are behind journal
    paywall (ATS Journals, DOI: 10.1164/rccm.201512-2452OC, 403 Forbidden).
    
    APPROXIMATION: The classical type-2 epithelial score (POSTN/CLCA1/SERPINB2)
    identifies T2-high samples, which correspond to TAC1 in the Kuo et al.
    framework. We split GSE76226 at median classical score to create T2-high vs
    T2-low groups as a defensible proxy for TAC1 vs TAC2/TAC3.
    
    Key limitation to document: this is a proxy, not the published TAC labels.
    """
    print("\n" + "=" * 60)
    print("R2: T2-stratified analysis in GSE76226 (TAC proxy)")
    print("=" * 60)
    
    accession = 'GSE76226'
    expr = pd.read_csv(f'{EXPR_DIR}/{accession}_gene_expression.csv', index_col=0)
    meta = pd.read_csv(f'{META_DIR}/{accession}_metadata.csv')
    
    # Compute classical type-2 score
    classical_available = [g for g in CLASSICAL_GENES if g in expr.index]
    print(f"Classical genes available in {accession}: {classical_available}")
    
    def compute_zscore(expr_df, genes):
        available = [g for g in genes if g in expr_df.index]
        sub = expr_df.loc[available]
        z = sub.subtract(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
        return z.mean(axis=0)
    
    # TMS
    tms = compute_zscore(expr, TMS_GENES)
    tms.name = 'TMS'
    
    # Classical score (T2 proxy)
    classical = compute_zscore(expr, CLASSICAL_GENES)
    classical.name = 'classical_T2_score'
    
    # Build analysis frame
    df = meta[['sample_id', 'inferred_group']].copy()
    df['TMS'] = df['sample_id'].map(tms)
    df['classical_T2_score'] = df['sample_id'].map(classical)
    df = df.dropna(subset=['TMS', 'classical_T2_score'])
    
    # Split at median classical score → T2-high vs T2-low
    median_t2 = df['classical_T2_score'].median()
    df['T2_group'] = np.where(df['classical_T2_score'] >= median_t2, 'T2_high', 'T2_low')
    
    print(f"\nN = {len(df)}; T2-high n = {(df['T2_group']=='T2_high').sum()}; T2-low n = {(df['T2_group']=='T2_low').sum()}")
    
    rows = []
    for label, group_name in [('T2_group', 'T2-high vs T2-low'), 
                               ('inferred_group', 'Severity (severe vs mild/moderate)')]:
        if label == 'T2_group':
            g1 = df[df['T2_group'] == 'T2_high']['TMS']
            g2 = df[df['T2_group'] == 'T2_low']['TMS']
            g1_label, g2_label = 'T2_high', 'T2_low'
        else:
            g1 = df[df['inferred_group'] == 'severe_asthma']['TMS']
            g2 = df[df['inferred_group'] == 'mild_moderate_asthma']['TMS']
            g1_label, g2_label = 'severe', 'mild_moderate'
        
        if len(g1) < 3 or len(g2) < 3:
            continue
        
        u_stat, p_val = stats.mannwhitneyu(g1, g2, alternative='two-sided')
        # Cliff's delta
        n1, n2 = len(g1), len(g2)
        cliff_d = sum((x > y) - (x < y) for x in g1 for y in g2) / (n1 * n2)
        
        rows.append({
            'cohort': accession,
            'contrast': group_name,
            'group1': g1_label, 'n1': n1, 'mean1': g1.mean(), 'median1': g1.median(),
            'group2': g2_label, 'n2': n2, 'mean2': g2.mean(), 'median2': g2.median(),
            'cliffs_delta': round(cliff_d, 4),
            'mw_p_value': p_val,
        })
    
    # Also: TMS residual after controlling for classical score
    from scipy.stats import linregress
    valid = df.dropna(subset=['TMS', 'classical_T2_score'])
    slope, intercept, r_val, p_val_resid, _ = linregress(valid['classical_T2_score'], valid['TMS'])
    valid['TMS_residual'] = valid['TMS'] - (slope * valid['classical_T2_score'] + intercept)
    
    # Test residual by T2 group
    g1_resid = valid[valid['T2_group'] == 'T2_high']['TMS_residual']
    g2_resid = valid[valid['T2_group'] == 'T2_low']['TMS_residual']
    u_resid, p_resid = stats.mannwhitneyu(g1_resid, g2_resid, alternative='two-sided')
    
    rows.append({
        'cohort': accession,
        'contrast': 'TMS residual (T2-high vs T2-low)',
        'group1': 'T2_high', 'n1': len(g1_resid), 'mean1': g1_resid.mean(),
        'group2': 'T2_low', 'n2': len(g2_resid), 'mean2': g2_resid.mean(),
        'cliffs_delta': np.nan,
        'mw_p_value': p_resid,
    })
    
    # Spearman correlation between TMS and classical score
    rho, p_rho = stats.spearmanr(valid['TMS'], valid['classical_T2_score'])
    rows.append({
        'cohort': accession,
        'contrast': 'Spearman TMS vs classical T2',
        'group1': '', 'n1': len(valid),
        'group2': '', 'n2': 0,
        'cliffs_delta': rho,
        'mw_p_value': p_rho,
    })
    
    result_df = pd.DataFrame(rows)
    result_df.to_csv(f'{RESULTS_DIR}/R2_GSE76226_T2_stratified_analysis.csv', index=False)
    print("\nT2-stratified analysis results:")
    print(result_df.to_string(index=False))
    
    # Print key finding for manuscript
    print(f"\nKEY FINDING: TMS in T2-high vs T2-low (median split on classical score):")
    print(f"  T2-high mean TMS = {g1.mean():.4f}, T2-low mean TMS = {g2.mean():.4f}")
    print(f"  p = {p_val:.4f}, Cliff's delta = {cliff_d:.4f}")
    print(f"  Residual TMS p = {p_resid:.4f}")
    print(f"  Spearman rho(TMS, classical) = {rho:.4f}")
    
    return result_df


# ============================================================
# R4: Gene-level decomposition of nasal TMS signal
# ============================================================
def r4_nasal_decomposition():
    """Decompose GSE152004 nasal TMS into per-gene contributions."""
    print("\n" + "=" * 60)
    print("R4: Gene-level decomposition of nasal TMS in GSE152004")
    print("=" * 60)
    
    accession = 'GSE152004'
    expr = pd.read_csv(f'{EXPR_DIR}/{accession}_gene_expression.csv', index_col=0)
    meta = pd.read_csv(f'{META_DIR}/{accession}_metadata.csv')
    
    available = [g for g in TMS_GENES if g in expr.index]
    print(f"TMS genes available in {accession}: {available}")
    
    # Per-gene z-scores and group comparison
    rows = []
    for gene in available:
        gene_expr = expr.loc[gene]
        asthma = meta[meta['inferred_group'] == 'asthma']['sample_id']
        control = meta[meta['inferred_group'] == 'control']['sample_id']
        
        asthma_vals = gene_expr[gene_expr.index.isin(asthma)].dropna()
        control_vals = gene_expr[gene_expr.index.isin(control)].dropna()
        
        # Cliff's delta per gene
        n_a, n_c = len(asthma_vals), len(control_vals)
        cliff_d = sum((x > y) - (x < y) for x in asthma_vals for y in control_vals) / (n_a * n_c)
        
        u_stat, p_val = stats.mannwhitneyu(asthma_vals, control_vals, alternative='two-sided')
        
        rows.append({
            'gene': gene,
            'asthma_mean': asthma_vals.mean(),
            'control_mean': control_vals.mean(),
            'log2FC': np.log2(asthma_vals.mean() / control_vals.mean()) if control_vals.mean() > 0 else np.nan,
            'cliffs_delta': round(cliff_d, 4),
            'mw_p_value': p_val,
            'n_asthma': n_a,
            'n_control': n_c,
        })
    
    gene_contrib = pd.DataFrame(rows).sort_values('cliffs_delta', ascending=False)
    
    # Full TMS
    def compute_score(expr_df, genes):
        available_g = [g for g in genes if g in expr_df.index]
        sub = expr_df.loc[available_g]
        z = sub.subtract(sub.mean(axis=1), axis=0).div(sub.std(axis=1).replace(0, np.nan), axis=0)
        return z.mean(axis=0)
    
    full_tms = compute_score(expr, TMS_GENES)
    meta['TMS_full'] = meta['sample_id'].map(full_tms)
    
    # Sub-scores
    nasal_biased = ['BPIFB1', 'CST1', 'NOS2']
    bronchial_biased = ['DUOX1', 'CEACAM6', 'IL13RA2']
    
    for label, gene_set in [('nasal_biased_3gene', nasal_biased), 
                             ('bronchial_biased_3gene', bronchial_biased),
                             ('all_6gene', TMS_GENES)]:
        sub_score = compute_score(expr, gene_set)
        meta[f'TMS_{label}'] = meta['sample_id'].map(sub_score)
    
    # Compare sub-scores
    for score_col in ['TMS_nasal_biased_3gene', 'TMS_bronchial_biased_3gene', 'TMS_all_6gene']:
        asthma_vals = meta[meta['inferred_group'] == 'asthma'][score_col].dropna()
        control_vals = meta[meta['inferred_group'] == 'control'][score_col].dropna()
        
        n_a, n_c = len(asthma_vals), len(control_vals)
        cliff_d = sum((x > y) - (x < y) for x in asthma_vals for y in control_vals) / (n_a * n_c)
        u_stat, p_val = stats.mannwhitneyu(asthma_vals, control_vals, alternative='two-sided')
        
        gene_contrib.loc[len(gene_contrib)] = {
            'gene': score_col,
            'asthma_mean': asthma_vals.mean(),
            'control_mean': control_vals.mean(),
            'cliffs_delta': round(cliff_d, 4),
            'mw_p_value': p_val,
            'n_asthma': n_a,
            'n_control': n_c,
        }
    
    gene_contrib.to_csv(f'{RESULTS_DIR}/R4_nasal_TMS_gene_decomposition.csv', index=False)
    print("\nGene-level decomposition:")
    print(gene_contrib.to_string(index=False))
    print(f"\nSaved to {RESULTS_DIR}/R4_nasal_TMS_gene_decomposition.csv")
    
    return gene_contrib


# ============================================================
if __name__ == '__main__':
    print("Starting Tier 1 Editorial Revision Analyses...")
    print(f"N permutations for null calibration: {N_PERM}")
    print()
    
    null_results = r1_null_calibration()
    tac_results = r2_tac_analysis()
    nasal_results = r4_nasal_decomposition()
    
    print("\n" + "=" * 60)
    print("All Tier 1 analyses complete.")
    print("Output files in:", RESULTS_DIR)
    print("=" * 60)
