#!/usr/bin/env python3
"""
Tier 2 Revision Analyses — clinical biomarker associations, nasal-vs-bronchial,
standardized effect sizes.
"""
import pandas as pd
import numpy as np
from scipy import stats
import os

ROOT = '/data2/panguangze/th2'
RESULTS_DIR = os.path.join(ROOT, 'results/tables')
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load TMS scores computed in the main validation script
# We'll recompute using the validation pipeline approach
EXPR_DIR = os.path.join(ROOT, 'data_processed/expression')
META_DIR = os.path.join(ROOT, 'data_processed/metadata')

TMS_GENES = ['DUOX1', 'BPIFB1', 'CEACAM6', 'CST1', 'NOS2', 'IL13RA2']
CLASSICAL_GENES = ['POSTN', 'CLCA1', 'SERPINB2']

def load_expression_and_metadata(cohort):
    """Load expression matrix and metadata for a cohort."""
    expr = pd.read_csv(f'{EXPR_DIR}/{cohort}_gene_expression.csv', index_col=0)
    md = pd.read_csv(f'{META_DIR}/{cohort}_metadata.csv')
    md = md.set_index('sample_id')
    return expr, md

def compute_score(expr, genes):
    """Compute z-score-based module score."""
    available = [g for g in genes if g in expr.index]
    if len(available) == 0:
        return None
    sub = expr.loc[available]
    z = sub.subtract(sub.mean(axis=1), axis=0).div(sub.std(axis=1), axis=0)
    return z.mean(axis=0)

def cliffs_delta(x, y):
    """Cliff's delta effect size for two independent samples."""
    nx, ny = len(x), len(y)
    # Count the number of times xi > yj, minus the number of times xi < yj
    greater = 0
    for xi in x:
        greater += np.sum(xi > y)
    delta = (2 * greater) / (nx * ny) - 1
    return delta


# ============================================================
# R5: Clinical Biomarker Associations
# ============================================================
print("=" * 60)
print("R5: Clinical Biomarker Associations")
print("=" * 60)

# Document what's available and what's not
cohorts_to_check = ['GSE43696', 'GSE63142', 'GSE67472', 'GSE76226', 'GSE152004', 'GSE41861', 'GSE4302']
clinical_availability = []

for cohort in cohorts_to_check:
    expr, md = load_expression_and_metadata(cohort)
    tms = compute_score(expr, TMS_GENES)
    classical = compute_score(expr, CLASSICAL_GENES)
    
    has_age = 'age' in md.columns or any('age' in str(c).lower() for c in md.columns)
    has_gender = 'gender' in md.columns or any(c.lower() in ['gender', 'sex'] for c in md.columns)
    has_feno = any('feno' in str(c).lower() for c in md.columns)
    has_eos = any('eos' in str(c).lower() or 'eosinophil' in str(c).lower() for c in md.columns)
    has_fev1 = any('fev' in str(c).lower() for c in md.columns)
    has_ocs = any('corticosteroid' in str(c).lower() or 'ocs' in str(c).lower() for c in md.columns)
    
    # Extract age/gender if available from characteristics
    age_data = None
    gender_data = None
    ocs_data = None
    
    if 'characteristics_ch1' in md.columns:
        chars = md['characteristics_ch1']
        # Try to extract age
        age_values = []
        for c in chars:
            if isinstance(c, str) and 'age:' in c.lower():
                try:
                    age_str = c.lower().split('age:')[1].split(';')[0].strip()
                    age_values.append(float(age_str))
                except:
                    age_values.append(np.nan)
            else:
                age_values.append(np.nan)
        if any(~np.isnan(age_values)):
            age_data = pd.Series(age_values, index=md.index)
        
        # Try to extract gender
        gender_values = []
        for c in chars:
            if isinstance(c, str):
                c_lower = c.lower()
                if 'gender:' in c_lower:
                    g = c_lower.split('gender:')[1].split(';')[0].strip()
                    gender_values.append(g)
                elif 'sex:' in c_lower:
                    g = c_lower.split('sex:')[1].split(';')[0].strip()
                    gender_values.append(g)
                else:
                    gender_values.append(None)
            else:
                gender_values.append(None)
        if any(v is not None for v in gender_values):
            gender_data = pd.Series(gender_values, index=md.index)
        
        # Try OCS
        ocs_values = []
        for c in chars:
            if isinstance(c, str) and 'corticosteroid' in c.lower():
                o = c.split('corticosteroid')[1].split(';')[0].strip().split(':')[-1].strip().lower()
                ocs_values.append(o)
            else:
                ocs_values.append(None)
        if any(v is not None for v in ocs_values):
            ocs_data = pd.Series(ocs_values, index=md.index)
    
    clinical_availability.append({
        'cohort': cohort,
        'n': len(md),
        'has_age': age_data is not None,
        'has_gender': gender_data is not None,
        'has_ocs': ocs_data is not None,
        'has_feno': has_feno,
        'has_blood_eosinophils': has_eos,
        'has_fev1': has_fev1,
    })
    
    # Compute age and TMS associations where possible
    if age_data is not None and tms is not None:
        common = age_data.index.intersection(tms.index)
        if len(common) >= 20:
            r, p = stats.spearmanr(age_data[common], tms[common])
            print(f"  {cohort} TMS~age: r={r:.3f}, p={p:.4f} (n={len(common)})")
    
    if gender_data is not None and tms is not None:
        common = gender_data.index.intersection(tms.index)
        male_idx = gender_data[common].str.contains('m', case=False, na=False)
        female_idx = gender_data[common].str.contains('f', case=False, na=False)
        if male_idx.sum() >= 5 and female_idx.sum() >= 5:
            u, p = stats.mannwhitneyu(tms[common][male_idx], tms[common][female_idx])
            print(f"  {cohort} TMS gender: male={male_idx.sum()}, female={female_idx.sum()}, p={p:.4f}")
    
    if ocs_data is not None and tms is not None:
        common = ocs_data.index.intersection(tms.index)
        ocs_yes = ocs_data[common].isin(['yes', 'y', 'true'])
        ocs_no = ocs_data[common].isin(['no', 'n', 'false'])
        if ocs_yes.sum() >= 5 and ocs_no.sum() >= 5:
            u, p = stats.mannwhitneyu(tms[common][ocs_yes], tms[common][ocs_no])
            print(f"  {cohort} TMS OCS: yes={ocs_yes.sum()}, no={ocs_no.sum()}, p={p:.4f}")

# Save clinical availability table
avail_df = pd.DataFrame(clinical_availability)
avail_df.to_csv(f'{RESULTS_DIR}/clinical_metadata_availability.csv', index=False)
print(f"\nSaved clinical metadata availability to {RESULTS_DIR}/clinical_metadata_availability.csv")


# ============================================================
# R12: Standardized Effect Sizes (Cliff's delta)
# ============================================================
print("\n" + "=" * 60)
print("R12: Standardized Effect Sizes")
print("=" * 60)

CONTRASTS = {
    'GSE43696': ('inferred_group', 'severe_asthma', 'mild_moderate_asthma'),
    'GSE63142': ('inferred_group', 'severe_asthma', 'mild_moderate_asthma'),
    'GSE67472': ('inferred_type2_label', 'type2_high', 'type2_low'),
    'GSE76226': ('inferred_group', 'severe_asthma', 'mild_moderate_asthma'),
    'GSE41861': ('inferred_group', 'severe_asthma', 'mild_moderate_asthma'),
    'GSE152004': ('inferred_group', 'asthma_unspecified', 'control'),
    'GSE4302': ('inferred_group', 'asthma_unspecified', 'control'),
}

effect_sizes = []
for cohort, (col, group_a, group_b) in CONTRASTS.items():
    expr, md = load_expression_and_metadata(cohort)
    tms = compute_score(expr, TMS_GENES)
    classical = compute_score(expr, CLASSICAL_GENES)
    
    if tms is None:
        continue
    
    common = tms.index.intersection(md.index)
    tms_a = tms[common][md.loc[common, col] == group_a]
    tms_b = tms[common][md.loc[common, col] == group_b]
    
    if len(tms_a) < 3 or len(tms_b) < 3:
        print(f"  {cohort} {group_a} vs {group_b}: insufficient sample size")
        continue
    
    d_tms = cliffs_delta(tms_a.values, tms_b.values)
    d_class = cliffs_delta(classical[common][md.loc[common, col] == group_a].values,
                           classical[common][md.loc[common, col] == group_b].values)
    
    # Cohen's d approximation
    pooled_std = np.sqrt((np.std(tms_a, ddof=1)**2 + np.std(tms_b, ddof=1)**2) / 2)
    cohens_d = (np.mean(tms_a) - np.mean(tms_b)) / pooled_std if pooled_std > 0 else 0
    
    median_delta = np.median(tms_a) - np.median(tms_b)
    u, p = stats.mannwhitneyu(tms_a, tms_b)
    
    effect_sizes.append({
        'cohort': cohort,
        'contrast': f'{group_a} vs {group_b}',
        'n_a': len(tms_a),
        'n_b': len(tms_b),
        'median_delta': round(median_delta, 4),
        'cliffs_delta_tms': round(d_tms, 4),
        'cliffs_delta_classical': round(d_class, 4),
        'cohens_d_tms': round(cohens_d, 4),
        'p_value': p,
    })
    
    # Interpret Cliff's delta
    abs_d = abs(d_tms)
    if abs_d < 0.147:
        interp = 'negligible'
    elif abs_d < 0.33:
        interp = 'small'
    elif abs_d < 0.474:
        interp = 'medium'
    else:
        interp = 'large'
    print(f"  {cohort} {group_a} vs {group_b}: Cliff's delta={d_tms:.3f} ({interp}), Cohen's d={cohens_d:.3f}, n={len(tms_a)}/{len(tms_b)}")

eff_df = pd.DataFrame(effect_sizes)
eff_df.to_csv(f'{RESULTS_DIR}/effect_sizes_primary_contrasts.csv', index=False)
print(f"\nSaved effect sizes to {RESULTS_DIR}/effect_sizes_primary_contrasts.csv")


# ============================================================
# R6: Nasal-Bronchial Comparison
# ============================================================
print("\n" + "=" * 60)
print("R6: Nasal-vs-Bronchial Biology")
print("=" * 60)

# Compare TMS gene expression in nasal (GSE152004) vs bronchial (GSE67472) epithelium
nasal_expr, nasal_md = load_expression_and_metadata('GSE152004')
bronch_expr, bronch_md = load_expression_and_metadata('GSE67472')

print("\nTMS gene expression: nasal (GSE152004) vs bronchial (GSE67472)")
print(f"  Nasal: n={nasal_expr.shape[1]}, Bronchial: n={bronch_expr.shape[1]}")
for gene in TMS_GENES:
    if gene in nasal_expr.index and gene in bronch_expr.index:
        nasal_mean = nasal_expr.loc[gene].mean()
        bronch_mean = bronch_expr.loc[gene].mean()
        # Within-dataset z-scores for comparison
        nasal_vals = nasal_expr.loc[gene].values
        bronch_vals = bronch_expr.loc[gene].values
        print(f"  {gene}: nasal mean={nasal_mean:.2f}, bronch mean={bronch_mean:.2f}, ratio={nasal_mean/bronch_mean:.2f}")

# Compare effect sizes
print("\nTMS effect sizes: nasal (asthma vs control) vs bronchial (asthma vs healthy)")
for contrast_label, cohort, col, ga, gb in [
    ('nasal', 'GSE152004', 'inferred_group', 'asthma_unspecified', 'control'),
    ('bronchial_type2', 'GSE67472', 'inferred_type2_label', 'type2_high', 'type2_low'),
]:
    expr, md = load_expression_and_metadata(cohort)
    tms = compute_score(expr, TMS_GENES)
    if tms is None:
        continue
    common = tms.index.intersection(md.index)
    a = tms[common][md.loc[common, col] == ga]
    b = tms[common][md.loc[common, col] == gb]
    if len(a) >= 3 and len(b) >= 3:
        d = cliffs_delta(a.values, b.values)
        print(f"  {contrast_label} ({cohort}): Cliff's delta={d:.3f}, median Δ={np.median(a)-np.median(b):.3f}, n={len(a)}/{len(b)}")

print("\nDone.")
