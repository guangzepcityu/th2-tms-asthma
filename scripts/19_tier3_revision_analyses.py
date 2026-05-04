#!/usr/bin/env python3
"""
Tier 3 Revision Analyses — external enrichment, donor-aware single-cell,
compositional bias quantification.
"""
import pandas as pd
import numpy as np
from scipy import stats
from scipy.stats import hypergeom
import os
import warnings
warnings.filterwarnings('ignore')

ROOT = '/data2/panguangze/th2'
RESULTS_DIR = os.path.join(ROOT, 'results/tables')
EXPR_DIR = os.path.join(ROOT, 'data_processed/expression')
META_DIR = os.path.join(ROOT, 'data_processed/metadata')

TMS_GENES = ['DUOX1', 'BPIFB1', 'CEACAM6', 'CST1', 'NOS2', 'IL13RA2']

def compute_score(expr, genes):
    available = [g for g in genes if g in expr.index]
    if len(available) == 0:
        return None
    sub = expr.loc[available]
    z = sub.subtract(sub.mean(axis=1), axis=0).div(sub.std(axis=1), axis=0)
    return z.mean(axis=0)


# ============================================================
# R8: External-Cohort Non-Circular Enrichment
# ============================================================
print("=" * 60)
print("R8: External-Cohort Non-Circular Enrichment")
print("=" * 60)

# Use GSE63142 (n=155, complete 6-gene, main external bronchial cohort)
expr_63142 = pd.read_csv(f'{EXPR_DIR}/GSE63142_gene_expression.csv', index_col=0)
md_63142 = pd.read_csv(f'{META_DIR}/GSE63142_metadata.csv').set_index('sample_id')

tms_63142 = compute_score(expr_63142, TMS_GENES)
common = tms_63142.index.intersection(md_63142.index)
tms_vals = tms_63142[common]
median_tms = tms_vals.median()

high_idx = tms_vals[tms_vals > median_tms].index
low_idx = tms_vals[tms_vals <= median_tms].index
print(f"GSE63142: {len(high_idx)} high-TMS, {len(low_idx)} low-TMS (median split)")

# T-test high vs low for all genes, excluding TMS genes
universe = [g for g in expr_63142.index if g not in TMS_GENES]
pvals = {}
for gene in universe:
    high_vals = expr_63142.loc[gene, high_idx]
    low_vals = expr_63142.loc[gene, low_idx]
    t, p = stats.ttest_ind(high_vals, low_vals)
    pvals[gene] = p

# Benjamini-Hochberg FDR
pvals_df = pd.Series(pvals).sort_values()
# Manual BH correction
n = len(pvals_df)
rank = np.arange(1, n+1)
bh_threshold = 0.05 * rank / n
sig_idx = pvals_df.values <= bh_threshold
if sig_idx.sum() > 0:
    cutoff = pvals_df.values[sig_idx][-1]
    print(f"BH cutoff at 0.05: p <= {cutoff:.6f}, {sig_idx.sum()} genes significant")
else:
    cutoff = 0.05
    print("No genes pass BH at 0.05")

# Get upregulated genes in high-TMS
up_genes = []
for gene in universe:
    high_mean = expr_63142.loc[gene, high_idx].mean()
    low_mean = expr_63142.loc[gene, low_idx].mean()
    if high_mean > low_mean and pvals[gene] < 0.05:
        up_genes.append(gene)
print(f"Upregulated genes (p<0.05, high>low, TMS genes excluded): {len(up_genes)}")

# Curated gene sets (same as main analysis but with TMS genes removed)
GENE_SETS = {
    'Goblet/Mucus': ['MUC5AC', 'MUC2', 'SPDEF', 'FOXA3', 'TFF2', 'TFF3', 'AGR2', 'CLCA1'],
    'Classical Type-2': ['POSTN', 'CLCA1', 'SERPINB2'],
    'IL-4/IL-13/STAT6': ['IL13', 'IL4R', 'IL13RA1', 'STAT6', 'CCL26', 'SOCS1', 'SOCS3',
                          'ALOX15', 'CDH26'],
    'Epithelial Remodeling/Barrier': ['CDH1', 'OCLN', 'CLDN1', 'TJP1', 'MMP7', 'MMP9',
                                       'TIMP1', 'FN1', 'COL1A1', 'TGFB1'],
    'Secretory Immunity': ['PIGR', 'SCGB1A1', 'SCGB3A1', 'LTF', 'LYZ', 'LPO', 'DMBT1'],
    'Redox/Nitric Oxide': ['DUOX2', 'GCLC', 'GPX2', 'SOD2', 'TXNRD1', 'PRDX1', 'NQO1'],
}

# Non-circular: remove TMS genes from gene sets
for gs_name in GENE_SETS:
    GENE_SETS[gs_name] = [g for g in GENE_SETS[gs_name] if g not in TMS_GENES and g in universe]

enrichment_results = []
N = len(universe)
K = len(up_genes)

for gs_name, gs_genes in GENE_SETS.items():
    available = [g for g in gs_genes if g in up_genes]
    k = len(available)
    n = len([g for g in gs_genes if g in universe])
    if n == 0:
        continue
    # Hypergeometric: P(X >= k)
    p = hypergeom.sf(k-1, N, n, K)
    enrichment_results.append({
        'cohort': 'GSE63142',
        'gene_set': gs_name,
        'set_size': n,
        'overlap': k,
        'p_value': p,
        'overlapping_genes': ','.join(available[:5])
    })

enr_df = pd.DataFrame(enrichment_results)
# BH correct
if len(enr_df) > 0:
    enr_pvals = enr_df['p_value'].values
    n_enr = len(enr_pvals)
    ranks = np.argsort(enr_pvals)
    bh = np.zeros(n_enr)
    for i, r in enumerate(ranks):
        bh[r] = min(1.0, enr_pvals[r] * n_enr / (i+1))
    enr_df['BH_FDR'] = bh

enr_df.to_csv(f'{RESULTS_DIR}/external_enrichment_GSE63142.csv', index=False)
print("\nExternal enrichment (GSE63142, TMS genes excluded):")
for _, row in enr_df.iterrows():
    sig = '*' if row['BH_FDR'] < 0.05 else ''
    print(f"  {row['gene_set']}: {row['overlap']}/{row['set_size']} genes, p={row['p_value']:.4f}, FDR={row['BH_FDR']:.4f} {sig}")

# Also try GSE152004
print("\nGSE152004 external enrichment:")
expr_152004 = pd.read_csv(f'{EXPR_DIR}/GSE152004_gene_expression.csv', index_col=0)
md_152004 = pd.read_csv(f'{META_DIR}/GSE152004_metadata.csv').set_index('sample_id')

tms_152004 = compute_score(expr_152004, TMS_GENES)
common = tms_152004.index.intersection(md_152004.index)
tms_v = tms_152004[common]
median_v = tms_v.median()
high_i = tms_v[tms_v > median_v].index
low_i = tms_v[tms_v <= median_v].index

universe2 = [g for g in expr_152004.index if g not in TMS_GENES]
pvals2 = {}
for gene in universe2:
    hv = expr_152004.loc[gene, high_i]
    lv = expr_152004.loc[gene, low_i]
    t, p = stats.ttest_ind(hv, lv)
    pvals2[gene] = p

up_genes2 = []
for gene in universe2:
    hm = expr_152004.loc[gene, high_i].mean()
    lm = expr_152004.loc[gene, low_i].mean()
    if hm > lm and pvals2[gene] < 0.05:
        up_genes2.append(gene)
print(f"  Upregulated genes: {len(up_genes2)}")

enr_results2 = []
N2 = len(universe2)
K2 = len(up_genes2)
for gs_name, gs_genes in GENE_SETS.items():
    available = [g for g in gs_genes if g in up_genes2]
    k = len(available)
    n = len([g for g in gs_genes if g in universe2])
    if n == 0:
        continue
    p = hypergeom.sf(k-1, N2, n, K2)
    enr_results2.append({
        'cohort': 'GSE152004',
        'gene_set': gs_name,
        'set_size': n,
        'overlap': k,
        'p_value': p,
        'overlapping_genes': ','.join(available[:5])
    })
enr_df2 = pd.DataFrame(enr_results2)
if len(enr_df2) > 0:
    pv = enr_df2['p_value'].values
    ranks2 = np.argsort(pv)
    bh2 = np.zeros(len(pv))
    for i, r in enumerate(ranks2):
        bh2[r] = min(1.0, pv[r] * len(pv) / (i+1))
    enr_df2['BH_FDR'] = bh2
enr_df2.to_csv(f'{RESULTS_DIR}/external_enrichment_GSE152004.csv', index=False)
for _, row in enr_df2.iterrows():
    sig = '*' if row['BH_FDR'] < 0.05 else ''
    print(f"  {row['gene_set']}: {row['overlap']}/{row['set_size']} genes, p={row['p_value']:.4f}, FDR={row['BH_FDR']:.4f} {sig}")


# ============================================================
# R9: Donor-Aware Single-Cell Sensitivity
# ============================================================
print("\n" + "=" * 60)
print("R9: Donor-Aware Single-Cell Sensitivity")
print("=" * 60)

import anndata as ad
adata = ad.read_h5ad(f'{ROOT}/data_processed/single_cell/GSE193816_AEC_data.h5ad')

# Get donor IDs
donor_ids = adata.obs['id'].unique()
print(f"Donors: {len(donor_ids)} unique")

# Compute TMS per donor using per-donor z-scoring
donor_tms = {}
expr_matrix = adata.X
if hasattr(expr_matrix, 'toarray'):
    expr_matrix = expr_matrix.toarray()
expr_df = pd.DataFrame(expr_matrix.T, index=adata.var_names, columns=adata.obs_names)

# Per-donor z-score TMS
all_donor_cell_tms = []
for donor in donor_ids:
    donor_cells = adata.obs_names[adata.obs['id'] == donor]
    donor_expr = expr_df[donor_cells]
    d_tms = compute_score(donor_expr, TMS_GENES)
    if d_tms is not None:
        d_tms_df = pd.DataFrame({'cell': d_tms.index, 'donor': donor, 'tms': d_tms.values})
        d_tms_df = d_tms_df.set_index('cell')
        all_donor_cell_tms.append(d_tms_df)

donor_tms_df = pd.concat(all_donor_cell_tms)
# Merge with annotations
donor_tms_df['annotation'] = adata.obs.loc[donor_tms_df.index, 'annotation']
donor_tms_df['donor'] = donor_tms_df['donor'].astype(str)

# Compare cell-type median TMS: global z-score vs per-donor z-score
# Global TMS (original method)
global_tms = compute_score(expr_df, TMS_GENES)
global_tms_df = pd.DataFrame({'tms': global_tms.values}, index=global_tms.index)
global_tms_df['annotation'] = adata.obs.loc[global_tms_df.index, 'annotation']

print("\nCell-type median TMS comparison (global vs per-donor z-score):")
cell_types = ['Goblet', 'Club', 'Mucous-ciliated', 'Basal', 'Ciliated', 'Cycling basal',
              'Early ciliated', 'Deuterosomal', 'Ionocyte', 'Hillock']
for ct in cell_types:
    if ct not in donor_tms_df['annotation'].values:
        continue
    g_med = global_tms_df[global_tms_df['annotation'] == ct]['tms'].median()
    d_med = donor_tms_df[donor_tms_df['annotation'] == ct]['tms'].median()
    # Rank among cell types
    g_ranks = global_tms_df.groupby('annotation')['tms'].median().rank(ascending=False)
    d_ranks = donor_tms_df.groupby('annotation')['tms'].median().rank(ascending=False)
    print(f"  {ct}: global median={g_med:.3f} (rank {int(g_ranks[ct])}), donor median={d_med:.3f} (rank {int(d_ranks[ct])})")

# Save donor-aware results
donor_summary = donor_tms_df.groupby(['annotation', 'donor'])['tms'].median().reset_index()
donor_summary.to_csv(f'{RESULTS_DIR}/donor_aware_sc_tms.csv', index=False)

# Check if cell-type ranking is preserved
print("\nCell-type ranking correlation (global vs per-donor):")
g_meds = global_tms_df.groupby('annotation')['tms'].median()
d_meds = donor_tms_df.groupby('annotation')['tms'].median()
common_cts = g_meds.index.intersection(d_meds.index)
r, p = stats.spearmanr(g_meds[common_cts], d_meds[common_cts])
print(f"  Spearman rho = {r:.3f}, p = {p:.4f}")


# ============================================================
# R11: Single-Cell Compositional Bias Quantification
# ============================================================
print("\n" + "=" * 60)
print("R11: Single-Cell Compositional Bias")
print("=" * 60)

# Compute pseudobulk TMS per sample (Channel)
channels = adata.obs['Channel'].unique()
pb_data = []
for ch in channels:
    ch_cells = adata.obs_names[adata.obs['Channel'] == ch]
    ch_expr = expr_df[ch_cells]
    # Compute cell-type proportions
    ch_ann = adata.obs.loc[ch_cells, 'annotation']
    ct_props = ch_ann.value_counts(normalize=True)
    # Pseudobulk TMS: mean TMS across cells
    ch_tms_arr = compute_score(ch_expr, TMS_GENES)
    ch_tms_val = float(np.mean(ch_tms_arr)) if ch_tms_arr is not None else np.nan
    row = {'channel': ch, 'pseudobulk_tms': ch_tms_val, 'donor': adata.obs.loc[ch_cells[0], 'id']}
    for ct in cell_types:
        row[f'prop_{ct}'] = ct_props.get(ct, 0)
    pb_data.append(row)

pb_df = pd.DataFrame(pb_data)
print(f"Pseudobulk samples: {len(pb_df)}, donors: {pb_df['donor'].nunique()}")

# Correlate pseudobulk TMS with cell-type proportions
print("\nPseudobulk TMS vs cell-type proportion correlations:")
for ct in cell_types:
    prop_col = f'prop_{ct}'
    if prop_col not in pb_df.columns or pb_df[prop_col].std() == 0:
        continue
    r, p = stats.spearmanr(pb_df['pseudobulk_tms'], pb_df[prop_col])
    sig = '*' if p < 0.05 else ''
    print(f"  {ct}: r={r:.3f}, p={p:.4f} {sig}")

# Per-cell-type z-score TMS sensitivity
print("\nPer-cell-type z-score TMS sensitivity:")
for ct in ['Goblet', 'Club', 'Basal', 'Ciliated']:
    ct_cells = adata.obs_names[adata.obs['annotation'] == ct]
    if len(ct_cells) < 50:
        continue
    ct_expr = expr_df[ct_cells]
    ct_tms = compute_score(ct_expr, TMS_GENES)
    if ct_tms is None:
        continue
    print(f"  {ct} (n={len(ct_cells)}): mean per-ct TMS = {ct_tms.mean():.4f}, std = {ct_tms.std():.4f}")

# Cell-type ranking with per-cell-type z-score
per_ct_meds = {}
for ct in cell_types:
    ct_cells = adata.obs_names[adata.obs['annotation'] == ct]
    if len(ct_cells) < 50:
        continue
    ct_expr = expr_df[ct_cells]
    ct_tms = compute_score(ct_expr, TMS_GENES)
    if ct_tms is not None:
        per_ct_meds[ct] = ct_tms.median()

print("\nCell-type ranking by per-cell-type z-score TMS:")
for ct, med in sorted(per_ct_meds.items(), key=lambda x: x[1], reverse=True):
    print(f"  {ct}: {med:.4f}")

pb_df.to_csv(f'{RESULTS_DIR}/pseudobulk_compositional_analysis.csv', index=False)

print("\nDone.")
