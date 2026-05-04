#!/usr/bin/env python3
"""
Generate null calibration figure panel for supplementary materials.

This figure visualizes the permutation null calibration results showing that
0/20 genes exceed the null p95 threshold, supporting the claim that TMS is
L1-prioritized rather than stability-selected.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from pathlib import Path

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10

# Load null calibration data
null_data = pd.read_csv('results/tables/R1_null_calibration_stability_selection.csv')

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Sort genes by observed frequency for better visualization
null_data_sorted = null_data.sort_values('observed_frequency', ascending=True)

# Create bar plot of observed frequencies
colors = ['#e74c3c' if gene in ['DUOX1', 'BPIFB1', 'CEACAM6', 'CST1', 'NOS2', 'IL13RA2']
          else '#3498db' for gene in null_data_sorted['gene_symbol']]

bars = ax.barh(null_data_sorted['gene_symbol'],
               null_data_sorted['observed_frequency'],
               color=colors,
               alpha=0.7,
               edgecolor='black',
               linewidth=0.5)

# Add null distribution reference lines
ax.axvline(null_data['null_mean'].mean(), color='gray', linestyle='--',
           linewidth=2, label='Null Mean (across genes)')
ax.axvline(null_data['null_p95'].mean(), color='orange', linestyle='--',
           linewidth=2, label='Null p95 (across genes)')
ax.axvline(0.5, color='red', linestyle='-', linewidth=2, label='Stability Selection Threshold (50%)')

# Customize plot
ax.set_xlabel('L1 Selection Frequency (200 bootstrap splits)', fontsize=12, fontweight='bold')
ax.set_ylabel('Gene', fontsize=12, fontweight='bold')
ax.set_title('Null Calibration: Observed vs Null L1 Selection Frequencies',
             fontsize=14, fontweight='bold', pad=20)
ax.set_xlim(0, 1.05)
ax.legend(loc='lower right', fontsize=10)

# Add annotation about key finding
ax.text(0.02, 0.98,
        'Key Finding: 0/20 genes exceed null p95 threshold\nTMS is L1-prioritized, not stability-selected',
        transform=ax.transAxes,
        fontsize=11,
        verticalalignment='top',
        bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

# Highlight TMS genes in legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#e74c3c', edgecolor='black', label='TMS Genes (6)'),
    Patch(facecolor='#3498db', edgecolor='black', label='Other Prior Genes (14)')
]
ax.legend(handles=legend_elements + [
    plt.Line2D([0], [0], color='gray', linestyle='--', linewidth=2, label='Null Mean'),
    plt.Line2D([0], [0], color='orange', linestyle='--', linewidth=2, label='Null p95'),
    plt.Line2D([0], [0], color='red', linestyle='-', linewidth=2, label='50% Threshold')
], loc='lower right', fontsize=9, ncol=2)

plt.tight_layout()

# Save figure
output_dir = Path('results/figures/submission')
output_dir.mkdir(parents=True, exist_ok=True)
output_path = output_dir / 'Figure_S1_null_calibration.pdf'
plt.savefig(output_path, bbox_inches='tight', dpi=300)
print(f"Saved: {output_path}")

# Also save as PNG for preview
output_png = output_dir / 'Figure_S1_null_calibration.png'
plt.savefig(output_png, bbox_inches='tight', dpi=300)
print(f"Saved: {output_png}")

plt.close()

print("\nNull calibration figure generated successfully!")
print(f"TMS genes highlighted: DUOX1, BPIFB1, CEACAM6, CST1, NOS2, IL13RA2")
print(f"Key statistic: 0/20 genes exceed null p95 threshold")
