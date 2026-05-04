# TMS Analysis: Th2-Mucus Epithelial Remodeling Gene Set

**Paper:** A Prior-Initiated, L1-Prioritized Th2-Mucus Epithelial Remodeling Gene Set: Partial but Cohort-Dependent Cross-Cohort Replication in Public Asthma Airway Transcriptomic Datasets

**Author:** Guangze Pan, City University of Hong Kong (gzpan2-c@my.cityu.edu.hk)

**Journal:** International Immunopharmacology (under review)

---

## Overview

This repository contains the analysis pipeline, result tables, and manuscript files for a study constructing and validating a six-gene Th2-mucus epithelial remodeling transcriptomic score (TMS: DUOX1, BPIFB1, CEACAM6, CST1, NOS2, IL13RA2) across public asthma airway transcriptomic datasets.

## Repository Structure

```
scripts/          Analysis pipeline (Python)
results/tables/   Supplementary data tables (CSV)
results/figures/  Publication figures (PDF)
paper/            Manuscript LaTeX source and compiled PDF
config/           Analysis configuration
environment.yml   Conda environment specification
```

## Data Availability

All input data are publicly available from NCBI GEO:

| Accession | Role | Description |
|-----------|------|-------------|
| GSE43696 | Construction | Bronchial epithelial, asthma |
| GSE63142 | Validation | Bronchial epithelial, severe vs mild/moderate asthma |
| GSE67472 | Validation | Airway epithelial, type-2-high vs type-2-low |
| GSE76226 | Validation | Airway epithelial, severe vs mild/moderate |
| GSE41861 | Validation | Bronchial epithelial |
| GSE4302 | Validation | Bronchial epithelial, asthma vs control |
| GSE152004 | Validation | Nasal epithelial, asthma vs control |
| GSE193816 | Single-cell | Airway mucosa single-cell |

## Reproducing the Analysis

```bash
conda env create -f environment.yml
conda activate th2

python scripts/00_setup_environment.py
python scripts/01_download_geo_data.py
python scripts/02_extract_metadata.py
python scripts/03_preprocess_bulk_expression.py
python scripts/04_build_prior_gene_pool.py
python scripts/05_discovery_differential_expression.py
python scripts/06_candidate_prioritization.py
python scripts/07_select_signature_genes.py
python scripts/08_calculate_TMS_bulk.py
python scripts/09_validate_TMS_bulk.py
python scripts/10_compare_classical_signature.py
python scripts/11_pathway_enrichment.py
python scripts/12_p2_sensitivity_analyses.py
python scripts/14_single_cell_TMS_mapping.py
python scripts/15_generate_figures.py
python scripts/16_generate_submission_figures.py
python scripts/99_audit_pipeline.py
```

## Citation

Pan G. A Prior-Initiated, L1-Prioritized Th2-Mucus Epithelial Remodeling Gene Set: Partial but Cohort-Dependent Cross-Cohort Replication in Public Asthma Airway Transcriptomic Datasets. *International Immunopharmacology* (under review).

## License

Code: MIT License. Manuscript text and figures: All rights reserved.
