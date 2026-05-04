from __future__ import annotations

from pathlib import Path

import pandas as pd

from common import PROJECT_ROOT, core_bulk_accessions, single_cell_accessions, verify_sha256
from scripts_compat import EXPECTED_DOWNLOAD_HASHES


def require(condition: bool, message: str, issues: list[str]) -> None:
    if not condition:
        issues.append(message)


def main() -> None:
    issues: list[str] = []
    bulk_expected = set(core_bulk_accessions())
    metadata_expected = bulk_expected | set(single_cell_accessions())

    for rel in [
        "results/qc/metadata_completeness_table.csv",
        "results/qc/expression_preprocessing_summary.csv",
        "results/tables/final_TMS_signature_genes.csv",
        "results/tables/TMS_scores_all_bulk_cohorts.csv",
        "results/tables/TMS_validation_group_tests.csv",
        "results/tables/TMS_discovery_group_tests.csv",
        "results/tables/strict_stability_TMS_signature_genes.csv",
        "results/tables/strict_stability_TMS_primary_tests.csv",
        "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment_non_circular.csv",
        "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment.csv",
        "results/enrichment/GSE43696_high_vs_low_TMS_gene_statistics.csv",
        "results/qc/generated_figures.csv",
        "results/qc/submission_figures.csv",
        "results/qc/submission_figure_panel_audit.csv",
        "results/qc/download_file_manifest.csv",
    ]:
        require((PROJECT_ROOT / rel).exists(), f"Missing required output: {rel}", issues)

    if issues:
        print("AUDIT_FAILED")
        print("\n".join(issues))
        raise SystemExit(1)

    metadata = pd.read_csv(PROJECT_ROOT / "results/qc/metadata_completeness_table.csv")
    expression = pd.read_csv(PROJECT_ROOT / "results/qc/expression_preprocessing_summary.csv")
    validation = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_validation_group_tests.csv")
    discovery = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_discovery_group_tests.csv")
    availability = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_available_signature_genes_by_dataset.csv")
    signature_qc = pd.read_csv(PROJECT_ROOT / "results/qc/signature_selection_qc.csv")
    manifest = pd.read_csv(PROJECT_ROOT / "results/qc/download_file_manifest.csv")
    enrichment = pd.read_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment.csv")
    non_circular_enrichment = pd.read_csv(PROJECT_ROOT / "results/enrichment/GSE43696_high_TMS_local_pathway_enrichment_non_circular.csv")
    strict_signature = pd.read_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_signature_genes.csv")
    strict_tests = pd.read_csv(PROJECT_ROOT / "results/tables/strict_stability_TMS_primary_tests.csv")
    figures = pd.read_csv(PROJECT_ROOT / "results/qc/generated_figures.csv")
    submission_figures = pd.read_csv(PROJECT_ROOT / "results/qc/submission_figures.csv")
    panel_audit = pd.read_csv(PROJECT_ROOT / "results/qc/submission_figure_panel_audit.csv")

    require(set(metadata["accession"].astype(str)) == metadata_expected, "Metadata summary dataset set is incomplete or unexpected", issues)
    require(set(expression["accession"].astype(str)) == bulk_expected, "Expression summary dataset set is incomplete or unexpected", issues)
    require("GSE43696" not in set(validation["accession"].astype(str)), "Discovery dataset appears in external validation table", issues)
    require(set(discovery["accession"].astype(str)) == {"GSE43696"}, "Discovery performance table must contain only GSE43696", issues)
    require("signature_completeness_flag" in availability.columns, "Signature completeness flag is missing", issues)
    require(int(signature_qc["n_fdr_lt_0_10"].iloc[0]) == 0, "Signature FDR QC changed; re-evaluate statistical interpretation", issues)
    require(len(enrichment) >= 5, "Local pathway enrichment output has too few gene sets", issues)
    require(len(non_circular_enrichment) >= 5, "Non-circular enrichment output has too few gene sets", issues)
    require("TMS_final_signature" not in set(non_circular_enrichment["gene_set"].astype(str)), "Non-circular enrichment must exclude the TMS signature gene set", issues)
    final_genes = set(pd.read_csv(PROJECT_ROOT / "results/tables/final_TMS_signature_genes.csv")["gene_symbol"].astype(str).str.upper())
    overlap_text = ";".join(non_circular_enrichment["overlap_genes"].fillna("").astype(str)).upper()
    require(not any(gene in set(overlap_text.split(";")) for gene in final_genes), "Non-circular enrichment overlap includes final TMS genes", issues)
    require((strict_signature["selection_frequency"] >= 0.70).all(), "Strict stability signature includes genes below 70% selection frequency", issues)
    require({"GSE63142", "GSE152004"}.issubset(set(strict_tests["accession"].astype(str))), "Strict stability tests missing key validation cohorts", issues)
    required_figures = {
        "Figure_validation_TMS_boxplots.pdf",
        "Figure_single_cell_TMS_by_celltype.pdf",
        "Figure_signature_heatmap_GSE43696.pdf",
        "Figure_TMS_vs_classical_type2.pdf",
        "Figure_local_pathway_enrichment.pdf",
    }
    require(required_figures.issubset(set(figures["figure_file"])), "Generated figure manifest is missing required PDF figures", issues)
    required_submission = {
        f"{figure}.{ext}"
        for figure in [
            "Figure1_workflow_and_signature",
            "Figure2_discovery_TMS",
            "Figure3_external_validation",
            "Figure4_single_cell_localization",
            "Figure5_mechanism_and_classical",
        ]
        for ext in ["pdf", "png"]
    }
    observed_submission = set(submission_figures["figure_file"].astype(str))
    require(required_submission.issubset(observed_submission), "Submission figure manifest is missing required figure files", issues)
    for figure_file in required_submission:
        path = PROJECT_ROOT / "results/figures/submission" / figure_file
        require(path.exists(), f"Submission figure file missing: {path}", issues)
        if path.exists():
            require(path.stat().st_size > 10_000, f"Submission figure file appears too small: {path}", issues)
    require(len(panel_audit) == 16, "Submission figure panel audit should contain 16 panels", issues)
    text_only = panel_audit[panel_audit["text_only"].astype(bool)]
    require(text_only.empty, "Submission figure set contains text-only panels", issues)

    for _, row in manifest.iterrows():
        path = Path(row["path"])
        require(path.exists(), f"Manifest file missing: {path}", issues)
        if path.exists():
            try:
                verify_sha256(path, row["sha256"])
            except ValueError as exc:
                issues.append(str(exc))

    for path, expected_hash in EXPECTED_DOWNLOAD_HASHES.items():
        file_path = PROJECT_ROOT / path
        require(file_path.exists(), f"Expected hashed download missing: {path}", issues)
        if file_path.exists():
            try:
                verify_sha256(file_path, expected_hash)
            except ValueError as exc:
                issues.append(str(exc))

    print("AUDIT_FAILED" if issues else "AUDIT_PASSED")
    if issues:
        print("\n".join(issues))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
