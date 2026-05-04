from __future__ import annotations

import pandas as pd
from scipy import stats

from common import PROJECT_ROOT, ensure_dirs, load_config


def compare(df: pd.DataFrame, accession: str, group_a: str, group_b: str, config: dict) -> dict | None:
    sub = df[df["accession"] == accession]
    a = sub.loc[sub["inferred_group"] == group_a, "TMS"].dropna()
    b = sub.loc[sub["inferred_group"] == group_b, "TMS"].dropna()
    if len(a) < 3 or len(b) < 3:
        return None
    stat, p = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {
        "accession": accession,
        "dataset_role": config["core_bulk_datasets"][accession]["role"],
        "comparison": f"{group_a}_vs_{group_b}",
        "group_a": group_a,
        "group_b": group_b,
        "n_a": len(a),
        "n_b": len(b),
        "median_a": a.median(),
        "median_b": b.median(),
        "delta_median": a.median() - b.median(),
        "p_value": p,
        "n_signature_genes_available": int(sub["n_signature_genes_available"].dropna().iloc[0]) if "n_signature_genes_available" in sub else None,
        "signature_completeness": float(sub["signature_completeness"].dropna().iloc[0]) if "signature_completeness" in sub else None,
        "signature_completeness_flag": "complete"
        if "signature_completeness" not in sub or float(sub["signature_completeness"].dropna().iloc[0]) == 1.0
        else ("partial_acceptable" if float(sub["signature_completeness"].dropna().iloc[0]) >= 0.8 else "partial_low"),
    }


def main() -> None:
    ensure_dirs()
    config = load_config()
    scores = pd.read_csv(PROJECT_ROOT / "results/tables/TMS_scores_all_bulk_cohorts.csv")
    discovery_rows = []
    validation_rows = []

    def add_row(accession: str, group_a: str, group_b: str) -> None:
        row = compare(scores, accession, group_a, group_b, config)
        if not row:
            return
        if row["dataset_role"] == "discovery":
            discovery_rows.append(row)
        else:
            validation_rows.append(row)

    for accession in ["GSE43696", "GSE63142", "GSE76226", "GSE41861"]:
        add_row(accession, "severe_asthma", "mild_moderate_asthma")
    for accession in ["GSE67472"]:
        add_row(accession, "type2_high", "type2_low")
    for accession in ["GSE4302", "GSE152004"]:
        add_row(accession, "asthma_unspecified", "control")
    for accession in ["GSE43696", "GSE63142", "GSE67472", "GSE41861"]:
        for disease_group in ["severe_asthma", "mild_moderate_asthma", "type2_high", "type2_low"]:
            add_row(accession, disease_group, "control")

    discovery = pd.DataFrame(discovery_rows)
    validation = pd.DataFrame(validation_rows)
    all_tests = pd.concat([discovery, validation], ignore_index=True)
    discovery.to_csv(PROJECT_ROOT / "results/tables/TMS_discovery_group_tests.csv", index=False)
    validation.to_csv(PROJECT_ROOT / "results/tables/TMS_validation_group_tests.csv", index=False)
    all_tests.to_csv(PROJECT_ROOT / "results/tables/TMS_all_group_tests.csv", index=False)
    print("Discovery performance:")
    print(discovery.to_string(index=False))
    print("\nExternal validation:")
    print(validation.to_string(index=False))


if __name__ == "__main__":
    main()
